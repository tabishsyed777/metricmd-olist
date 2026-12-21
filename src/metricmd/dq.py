"""Data-quality triage: is a KPI movement a data problem or a real change?

Checks freshness, row-count drop versus the same-weekday expectation, date
coverage, null spikes, whole dimension values going missing, and duplicate
keys.  The verdict is ``data_issue``, ``real_change`` or ``uncertain``.

This is deliberately independent of the anomaly detector: a tracking outage
can look exactly like a demand collapse in the KPI, and only the quality
checks can tell them apart.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

VERDICT_DATA = "data_issue"
VERDICT_REAL = "real_change"
VERDICT_UNCERTAIN = "uncertain"


@dataclass
class DQCheck:
    name: str
    status: str                 # ok | warn | critical
    message: str
    observed: float | None = None
    expected: float | None = None
    severity: float = 0.0

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class DQTriage:
    verdict: str
    confidence: float
    checks: list[DQCheck] = field(default_factory=list)
    row_count_ratio: float | None = None
    missing_dimensions: dict[str, list[str]] = field(default_factory=dict)
    summary: str = ""

    def to_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "confidence": self.confidence,
            "row_count_ratio": self.row_count_ratio,
            "missing_dimensions": self.missing_dimensions,
            "summary": self.summary,
            "checks": [c.to_dict() for c in self.checks],
        }

    def critical(self) -> list[DQCheck]:
        return [c for c in self.checks if c.status == "critical"]

    def warnings(self) -> list[DQCheck]:
        return [c for c in self.checks if c.status == "warn"]


def _daily_counts(frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    dates = pd.to_datetime(frame["order_date"]).dt.normalize()
    counts = dates.groupby(dates).size()
    index = pd.date_range(start, end, freq="D")
    return counts.reindex(index, fill_value=0).astype(float)


def triage(
    frame: pd.DataFrame,
    start,
    end,
    baseline_days: int = 28,
    dimension_columns: tuple[str, ...] = ("state", "category", "payment_type"),
) -> DQTriage:
    start_ts, end_ts = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    baseline_end = start_ts - pd.Timedelta(days=1)
    baseline_start = baseline_end - pd.Timedelta(days=baseline_days - 1)
    post_start = end_ts + pd.Timedelta(days=1)
    post_end = end_ts + pd.Timedelta(days=baseline_days)
    dates = pd.to_datetime(frame["order_date"]).dt.normalize()
    window = frame.loc[(dates >= start_ts) & (dates <= end_ts)]
    # symmetric baseline: a one-sided baseline mistakes seasonality for an outage
    baseline = pd.concat([
        frame.loc[(dates >= baseline_start) & (dates <= baseline_end)],
        frame.loc[(dates >= post_start) & (dates <= post_end)],
    ])

    checks: list[DQCheck] = []
    missing_dimensions: dict[str, list[str]] = {}

    # ---- freshness ----------------------------------------------------------
    max_date = dates.max()
    if pd.isna(max_date):
        checks.append(DQCheck("freshness", "critical", "no rows at all", severity=1.0))
    else:
        lag = (end_ts - max_date).days
        status = "critical" if lag > 2 else ("warn" if lag > 0 else "ok")
        checks.append(DQCheck(
            "freshness", status,
            f"latest row is {max_date.date()} ({lag} day(s) before window end)",
            observed=float(lag), expected=0.0, severity=1.0 if status == "critical" else 0.2,
        ))

    # ---- date coverage / row count -----------------------------------------
    expected_days = pd.date_range(start_ts, end_ts, freq="D")
    window_counts = _daily_counts(window, start_ts, end_ts)
    baseline_dates = pd.to_datetime(baseline["order_date"]).dt.normalize()
    baseline_counts = baseline_dates.value_counts().sort_index().astype(float)
    missing_dates = window_counts.index[window_counts == 0]
    unexpected_missing = []
    for day in missing_dates:
        history = baseline_counts.loc[baseline_counts.index.day_of_week == day.day_of_week]
        if len(history) and float(history.median()) >= 5:
            unexpected_missing.append(day)
    if unexpected_missing:
        date_status, severity = "critical", 1.0
    elif len(missing_dates):
        date_status, severity = "warn", 0.3
    else:
        date_status, severity = "ok", 0.0
    checks.append(DQCheck(
        "date_coverage", date_status,
        f"{len(unexpected_missing)} unexpected empty day(s) "
        f"({len(missing_dates)} empty in total)",
        observed=float(len(unexpected_missing)), expected=0.0, severity=severity,
    ))

    ratios: list[float] = []
    for day in expected_days:
        history = baseline_counts.loc[baseline_counts.index.day_of_week == day.day_of_week]
        history = history.loc[history > 0]
        if len(history) < 2:
            continue
        expected = float(history.median())
        observed = float(window_counts.loc[day])
        ratios.append(observed / expected if expected else 1.0)
    row_ratio = float(np.median(ratios)) if ratios else None
    if row_ratio is not None:
        if row_ratio < 0.6:
            status, severity = "critical", 1.0
        elif row_ratio < 0.8:
            status, severity = "warn", 0.5
        else:
            status, severity = "ok", 0.0
        checks.append(DQCheck(
            "row_count_vs_expected", status,
            f"median row-count ratio vs same-weekday baseline is {row_ratio:.2f}",
            observed=row_ratio, expected=1.0, severity=severity,
        ))

    # ---- missing dimension values ------------------------------------------
    for column in dimension_columns:
        if column not in frame:
            continue
        base_values = baseline[column].astype(str)
        win_values = set(window[column].astype(str))
        shares = base_values.value_counts(normalize=True)
        gone = [value for value, share in shares.items() if share >= 0.02 and value not in win_values]
        if gone:
            missing_dimensions[column] = gone
            checks.append(DQCheck(
                f"missing_{column}", "critical",
                f"{len(gone)} value(s) present in baseline disappeared: {gone[:4]}",
                observed=float(len(gone)), expected=0.0, severity=1.0,
            ))
        else:
            checks.append(DQCheck(f"missing_{column}", "ok", f"all baseline {column} values present"))

    # ---- null spikes --------------------------------------------------------
    for column in (*dimension_columns, "order_value"):
        if column not in frame:
            continue
        base = baseline[column]
        win = window[column]
        if len(base) == 0 or len(win) == 0:
            continue
        base_null = float(base.isna().mean())
        win_null = float(win.isna().mean())
        if column == "order_value":
            base_null = max(base_null, float((pd.to_numeric(base, errors="coerce") <= 0).mean()))
            win_null = max(win_null, float((pd.to_numeric(win, errors="coerce") <= 0).mean()))
        if win_null > base_null + 0.1:
            status, severity = "critical", 1.0
        elif win_null > base_null + 0.02:
            status, severity = "warn", 0.4
        else:
            status, severity = "ok", 0.0
        checks.append(DQCheck(
            f"nulls_{column}", status,
            f"null/invalid share {win_null:.3f} vs baseline {base_null:.3f}",
            observed=win_null, expected=base_null, severity=severity,
        ))

    # ---- duplicate keys -----------------------------------------------------
    if "order_id" in frame:
        base_dups = float(baseline["order_id"].duplicated().mean()) if len(baseline) else 0.0
        win_dups = float(window["order_id"].duplicated().mean()) if len(window) else 0.0
        if win_dups > base_dups + 0.02:
            status, severity = "critical", 1.0
        elif win_dups > base_dups + 0.005:
            status, severity = "warn", 0.4
        else:
            status, severity = "ok", 0.0
        checks.append(DQCheck(
            "duplicate_order_keys", status,
            f"duplicate share {win_dups:.4f} vs baseline {base_dups:.4f}",
            observed=win_dups, expected=base_dups, severity=severity,
        ))

    # ---- verdict ------------------------------------------------------------
    critical = [c for c in checks if c.status == "critical"]
    warnings = [c for c in checks if c.status == "warn"]
    if critical:
        verdict = VERDICT_DATA
        confidence = min(0.99, 0.7 + 0.1 * len(critical))
        summary = "Data issue: " + "; ".join(c.message for c in critical[:3])
    elif warnings:
        verdict = VERDICT_UNCERTAIN
        confidence = 0.45
        summary = "Uncertain: " + "; ".join(c.message for c in warnings[:3])
    else:
        verdict = VERDICT_REAL
        confidence = 0.85
        summary = "Quality checks clean: the movement is a real business change"

    return DQTriage(
        verdict=verdict,
        confidence=confidence,
        checks=checks,
        row_count_ratio=row_ratio,
        missing_dimensions=missing_dimensions,
        summary=summary,
    )
