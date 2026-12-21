"""Seeded incident injection.

Every incident is a deterministic transformation of the base fact table.  The
injector returns the modified frame plus the ground-truth effects measured on
the same KPI definitions the analysis pipeline uses.  Nothing in this module is
visible to the analysis pipeline: incidents are the benchmark's ground truth.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

VERDICT_REAL = "real_change"
VERDICT_DATA = "data_issue"
VERDICT_UNCERTAIN = "uncertain"

FAMILY_VOLUME = "volume"
FAMILY_PRICE = "price"
FAMILY_MIX = "mix"
FAMILY_DATA = "data"


@dataclass
class Cause:
    """One injected causal mechanism."""

    role: str                     # primary | secondary
    family: str                   # volume | price | mix | data
    cause_type: str               # segment_drop | price_change | ...
    dimension: str                # state | category | payment_type | global
    segment: str                  # affected value, or "all"
    magnitude: float = 0.0
    from_segment: str | None = None
    to_segment: str | None = None
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v not in (None, "")}


@dataclass
class Incident:
    id: str
    type: str
    seed: int
    start: date
    end: date
    target_metric: str
    causes: list[Cause]
    expected_verdict: str
    notes: str = ""
    true_effects: dict[str, Any] = field(default_factory=dict)

    @property
    def primary(self) -> Cause:
        return self.causes[0]

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "id": self.id,
            "type": self.type,
            "seed": self.seed,
            "start": str(self.start),
            "end": str(self.end),
            "target_metric": self.target_metric,
            "expected_verdict": self.expected_verdict,
            "causes": [c.to_dict() for c in self.causes],
            "true_effects": self.true_effects,
        }
        if self.notes:
            payload["notes"] = self.notes
        return payload


@dataclass
class InjectionResult:
    incident: Incident
    frame: pd.DataFrame


def _window_mask(frame: pd.DataFrame, start: date, end: date) -> np.ndarray:
    dates = pd.to_datetime(frame["order_date"])
    return ((dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))).to_numpy()


def metric_value(
    frame: pd.DataFrame,
    metric: str,
    start: date,
    end: date,
    filters: dict[str, Any] | None = None,
) -> float:
    """KPI value on a window, matching the SQL metric definitions."""
    subset = frame.loc[_window_mask(frame, start, end)]
    if filters:
        for key, value in filters.items():
            if key == "segment":
                continue
            subset = subset.loc[subset[key] == value]
    if metric == "revenue":
        return float(subset["order_value"].sum())
    if metric == "orders":
        return float(subset["order_id"].nunique())
    if metric == "aov":
        orders = subset["order_id"].nunique()
        return float(subset["order_value"].sum() / orders) if orders else float("nan")
    if metric == "late_delivery_rate":
        delivered = subset.loc[subset["delivered"].astype(bool)]
        return float(delivered["late"].mean()) if len(delivered) else float("nan")
    raise ValueError(f"unknown metric {metric!r}")


# --------------------------------------------------------------------------- #
# injection primitives
# --------------------------------------------------------------------------- #
def _apply_segment_drop(frame: pd.DataFrame, cause: Cause, rng: np.random.Generator,
                        start: date, end: date) -> pd.DataFrame:
    mask = _window_mask(frame, start, end) & (frame[cause.dimension] == cause.segment).to_numpy()
    n = int(mask.sum())
    if n == 0:
        return frame
    keep = rng.random(n) >= cause.magnitude
    drop_index = frame.index[mask][~keep]
    return frame.drop(index=drop_index)


def _apply_price_change(frame: pd.DataFrame, cause: Cause, rng: np.random.Generator,
                        start: date, end: date) -> pd.DataFrame:
    mask = _window_mask(frame, start, end) & (frame[cause.dimension] == cause.segment).to_numpy()
    if not mask.any():
        return frame
    frame = frame.copy()
    factor = 1.0 + cause.magnitude
    frame.loc[mask, "price"] = frame.loc[mask, "price"] * factor
    frame.loc[mask, "order_value"] = frame.loc[mask, "price"] + frame.loc[mask, "freight"]
    return frame


def _apply_mix_shift(frame: pd.DataFrame, cause: Cause, rng: np.random.Generator,
                     start: date, end: date) -> pd.DataFrame:
    assert cause.from_segment and cause.to_segment
    window = _window_mask(frame, start, end)
    source_mask = window & (frame["category"] == cause.from_segment).to_numpy()
    target_mask = window & (frame["category"] == cause.to_segment).to_numpy()
    source_idx = frame.index[source_mask]
    if len(source_idx) == 0:
        return frame
    n_change = max(1, int(round(len(source_idx) * cause.magnitude)))
    chosen = rng.choice(source_idx, size=n_change, replace=False)
    pool = frame.loc[target_mask, "order_value"].to_numpy()
    if len(pool) == 0:
        pool = frame.loc[frame["category"] == cause.to_segment, "order_value"].to_numpy()
    if len(pool) == 0:
        pool = frame["order_value"].to_numpy()
    new_values = rng.choice(pool, size=n_change, replace=True)
    frame = frame.copy()
    frame.loc[chosen, "category"] = cause.to_segment
    frame.loc[chosen, "order_value"] = new_values
    frame.loc[chosen, "price"] = np.maximum(new_values - frame.loc[chosen, "freight"].to_numpy(), 0.0)
    return frame


def _apply_tracking_outage(frame: pd.DataFrame, cause: Cause, rng: np.random.Generator,
                           start: date, end: date) -> pd.DataFrame:
    window = _window_mask(frame, start, end)
    if cause.dimension == "global":
        dates = pd.to_datetime(frame.loc[window, "order_date"]).dt.normalize()
        unique_days = np.array(sorted(dates.unique()))
        if len(unique_days) == 0:
            return frame
        n_days = max(1, int(round(len(unique_days) * min(cause.magnitude, 0.6))))
        outage_days = rng.choice(unique_days, size=n_days, replace=False)
        drop = window & pd.to_datetime(frame["order_date"]).dt.normalize().isin(outage_days).to_numpy()
    else:
        drop = window & (frame[cause.dimension] == cause.segment).to_numpy()
    return frame.drop(index=frame.index[drop])


def _apply_promotion(frame: pd.DataFrame, cause: Cause, rng: np.random.Generator,
                     start: date, end: date) -> pd.DataFrame:
    mask = _window_mask(frame, start, end) & (frame[cause.dimension] == cause.segment).to_numpy()
    pool_idx = frame.index[mask]
    if len(pool_idx) == 0:
        return frame
    n_extra = int(round(len(pool_idx) * cause.magnitude))
    if n_extra <= 0:
        return frame
    chosen = rng.choice(pool_idx, size=n_extra, replace=True)
    extra = frame.loc[chosen].copy()
    extra["order_id"] = [f"{oid}-P{i:05d}" for i, oid in enumerate(extra["order_id"])]
    # keep the promotion inside the campaign window
    offsets = rng.integers(0, (pd.Timestamp(end) - pd.Timestamp(start)).days + 1, size=n_extra)
    extra["order_date"] = pd.Timestamp(start) + pd.to_timedelta(offsets, unit="D")
    return pd.concat([frame, extra], ignore_index=True)


_APPLIERS: dict[str, Callable[..., pd.DataFrame]] = {
    "segment_drop": _apply_segment_drop,
    "price_change": _apply_price_change,
    "mix_shift": _apply_mix_shift,
    "tracking_outage": _apply_tracking_outage,
    "promotion": _apply_promotion,
}


def apply_cause(frame: pd.DataFrame, cause: Cause, seed: int,
                start: date, end: date) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    applier = _APPLIERS[cause.cause_type]
    result = applier(frame, cause, rng, start, end)
    return result.reset_index(drop=True)


def inject(base: pd.DataFrame, incident: Incident, measure: bool = True) -> InjectionResult:
    """Apply an incident's causes in order and measure their effects."""
    frame = base.copy()
    frame["order_date"] = pd.to_datetime(frame["order_date"])
    base_metric = metric_value(frame, incident.target_metric, incident.start, incident.end) if measure else float("nan")
    effects: list[float] = []
    for i, cause in enumerate(incident.causes):
        before = metric_value(frame, incident.target_metric, incident.start, incident.end) if measure else float("nan")
        frame = apply_cause(frame, cause, incident.seed + 17 * i, incident.start, incident.end)
        after = metric_value(frame, incident.target_metric, incident.start, incident.end) if measure else float("nan")
        effects.append(float(after - before) if measure else float("nan"))
    total = metric_value(frame, incident.target_metric, incident.start, incident.end) if measure else float("nan")
    if measure:
        incident.true_effects = {
            "metric": incident.target_metric,
            "baseline_value": float(base_metric),
            "total": float(total - base_metric),
            "total_pct": float((total - base_metric) / abs(base_metric)) if base_metric else None,
            "per_cause": effects,
            "primary": effects[0] if effects else None,
            "secondary": effects[1] if len(effects) > 1 else None,
        }
    return InjectionResult(incident=incident, frame=frame)


def summarize_segments(frame: pd.DataFrame, dimension: str, min_daily: float = 1.0) -> pd.DataFrame:
    """Volume / AOV / late-rate summary used to build incident catalogs."""
    days = max(1, pd.to_datetime(frame["order_date"]).dt.normalize().nunique())
    grouped = (
        frame.groupby(dimension)
        .agg(orders=("order_id", "nunique"), revenue=("order_value", "sum"))
        .reset_index()
    )
    grouped["orders_per_day"] = grouped["orders"] / days
    grouped["aov"] = grouped["revenue"] / grouped["orders"]
    return grouped.loc[grouped["orders_per_day"] >= min_daily].sort_values("orders", ascending=False)


def daily_metric(frame: pd.DataFrame, metric: str, start, end) -> list[dict]:
    """Daily KPI values for charting (same semantics as the metric layer)."""
    dates = pd.to_datetime(frame["order_date"]).dt.normalize()
    subset = frame.loc[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))].copy()
    if subset.empty:
        return []
    subset["_date"] = dates.loc[subset.index]
    rows: list[dict] = []
    for day, part in subset.groupby("_date"):
        orders = part["order_id"].nunique()
        revenue = float(part["order_value"].sum())
        delivered = part.loc[part["delivered"].astype(bool)]
        if metric == "revenue":
            value = revenue
        elif metric == "orders":
            value = float(orders)
        elif metric == "aov":
            value = revenue / orders if orders else None
        elif metric == "late_delivery_rate":
            value = float(delivered["late"].mean()) if len(delivered) else None
        else:
            raise ValueError(metric)
        rows.append({"date": day.date().isoformat(), "value": value})
    return rows
