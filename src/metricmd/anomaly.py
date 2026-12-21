"""Anomaly detection with STL decomposition and robust z-scores.

Each candidate series (overall KPI or a dimension segment) is decomposed into
trend / weekly seasonality / residual with a robust STL.  Anomalies are days
whose residual is far from the residual median in MAD units.  Contiguous
anomalous days are clustered, expanded while the residual keeps the same sign,
and ranked by peak z-score and cluster length.

``scan_metric`` is the entry point used by the investigation pipeline: it
scans the overall series plus every sufficiently large segment of the requested
dimensions and returns the anomalies intersecting a focus window.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

from .metric_layer import MetricLayer


@dataclass
class Anomaly:
    metric: str
    dimension: str
    segment: str
    start: date
    end: date
    peak_date: date
    z: float
    effect_pct: float
    direction: str
    score: float
    series: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "metric": self.metric,
            "dimension": self.dimension,
            "segment": self.segment,
            "start": str(self.start),
            "end": str(self.end),
            "peak_date": str(self.peak_date),
            "z": float(self.z),
            "effect_pct": float(self.effect_pct),
            "direction": self.direction,
            "score": float(self.score),
            "series": self.series,
        }


def robust_z(values: Iterable[float]) -> np.ndarray:
    arr = np.asarray(list(values), dtype=float)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros_like(arr)
    median = float(np.median(finite))
    mad = float(np.median(np.abs(finite - median)))
    if mad < 1e-12:
        scale = float(np.std(finite))
    else:
        scale = 1.4826 * mad
    if scale < 1e-12:
        return np.zeros_like(arr)
    return (arr - median) / scale


def _prepare(series: pd.Series, fill_missing: float | None = None) -> pd.Series:
    series = pd.to_numeric(series, errors="coerce")
    series = series[~series.index.duplicated(keep="last")].sort_index()
    index = pd.date_range(series.index.min(), series.index.max(), freq="D")
    series = series.reindex(index).astype(float)
    if fill_missing is not None:
        series = series.fillna(fill_missing)
    elif series.isna().any():
        series = series.interpolate(limit_direction="both").ffill().bfill()
    return series


def stl_residuals(series: pd.Series, transform: bool = True,
                  smooth: int = 1, fill_missing: float | None = None) -> tuple[pd.Series, np.ndarray]:
    """Return (prepared series, robust z-scores of the STL residual)."""
    prepared = _prepare(series, fill_missing=fill_missing)
    if smooth > 1:
        # ratio metrics are noisy at daily grain; a short centred average keeps
        # the level shift visible without inventing a trend
        prepared = (prepared.rolling(smooth, center=True, min_periods=max(2, smooth // 2))
                    .mean().interpolate(limit_direction="both").ffill().bfill())
    if len(prepared) < 21:
        return prepared, np.zeros(len(prepared))
    endog = np.log1p(np.maximum(prepared.to_numpy(), 0.0)) if transform else prepared.to_numpy()
    # a stiff trend is essential: a flexible one absorbs multi-week level shifts
    trend_window = min(181, max(7, (len(prepared) // 2) | 1))
    stl = STL(endog, period=7, robust=True, trend=trend_window)
    residual = stl.fit().resid
    return prepared, robust_z(residual)


def detect_series(
    series: pd.Series,
    metric: str,
    dimension: str,
    segment: str,
    threshold: float = 4.0,
    min_days: int = 2,
    transform: bool = True,
    with_series: bool = False,
    max_span: int = 30,
    smooth: int = 1,
) -> list[Anomaly]:
    prepared, z = stl_residuals(series, transform=transform, smooth=smooth)
    if len(prepared) < 21 or not np.isfinite(z).any():
        return []
    flags = np.abs(z) >= threshold
    anomalies: list[Anomaly] = []
    i = 0
    n = len(flags)
    while i < n:
        if not flags[i]:
            i += 1
            continue
        last = i
        j = i
        while j + 1 < n:
            if flags[j + 1]:
                j += 1
                last = j
            elif j + 2 < n and flags[j + 2]:
                j += 2
                last = j
            else:
                break
        flagged_days = int(flags[i:last + 1].sum())
        if flagged_days >= min_days:
            local = np.abs(z[i:last + 1])
            peak = int(i + np.argmax(local))
            sign = np.sign(z[peak]) or 1.0
            left, right = peak, peak
            while left > 0 and np.sign(z[left - 1]) == sign and abs(z[left - 1]) > 1.5 and peak - left < max_span:
                left -= 1
            while right < n - 1 and np.sign(z[right + 1]) == sign and abs(z[right + 1]) > 1.5 and right - peak < max_span:
                right += 1
            window = prepared.iloc[left:right + 1]
            outside = prepared.loc[~prepared.index.isin(window.index)]
            baseline = float(outside.median()) if len(outside) else float(prepared.median())
            if metric == "late_delivery_rate":
                effect = float(window.mean() - outside.mean()) if len(outside) else 0.0
            else:
                effect = float(window.mean() / baseline - 1.0) if baseline else 0.0
            score = float(np.max(local)) * float(np.sqrt(max(flagged_days, 1)))
            payload: list[dict] = []
            if with_series:
                lo = max(0, left - 7)
                hi = min(n, right + 8)
                for k in range(lo, hi):
                    payload.append({
                        "date": prepared.index[k].date().isoformat(),
                        "value": float(prepared.iloc[k]),
                        "z": float(z[k]),
                    })
            anomalies.append(
                Anomaly(
                    metric=metric,
                    dimension=dimension,
                    segment=segment,
                    start=prepared.index[left].date(),
                    end=prepared.index[right].date(),
                    peak_date=prepared.index[peak].date(),
                    z=float(np.max(local)),
                    effect_pct=effect,
                    direction="up" if sign > 0 else "down",
                    score=score,
                    series=payload,
                )
            )
        i = last + 1
    return anomalies


def detect_window_anomaly(
    series: pd.Series,
    metric: str,
    dimension: str,
    segment: str,
    focus_start,
    focus_end,
    threshold: float = 4.0,
    min_peak_z: float = 1.8,
    transform: bool = True,
    smooth: int = 1,
) -> Anomaly | None:
    """Aggregate STL residual z-scores over the investigation window.

    A sustained 20% shift can have a per-day z below 2 while its average over
    two weeks is decisive.  The scan statistic is ``|mean(z)| * sqrt(n)``, with
    a minimum peak z so a flat but biased series cannot pass on its own.
    """
    prepared, z = stl_residuals(
        series, transform=transform, smooth=smooth,
        fill_missing=0.0 if metric in ("revenue", "orders") else None,
    )
    if len(prepared) < 21:
        return None
    focus_start, focus_end = pd.Timestamp(focus_start), pd.Timestamp(focus_end)
    mask = (prepared.index >= focus_start) & (prepared.index <= focus_end)
    if int(mask.sum()) < 5:
        return None
    z_window = z[mask]
    z_window = z_window[np.isfinite(z_window)]
    if len(z_window) < 5:
        return None
    mean_z = float(np.mean(z_window))
    peak_z = float(np.max(np.abs(z_window)))
    statistic = abs(mean_z) * np.sqrt(len(z_window))
    if peak_z < min_peak_z or statistic < threshold:
        return None
    window_values = prepared.loc[mask]
    outside = prepared.loc[~mask]
    baseline = float(outside.median()) if len(outside) else float(prepared.median())
    if metric == "late_delivery_rate":
        effect = float(window_values.mean() - outside.mean()) if len(outside) else 0.0
    else:
        effect = float(window_values.mean() / baseline - 1.0) if baseline else 0.0
    peak_offset = int(np.argmax(np.abs(z_window)))
    peak_date = prepared.index[mask][peak_offset].date()
    return Anomaly(
        metric=metric,
        dimension=dimension,
        segment=segment,
        start=focus_start.date(),
        end=focus_end.date(),
        peak_date=peak_date,
        z=peak_z,
        effect_pct=effect,
        direction="up" if mean_z > 0 else "down",
        score=float(statistic),
    )


def scan_metric(
    ml: MetricLayer,
    metric: str,
    focus_start,
    focus_end,
    dimensions: Iterable[str] = ("state", "category", "payment_type"),
    threshold: float = 4.0,
    min_volume: float = 8.0,
    min_days: int = 2,
    max_results: int = 20,
    with_series: int = 3,
) -> list[Anomaly]:
    """Scan the overall KPI and all large segments, keep anomalies near the focus window."""
    definition = ml.get(metric)
    transform = metric != "late_delivery_rate"
    smooth = 7 if metric in ("aov", "late_delivery_rate") else 1
    start = pd.Timestamp(focus_start) - pd.Timedelta(days=45)
    end = pd.Timestamp(focus_end) + pd.Timedelta(days=21)
    data_start, data_end = _data_range(ml)
    start = max(start, pd.Timestamp(data_start))
    end = min(end, pd.Timestamp(data_end))
    focus_start, focus_end = pd.Timestamp(focus_start), pd.Timestamp(focus_end)
    anomalies: list[Anomaly] = []

    overall = ml.daily(metric, data_start, data_end)
    if not overall.empty:
        series = overall.set_index("date")["value"]
        found = detect_window_anomaly(series, metric, "overall", "all", focus_start, focus_end,
                                      threshold, transform=transform, smooth=smooth)
        if found:
            anomalies.append(found)

    for dimension in dimensions:
        if dimension not in definition.allowed_dimensions:
            continue
        long = ml.daily_long(metric, data_start, data_end, dimension)
        if long.empty:
            continue
        for segment, group in long.groupby("segment"):
            if float(group["denominator"].mean()) < min_volume:
                continue
            series = group.set_index("date")["value"]
            found = detect_window_anomaly(series, metric, dimension, str(segment),
                                          focus_start, focus_end, threshold,
                                          transform=transform, smooth=smooth)
            if found:
                anomalies.append(found)

    # one anomaly per segment, strongest first
    deduped: dict[tuple[str, str], Anomaly] = {}
    for anomaly in anomalies:
        key = (anomaly.dimension, anomaly.segment)
        if key not in deduped or anomaly.score > deduped[key].score:
            deduped[key] = anomaly
    kept = sorted(deduped.values(), key=lambda a: a.score, reverse=True)[:max_results]
    for anomaly in kept[:with_series]:
        series = _prepare(_series_for(ml, metric, anomaly.dimension, anomaly.segment,
                                      data_start, data_end))
        if series.empty:
            continue
        _, z = stl_residuals(series, transform=transform, smooth=smooth)
        dates = series.index
        lo = max(0, dates.get_loc(pd.Timestamp(anomaly.start)) - 7)
        hi = min(len(dates), dates.get_loc(pd.Timestamp(anomaly.end)) + 8)
        anomaly.series = [
            {"date": dates[k].date().isoformat(), "value": float(series.iloc[k]), "z": float(z[k])}
            for k in range(lo, hi)
        ]
    return kept


def _series_for(ml: MetricLayer, metric: str, dimension: str, segment: str,
                data_start, data_end) -> pd.Series:
    if dimension == "overall":
        frame = ml.daily(metric, data_start, data_end)
        return frame.set_index("date")["value"]
    frame = ml.daily_long(metric, data_start, data_end, dimension)
    frame = frame.loc[frame["segment"].astype(str) == segment]
    return frame.set_index("date")["value"]


def _data_range(ml: MetricLayer) -> tuple[date, date]:
    row = ml.con.execute(f"SELECT min(order_date), max(order_date) FROM {ml.fact_table}").fetchone()
    return row[0], row[1]


def kpi_markers(ml: MetricLayer, metric: str, threshold: float = 4.0) -> list[dict]:
    """Anomaly markers for an overall KPI tile."""
    data_start, data_end = _data_range(ml)
    frame = ml.daily(metric, data_start, data_end)
    if frame.empty:
        return []
    series = frame.set_index("date")["value"]
    anomalies = detect_series(series, metric, "overall", "all", threshold, min_days=2,
                              transform=metric != "late_delivery_rate")
    return [a.to_dict() for a in anomalies]
