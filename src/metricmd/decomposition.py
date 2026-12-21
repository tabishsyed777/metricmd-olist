"""Deterministic decomposition of a metric movement.

Given a fact table and a window, the engine compares the window with a
symmetric baseline (the four weeks before plus two weeks after) and attributes
the movement to dimension segments.  A symmetric baseline matters on growing
marketplaces: a pre-only baseline would mistake trend for an incident.

For ratio metrics (AOV, late rate) a segment's movement splits into

    rate effect  = w0 * (r1 - r0)
    mix effect   = r0 * (w1 - w0)
    interaction  = (w1 - w0) * (r1 - r0)

with the interaction split evenly between rate and mix.  Multi-dimension
attribution uses exact Shapley values over a game whose value is the total
absolute cell contribution at a given dimension grain.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# dataclasses
# --------------------------------------------------------------------------- #
@dataclass
class SegmentContribution:
    dimension: str
    segment: str
    contribution: float
    rate_effect: float
    mix_effect: float
    actual_value: float
    expected_value: float
    actual_rate: float
    expected_rate: float
    actual_weight: float
    expected_weight: float
    orders_actual: float = 0.0
    orders_expected: float = 0.0
    revenue_actual: float = 0.0
    revenue_expected: float = 0.0
    aov_actual: float = 0.0
    aov_expected: float = 0.0

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class DimensionAttribution:
    dimension: str
    total_contribution: float
    rate_effect: float
    mix_effect: float
    shapley_value: float = 0.0
    shapley_share: float = 0.0
    segments: list[SegmentContribution] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "dimension": self.dimension,
            "total_contribution": self.total_contribution,
            "rate_effect": self.rate_effect,
            "mix_effect": self.mix_effect,
            "shapley_value": self.shapley_value,
            "shapley_share": self.shapley_share,
            "segments": [s.to_dict() for s in self.segments],
        }


@dataclass
class DecompositionResult:
    metric: str
    start: str
    end: str
    baseline_start: str
    baseline_end: str
    actual_value: float
    expected_value: float
    total_delta: float
    total_delta_pct: float
    rate_effect: float
    mix_effect: float
    dimensions: dict[str, DimensionAttribution]
    shapley: dict[str, float]
    combinations: list[dict] = field(default_factory=list)

    def top_segments(self, limit: int = 10) -> list[SegmentContribution]:
        rows: list[SegmentContribution] = []
        for attribution in self.dimensions.values():
            rows.extend(attribution.segments)
        rows.sort(key=lambda s: abs(s.contribution), reverse=True)
        return rows[:limit]

    def top_dimension(self) -> str | None:
        if not self.shapley:
            return None
        return max(self.shapley, key=self.shapley.get)

    def to_dict(self) -> dict:
        return {
            "metric": self.metric,
            "start": self.start,
            "end": self.end,
            "baseline_start": self.baseline_start,
            "baseline_end": self.baseline_end,
            "actual_value": self.actual_value,
            "expected_value": self.expected_value,
            "total_delta": self.total_delta,
            "total_delta_pct": self.total_delta_pct,
            "rate_effect": self.rate_effect,
            "mix_effect": self.mix_effect,
            "dimensions": {k: v.to_dict() for k, v in self.dimensions.items()},
            "shapley": self.shapley,
            "combinations": self.combinations,
        }


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _slice(frame: pd.DataFrame, start, end) -> pd.DataFrame:
    dates = pd.to_datetime(frame["order_date"])
    return frame.loc[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))]


def _metric_value(frame: pd.DataFrame, metric: str) -> float:
    if metric == "revenue":
        return float(frame["order_value"].sum())
    if metric == "orders":
        return float(frame["order_id"].nunique())
    if metric == "aov":
        n = frame["order_id"].nunique()
        return float(frame["order_value"].sum() / n) if n else float("nan")
    if metric == "late_delivery_rate":
        delivered = frame.loc[frame["delivered"].astype(bool)]
        return float(delivered["late"].mean()) if len(delivered) else float("nan")
    raise ValueError(metric)


def _metric_aggregates(frame: pd.DataFrame, metric: str, dims: Sequence[str]) -> pd.DataFrame:
    work = frame.copy()
    work["_orders"] = work["order_id"]
    if metric == "revenue":
        work["_num"] = work["order_value"]
        work["_den"] = 1.0
    elif metric == "orders":
        work["_num"] = 1.0
        work["_den"] = 1.0
    elif metric == "aov":
        work["_num"] = work["order_value"]
        work["_den"] = 1.0
    elif metric == "late_delivery_rate":
        delivered = work["delivered"].astype(bool)
        work["_num"] = (delivered & work["late"].astype(bool)).astype(float)
        work["_den"] = delivered.astype(float)
    else:
        raise ValueError(f"unknown metric {metric!r}")

    if metric in ("revenue", "aov"):
        agg = work.groupby(list(dims), dropna=False).agg(
            numerator=("_num", "sum"),
            orders=("_orders", "nunique"),
            revenue=("order_value", "sum"),
        )
        agg["denominator"] = agg["orders"]
    elif metric == "orders":
        agg = work.groupby(list(dims), dropna=False).agg(
            numerator=("_orders", "nunique"),
            orders=("_orders", "nunique"),
            revenue=("order_value", "sum"),
        )
        agg["denominator"] = agg["orders"]
    else:  # late rate
        agg = work.groupby(list(dims), dropna=False).agg(
            numerator=("_num", "sum"),
            denominator=("_den", "sum"),
            orders=("_orders", "nunique"),
            revenue=("order_value", "sum"),
        )
    agg = agg.reset_index()
    agg["rate"] = np.where(agg["denominator"] > 0, agg["numerator"] / agg["denominator"], 0.0)
    agg["aov"] = np.where(agg["orders"] > 0, agg["revenue"] / agg["orders"], 0.0)
    return agg


def _cell_contribution(metric: str, baseline: pd.DataFrame, window: pd.DataFrame,
                       dims: Sequence[str], baseline_days: int, window_days: int) -> pd.DataFrame:
    """Per-cell contribution at a given dimension grain."""
    a0 = _metric_aggregates(baseline, metric, list(dims))
    a1 = _metric_aggregates(window, metric, list(dims))
    keys = list(dims)
    columns = keys + ["numerator", "denominator", "rate", "orders", "revenue"]
    if keys:
        merged = a0[columns].merge(a1[columns], on=keys, how="outer", suffixes=("_0", "_1"))
    else:
        merged = pd.DataFrame([{
            "numerator_0": a0["numerator"].sum(),
            "denominator_0": a0["denominator"].sum(),
            "numerator_1": a1["numerator"].sum(),
            "denominator_1": a1["denominator"].sum(),
            "rate_0": a0["rate"].iloc[0],
            "rate_1": a1["rate"].iloc[0],
        }])
    merged = merged.fillna(0.0)
    if metric in ("aov", "late_delivery_rate"):
        den0 = merged["denominator_0"].sum() or 1.0
        den1 = merged["denominator_1"].sum() or 1.0
        merged["w0"] = merged["denominator_0"] / den0
        merged["w1"] = merged["denominator_1"] / den1
        merged["contribution"] = merged["w1"] * merged["rate_1"] - merged["w0"] * merged["rate_0"]
    else:
        merged["contribution"] = (
            merged["numerator_1"] - merged["numerator_0"] / baseline_days * window_days
        )
    return merged


def _game_value(metric: str, baseline: pd.DataFrame, window: pd.DataFrame,
                dims: Sequence[str], baseline_days: int, window_days: int) -> float:
    if not dims:
        return 0.0
    cells = _cell_contribution(metric, baseline, window, dims, baseline_days, window_days)
    return float(cells["contribution"].abs().sum())


def _combination_contributions(metric: str, baseline: pd.DataFrame, window: pd.DataFrame,
                               dims: Sequence[str], baseline_days: int, window_days: int,
                               limit: int = 12) -> list[dict]:
    cells = _cell_contribution(metric, baseline, window, dims, baseline_days, window_days)
    rows = []
    for _, row in cells.iterrows():
        label = " | ".join(str(row[d]) for d in dims) if dims else "all"
        rows.append({
            "segments": {d: str(row[d]) for d in dims},
            "label": label,
            "contribution": float(row["contribution"]),
        })
    rows.sort(key=lambda r: abs(r["contribution"]), reverse=True)
    return rows[:limit]


def _finest_rate_mix(metric: str, baseline: pd.DataFrame, window: pd.DataFrame,
                     dims: Sequence[str], baseline_days: int, window_days: int) -> tuple[float, float]:
    cells = _cell_contribution(metric, baseline, window, dims, baseline_days, window_days)
    if metric not in ("aov", "late_delivery_rate"):
        return float(cells["contribution"].sum()), 0.0
    rate = (cells["w0"] * (cells["rate_1"] - cells["rate_0"])
            + 0.5 * (cells["w1"] - cells["w0"]) * (cells["rate_1"] - cells["rate_0"]))
    mix = (cells["rate_0"] * (cells["w1"] - cells["w0"])
           + 0.5 * (cells["w1"] - cells["w0"]) * (cells["rate_1"] - cells["rate_0"]))
    return float(rate.sum()), float(mix.sum())


# --------------------------------------------------------------------------- #
# core
# --------------------------------------------------------------------------- #
def decompose(
    frame: pd.DataFrame,
    metric: str,
    start,
    end,
    dimensions: Sequence[str] = ("state", "category", "payment_type"),
    baseline_days: int = 28,
    post_baseline_days: int = 14,
    min_segment_share: float = 0.01,
) -> DecompositionResult:
    dimensions = tuple(dict.fromkeys(dimensions))
    if min_segment_share > 0:
        frame = frame.copy()
        for dimension in dimensions:
            values = frame[dimension].astype(str)
            shares = values.value_counts(normalize=True)
            keep = set(shares[shares >= min_segment_share].index)
            frame[dimension] = values.where(values.isin(keep), "other")
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    window_days = (end_ts - start_ts).days + 1

    pre_end = start_ts - pd.Timedelta(days=1)
    pre_start = pre_end - pd.Timedelta(days=baseline_days - 1)
    post_start = end_ts + pd.Timedelta(days=1)
    post_end = end_ts + pd.Timedelta(days=post_baseline_days)
    pre = _slice(frame, pre_start, pre_end)
    post = _slice(frame, post_start, post_end)
    baseline = pd.concat([pre, post], ignore_index=True) if len(post) else pre
    window = _slice(frame, start_ts, end_ts)
    if window.empty or baseline.empty:
        raise ValueError("cannot decompose an empty window or baseline")

    baseline_day_count = baseline_days + (post_baseline_days if len(post) else 0)
    is_ratio = metric in ("aov", "late_delivery_rate")
    total_actual = _metric_value(window, metric)
    total_expected = _metric_value(baseline, metric)
    if not is_ratio:
        total_expected = total_expected / baseline_day_count * window_days
    delta = total_actual - total_expected

    # ---- one-way attributions ----------------------------------------------
    attributions: dict[str, DimensionAttribution] = {}
    for dimension in dimensions:
        a0 = _metric_aggregates(baseline, metric, [dimension]).set_index(dimension)
        a1 = _metric_aggregates(window, metric, [dimension]).set_index(dimension)
        index = sorted(set(a0.index) | set(a1.index), key=str)
        segments: list[SegmentContribution] = []
        rate_total = mix_total = 0.0
        den0_total = max(float(a0["denominator"].sum()), 1e-12)
        den1_total = max(float(a1["denominator"].sum()), 1e-12)
        for segment in index:
            r0 = float(a0.loc[segment, "rate"]) if segment in a0.index else 0.0
            r1 = float(a1.loc[segment, "rate"]) if segment in a1.index else 0.0
            n0 = float(a0.loc[segment, "denominator"]) if segment in a0.index else 0.0
            n1 = float(a1.loc[segment, "denominator"]) if segment in a1.index else 0.0
            w0, w1 = n0 / den0_total, n1 / den1_total
            if is_ratio:
                rate_effect = w0 * (r1 - r0) + 0.5 * (w1 - w0) * (r1 - r0)
                mix_effect = r0 * (w1 - w0) + 0.5 * (w1 - w0) * (r1 - r0)
                contribution = w1 * r1 - w0 * r0
            else:
                numerator_0 = float(a0.loc[segment, "numerator"]) if segment in a0.index else 0.0
                numerator_1 = float(a1.loc[segment, "numerator"]) if segment in a1.index else 0.0
                contribution = numerator_1 - numerator_0 / baseline_day_count * window_days
                rate_effect, mix_effect = contribution, 0.0
            rate_total += rate_effect
            mix_total += mix_effect
            segments.append(SegmentContribution(
                dimension=dimension,
                segment=str(segment),
                contribution=float(contribution),
                rate_effect=float(rate_effect),
                mix_effect=float(mix_effect),
                actual_value=float(r1 * w1 if is_ratio else
                                   (a1.loc[segment, "numerator"] if segment in a1.index else 0.0)),
                expected_value=float(
                    r0 * w0 if is_ratio else
                    ((a0.loc[segment, "numerator"] if segment in a0.index else 0.0)
                     / baseline_day_count * window_days)
                ),
                actual_rate=float(r1),
                expected_rate=float(r0),
                actual_weight=float(w1),
                expected_weight=float(w0),
                orders_actual=float(a1.loc[segment, "orders"]) if segment in a1.index else 0.0,
                orders_expected=(
                    float(a0.loc[segment, "orders"]) / baseline_day_count * window_days
                    if segment in a0.index else 0.0),
                revenue_actual=float(a1.loc[segment, "revenue"]) if segment in a1.index else 0.0,
                revenue_expected=(
                    float(a0.loc[segment, "revenue"]) / baseline_day_count * window_days
                    if segment in a0.index else 0.0),
                aov_actual=float(a1.loc[segment, "aov"]) if segment in a1.index else 0.0,
                aov_expected=float(a0.loc[segment, "aov"]) if segment in a0.index else 0.0,
            ))
        segments.sort(key=lambda s: abs(s.contribution), reverse=True)
        attributions[dimension] = DimensionAttribution(
            dimension=dimension,
            total_contribution=float(sum(s.contribution for s in segments)),
            rate_effect=float(rate_total),
            mix_effect=float(mix_total),
            segments=segments,
        )

    # ---- Shapley over dimensions -------------------------------------------
    values = {
        tuple(sorted(subset)): _game_value(metric, baseline, window, list(subset),
                                           baseline_day_count, window_days)
        for size in range(1, len(dimensions) + 1)
        for subset in combinations(dimensions, size)
    }
    values[()] = 0.0
    n = len(dimensions)
    shapley: dict[str, float] = {}
    for dimension in dimensions:
        others = [d for d in dimensions if d != dimension]
        total = 0.0
        for size in range(len(others) + 1):
            for subset in combinations(others, size):
                without = values.get(tuple(sorted(subset)), 0.0)
                with_d = values.get(tuple(sorted((*subset, dimension))), 0.0)
                weight = factorial(size) * factorial(n - size - 1) / factorial(n)
                total += weight * (with_d - without)
        shapley[dimension] = float(total)
    denominator = sum(abs(v) for v in shapley.values()) or 1.0
    for attribution in attributions.values():
        attribution.shapley_value = shapley.get(attribution.dimension, 0.0)
        attribution.shapley_share = abs(shapley.get(attribution.dimension, 0.0)) / denominator

    combination_rows = _combination_contributions(metric, baseline, window, list(dimensions),
                                                  baseline_day_count, window_days)
    finest_rate, finest_mix = _finest_rate_mix(metric, baseline, window, list(dimensions),
                                               baseline_day_count, window_days)

    return DecompositionResult(
        metric=metric,
        start=str(start_ts.date()),
        end=str(end_ts.date()),
        baseline_start=str(pre_start.date()),
        baseline_end=str(post_end.date()) if len(post) else str(pre_end.date()),
        actual_value=float(total_actual),
        expected_value=float(total_expected),
        total_delta=float(delta),
        total_delta_pct=float(delta / total_expected) if total_expected else 0.0,
        rate_effect=float(finest_rate),
        mix_effect=float(finest_mix),
        dimensions=attributions,
        shapley=shapley,
        combinations=combination_rows,
    )
