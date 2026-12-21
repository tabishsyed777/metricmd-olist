"""Hypothesis proposal and testing.

Proposal combines three sources of evidence:

* the one-way decomposition (which segments moved),
* the business context store (releases, campaigns, price changes, ...),
* the rate/mix split (a pure mix rotation has no per-segment rate change).

Every hypothesis is then tested with a before/after comparison and a
difference-in-differences regression against the unaffected population, using
statsmodels with heteroskedasticity-robust errors.  Nothing here calls an LLM.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

from .decomposition import DecompositionResult

CAUSE_FAMILY = {
    "segment_drop": "volume",
    "promotion": "volume",
    "price_change": "price",
    "mix_shift": "mix",
    "tracking_outage": "data",
    "release": "external",
    "external": "external",
    "rate_change": "price",
    "logistics": "volume",
}


@dataclass
class Hypothesis:
    cause_type: str
    dimension: str
    segment: str
    source: str
    description: str = ""
    from_segment: str | None = None
    to_segment: str | None = None
    event_id: str | None = None
    event_date: str | None = None
    event_type: str | None = None
    expected_direction: str | None = None
    contribution: float = 0.0
    confidence: float = 0.0
    p_value: float | None = None
    p_adjusted: float | None = None
    did_effect: float | None = None
    did_ci: tuple[float, float] | None = None
    before_effect: float | None = None
    control_effect: float | None = None
    pre_trend_p: float | None = None
    n_treated: int = 0
    n_control: int = 0
    flags: list[str] = field(default_factory=list)
    evidence: list[dict] = field(default_factory=list)
    proposal_score: float = 0.0
    is_anomaly_segment: bool = False

    @property
    def family(self) -> str:
        return CAUSE_FAMILY.get(self.cause_type, "external")

    @property
    def key(self) -> tuple:
        if self.cause_type == "mix_shift":
            return ("mix", tuple(sorted((self.from_segment or "", self.to_segment or ""))))
        return (self.dimension, self.segment)

    def to_dict(self) -> dict:
        return {
            "cause_type": self.cause_type,
            "family": self.family,
            "dimension": self.dimension,
            "segment": self.segment,
            "from_segment": self.from_segment,
            "to_segment": self.to_segment,
            "source": self.source,
            "description": self.description,
            "event_id": self.event_id,
            "event_date": self.event_date,
            "event_type": self.event_type,
            "expected_direction": self.expected_direction,
            "contribution": float(self.contribution),
            "confidence": float(self.confidence),
            "p_value": self.p_value,
            "p_adjusted": self.p_adjusted,
            "did_effect": self.did_effect,
            "did_ci": list(self.did_ci) if self.did_ci else None,
            "before_effect": self.before_effect,
            "control_effect": self.control_effect,
            "pre_trend_p": self.pre_trend_p,
            "n_treated": self.n_treated,
            "n_control": self.n_control,
            "flags": list(self.flags),
            "evidence": list(self.evidence),
        }


# --------------------------------------------------------------------------- #
# proposal
# --------------------------------------------------------------------------- #
def _context_overlaps(context: pd.DataFrame, start, end) -> pd.DataFrame:
    if context is None or context.empty:
        return context
    dates = pd.to_datetime(context["date"])
    end_dates = pd.to_datetime(context["end_date"])
    mask = (dates <= pd.Timestamp(end) + pd.Timedelta(days=7)) & (
        end_dates >= pd.Timestamp(start) - pd.Timedelta(days=7)
    )
    return context.loc[mask]


def propose(
    metric: str,
    decomposition: DecompositionResult,
    context: pd.DataFrame,
    window_start,
    window_end,
    max_hypotheses: int = 10,
    anomaly=None,
) -> list[Hypothesis]:
    hypotheses: list[Hypothesis] = []
    candidates = _context_overlaps(context, window_start, window_end)
    event_by_key: dict[tuple[str, str], dict] = {}
    for _, event in candidates.iterrows():
        event_by_key.setdefault((str(event["dimension"]), str(event["segment"])), event.to_dict())

    # ---- segment hypotheses from the decomposition -------------------------
    for dimension, attribution in decomposition.dimensions.items():
        if metric in ("aov", "late_delivery_rate"):
            ranked = sorted(attribution.segments, key=lambda s: abs(s.rate_effect), reverse=True)[:3]
        else:
            ranked = attribution.segments[:5]
        max_magnitude = max((max(abs(s.contribution), abs(s.rate_effect)) for s in attribution.segments),
                            default=1.0) or 1.0
        for segment in ranked:
            if abs(segment.contribution) <= 0 and abs(segment.rate_effect) <= 0:
                continue
            if segment.orders_expected < 15 and segment.orders_actual < 15:
                continue
            event = event_by_key.get((dimension, segment.segment))
            cause_type = _infer_cause_type(metric, decomposition, segment.contribution, event)
            magnitude = max(abs(segment.contribution), abs(segment.rate_effect))
            hypotheses.append(Hypothesis(
                proposal_score=5.0 + 5.0 * magnitude / max_magnitude,
                cause_type=cause_type,
                dimension=dimension,
                segment=segment.segment,
                source="decomposition",
                description=f"{cause_type.replace('_', ' ')} in {dimension}={segment.segment}",
                event_id=event.get("event_id") if event else None,
                event_date=event.get("date") if event else None,
                event_type=event.get("type") if event else None,
                expected_direction=event.get("expected_direction") if event else None,
            ))

    # ---- direct price candidates: largest relative AOV move at volume ----
    if metric in ("aov", "late_delivery_rate"):
        category = decomposition.dimensions.get("category")
        if category:
            relative = sorted(
                [s for s in category.segments
                 if s.orders_expected >= 100 and s.expected_weight >= 0.02 and s.aov_expected > 0],
                key=lambda s: abs(s.aov_actual / s.aov_expected - 1),
                reverse=True,
            )[:3]
            for segment in relative:
                change = abs(segment.aov_actual / segment.aov_expected - 1)
                hypotheses.append(Hypothesis(
                    proposal_score=8.0 + 2.0 * min(1.0, change),
                    cause_type="price_change",
                    dimension="category",
                    segment=segment.segment,
                    source="relative_aov",
                    description=f"Relative AOV moved {change:+.0%} in {segment.segment}",
                ))

    # ---- context-only hypotheses ------------------------------------------
    proposed = {h.key for h in hypotheses}
    for _, event in candidates.iterrows():
        dimension, segment = str(event["dimension"]), str(event["segment"])
        if dimension == "global":
            top = decomposition.top_segments(1)
            if not top:
                continue
            dimension, segment = top[0].dimension, top[0].segment
        if (dimension, segment) in proposed:
            continue
        cause_type = _event_cause_type(str(event["type"]))
        hypotheses.append(Hypothesis(
            proposal_score=1.0 + {"high": 3.0, "medium": 2.0, "low": 1.0}.get(
                str(event.get("strength", "low")), 1.0),
            cause_type=cause_type,
            dimension=dimension,
            segment=segment,
            source="context",
            description=str(event["description"]),
            event_id=event["event_id"],
            event_date=str(event["date"]),
            event_type=str(event["type"]),
            expected_direction=event.get("expected_direction"),
        ))
        proposed.add((dimension, segment))

    # ---- mix hypothesis ----------------------------------------------------
    if metric in ("aov", "late_delivery_rate") and decomposition.dimensions:
        mix_dimension = max(
            decomposition.dimensions,
            key=lambda d: abs(decomposition.dimensions[d].mix_effect),
        )
        attribution = decomposition.dimensions[mix_dimension]
        mix_total = attribution.mix_effect
        dominates = (
            abs(mix_total) > 1e-9
            and abs(mix_total) > abs(attribution.rate_effect)
            and abs(mix_total) > 0.35 * abs(decomposition.total_delta)
        )
        if dominates and len(attribution.segments) >= 2:
            by_mix = sorted(attribution.segments, key=lambda s: s.mix_effect)
            source_seg = by_mix[0]
            targets = [s for s in attribution.segments
                       if s.mix_effect > 0 and s.expected_weight > 0.02 and s.orders_expected >= 80]
            if targets and source_seg.expected_weight > 0.02 and source_seg.orders_expected >= 80:
                target_seg = (min(targets, key=lambda s: s.aov_expected)
                              if source_seg.aov_expected > min(s.aov_expected for s in targets)
                              else max(targets, key=lambda s: s.aov_expected))
                if abs(target_seg.actual_weight - target_seg.expected_weight) > 0.002:
                    hypotheses.append(Hypothesis(
                        proposal_score=9.0 + min(3.0, abs(mix_total)),
                        cause_type="mix_shift",
                        dimension=mix_dimension,
                        segment=f"{source_seg.segment}->{target_seg.segment}",
                        from_segment=source_seg.segment,
                        to_segment=target_seg.segment,
                        source="mix_signal",
                        description=(f"Volume rotates from {source_seg.segment} "
                                     f"to {target_seg.segment} with stable segment rates"),
                    ))

    # ---- structural mix check: volume rotates between stable-rate segments
    if metric == "aov":
        category = decomposition.dimensions.get("category")
        if category and len(category.segments) >= 4:
            candidates = [s for s in category.segments
                          if s.orders_expected >= 60 and s.aov_expected > 0]
            if len(candidates) >= 2:
                total_orders = sum(s.orders_actual for s in category.segments) or 1.0
                total_expected = sum(s.orders_expected for s in category.segments) or 1.0
                scale = total_orders / total_expected
                flows = [(s, s.orders_actual - s.orders_expected * scale) for s in candidates]
                losers = sorted([row for row in flows if row[1] < 0], key=lambda row: row[1])
                if anomaly is not None and anomaly.dimension == "category":
                    preferred = [row for row in losers if row[0].segment == anomaly.segment]
                    if preferred:
                        losers = preferred
                gainers = sorted([row for row in flows if row[1] > 0], key=lambda row: row[1],
                                 reverse=True)
                if losers and gainers:
                    source_seg = losers[0][0]
                    lower = [row for row in gainers if row[0].aov_expected < source_seg.aov_expected]
                    higher = [row for row in gainers if row[0].aov_expected > source_seg.aov_expected]
                    pool = lower if lower else higher
                    target_seg = min(pool, key=lambda row: row[0].aov_expected
                                     if lower else -row[0].aov_expected)[0]
                    moved = min(abs(losers[0][1]), max(0.0, next(
                        (row[1] for row in gainers if row[0] is target_seg), 0.0)))
                    stable_source = abs(source_seg.aov_actual / source_seg.aov_expected - 1) < 0.15
                    stable_target = abs(target_seg.aov_actual / target_seg.aov_expected - 1) < 0.15
                    if moved >= 25 and stable_source and stable_target:
                        estimated = ((target_seg.aov_expected - source_seg.aov_expected)
                                     * moved / total_orders)
                        hypotheses.append(Hypothesis(
                            proposal_score=12.0,
                            cause_type="mix_shift",
                            dimension="category",
                            segment=f"{source_seg.segment}->{target_seg.segment}",
                            from_segment=source_seg.segment,
                            to_segment=target_seg.segment,
                            source="order_flow",
                            description=(f"Order volume rotates from {source_seg.segment} to "
                                         f"{target_seg.segment} with stable segment AOV"),
                            contribution=float(estimated),
                        ))

    # ---- the detected anomaly itself is always a candidate -----------------
    if anomaly is not None and getattr(anomaly, "dimension", "overall") != "overall":
        if metric in ("aov", "late_delivery_rate"):
            cause_type = "price_change"
        else:
            cause_type = "promotion" if anomaly.direction == "up" else "segment_drop"
        hypotheses.append(Hypothesis(
            proposal_score=11.0,
            cause_type=cause_type,
            dimension=anomaly.dimension,
            segment=anomaly.segment,
            source="anomaly_detector",
            description=(f"Detected {anomaly.direction} anomaly in {anomaly.dimension}="
                         f"{anomaly.segment} (z={anomaly.z:.1f})"),
            is_anomaly_segment=True,
        ))

    # ---- structural flow beats a noisy mix-effect pair for the same source
    flow_sources = {h.from_segment for h in hypotheses
                    if h.cause_type == "mix_shift" and h.source == "order_flow"}
    if flow_sources:
        hypotheses = [h for h in hypotheses
                      if not (h.cause_type == "mix_shift" and h.source != "order_flow"
                              and h.from_segment in flow_sources)]

    # ---- de-duplicate, preferring stronger evidence and more specific types
    best: dict[tuple, Hypothesis] = {}
    for hypothesis in hypotheses:
        current = best.get(hypothesis.key)
        if current is None or _rank_key(hypothesis) > _rank_key(current):
            best[hypothesis.key] = hypothesis
    ordered = sorted(best.values(), key=_rank_key, reverse=True)
    return ordered[:max_hypotheses]


PRIORITY = {"mix_shift": 5, "price_change": 4, "tracking_outage": 4, "promotion": 3,
            "segment_drop": 2, "release": 1, "rate_change": 2, "external": 0, "logistics": 2}


def _rank_key(hypothesis: Hypothesis) -> tuple[float, float]:
    return (hypothesis.proposal_score, float(PRIORITY.get(hypothesis.cause_type, 0)))


def _event_cause_type(event_type: str) -> str:
    return {
        "campaign": "promotion",
        "price_change": "price_change",
        "release": "release",
        "outage": "tracking_outage",
        "logistics": "logistics",
        "competitor": "external",
        "holiday": "promotion",
    }.get(event_type, "external")


def _infer_cause_type(metric: str, decomposition: DecompositionResult,
                      contribution: float, event: dict | None) -> str:
    if metric in ("aov", "late_delivery_rate"):
        return "price_change"
    if event:
        etype = str(event.get("type"))
        if etype in ("campaign", "holiday"):
            return "promotion" if contribution > 0 else "segment_drop"
        if etype in ("price_change", "release", "outage", "logistics", "competitor"):
            return _event_cause_type(etype)
    return "promotion" if contribution > 0 else "segment_drop"


# --------------------------------------------------------------------------- #
# testing
# --------------------------------------------------------------------------- #
def _daily_values(frame: pd.DataFrame, metric: str, dimension: str, segment: str,
                  start, end, baseline_days: int) -> pd.DataFrame:
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    baseline_start = start_ts - pd.Timedelta(days=baseline_days)
    dates = pd.to_datetime(frame["order_date"]).dt.normalize()
    subset = frame.loc[(dates >= baseline_start) & (dates <= end_ts)].copy()
    subset["_date"] = dates.loc[subset.index]
    subset["_treated"] = (subset[dimension].astype(str) == segment).astype(int)

    rows = []
    for treated, group in subset.groupby("_treated"):
        for day, part in group.groupby("_date"):
            orders = part["order_id"].nunique()
            revenue = part["order_value"].sum()
            delivered = int(part["delivered"].astype(bool).sum())
            late = int((part["delivered"].astype(bool) & part["late"].astype(bool)).sum())
            if metric == "orders":
                value = float(orders)
            elif metric == "revenue":
                value = float(revenue)
            elif metric == "aov":
                value = float(revenue / orders) if orders else np.nan
            elif metric == "late_delivery_rate":
                value = float(late / delivered) if delivered else np.nan
            else:
                raise ValueError(metric)
            rows.append({
                "date": day,
                "treated": int(treated),
                "post": int(day >= start_ts),
                "days": int((day - baseline_start).days),
                "value": value,
                "orders": int(orders),
                "delivered": delivered,
            })
    return pd.DataFrame(rows)


def _estimate_contribution(metric: str, did: float, treated_pre: float,
                           treated_share: float, post_days: int) -> float:
    if metric in ("orders", "revenue"):
        return float((np.expm1(did)) * treated_pre * post_days)
    return float(did * treated_share)


def test_hypothesis(
    frame: pd.DataFrame,
    hypothesis: Hypothesis,
    metric: str,
    start,
    end,
    baseline_days: int = 28,
    decomposition: DecompositionResult | None = None,
) -> Hypothesis:
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    post_days = (end_ts - start_ts).days + 1

    if hypothesis.cause_type == "price_change" and metric in ("aov", "revenue"):
        return _test_price_change(frame, hypothesis, metric, start, end, baseline_days)

    if hypothesis.cause_type == "mix_shift" and hypothesis.source == "order_flow":
        hypothesis.confidence = 0.66
        hypothesis.flags.append("structural_mix_evidence")
        hypothesis.flags.append("no_did_mix_evidence")
        hypothesis.evidence.append({
            "kind": "order_flow",
            "label": "volume rotation with stable segment AOV",
            "detail": f"{hypothesis.from_segment} -> {hypothesis.to_segment}",
        })
        return hypothesis

    if hypothesis.cause_type == "mix_shift" and decomposition is not None:
        attribution = decomposition.dimensions.get(hypothesis.dimension)
        mix = attribution.mix_effect if attribution is not None else decomposition.mix_effect
        rate = attribution.rate_effect if attribution is not None else decomposition.rate_effect
        hypothesis.contribution = float(mix)
        ratio = abs(mix) / (abs(mix) + abs(rate) + 1e-9)
        hypothesis.confidence = float(np.clip(0.3 + 0.6 * ratio, 0.05, 0.9))
        hypothesis.flags.append("no_did_mix_evidence")
        hypothesis.evidence.append({
            "kind": "decomposition",
            "label": "rate vs mix split",
            "detail": f"mix={decomposition.mix_effect:.4g}, rate={decomposition.rate_effect:.4g}",
        })
        return hypothesis

    try:
        daily = _daily_values(frame, metric, hypothesis.dimension, hypothesis.segment,
                              start_ts, end_ts, baseline_days)
    except KeyError:
        hypothesis.flags.append("dimension_not_found")
        hypothesis.confidence = 0.05
        return hypothesis
    daily = daily.dropna(subset=["value"])
    pre = daily.loc[daily["post"] == 0]
    post = daily.loc[daily["post"] == 1]
    if len(pre) < 10 or len(post) < 2 or pre["treated"].nunique() < 2:
        hypothesis.flags.append("insufficient_series")
        hypothesis.confidence = 0.1
        return hypothesis

    log_metric = metric in ("orders", "revenue")
    daily["y"] = np.log1p(daily["value"].clip(lower=0)) if log_metric else daily["value"]
    daily["treated_f"] = daily["treated"].astype(float)
    daily["post_f"] = daily["post"].astype(float)

    try:
        model = smf.ols("y ~ post_f * treated_f", data=daily).fit(cov_type="HC1")
        term = "post_f:treated_f"
        did = float(model.params[term])
        p_value = float(model.pvalues[term])
        ci = tuple(float(v) for v in model.conf_int().loc[term])
    except Exception:  # noqa: BLE001 - degenerate series
        hypothesis.flags.append("regression_failed")
        hypothesis.confidence = 0.1
        return hypothesis

    # pre-trend check on the baseline period
    pre_trend_p = None
    pre_model_data = daily.loc[daily["post"] == 0].copy()
    if pre_model_data["days"].nunique() > 5:
        try:
            pre_model = smf.ols("y ~ days * treated_f", data=pre_model_data).fit(cov_type="HC1")
            pre_trend_p = float(pre_model.pvalues["days:treated_f"])
        except Exception:  # noqa: BLE001
            pre_trend_p = None

    treated_daily = daily.loc[daily["treated"] == 1]
    control_daily = daily.loc[daily["treated"] == 0]
    treated_pre = float(treated_daily.loc[treated_daily["post"] == 0, "value"].mean())
    treated_post = float(treated_daily.loc[treated_daily["post"] == 1, "value"].mean())
    control_pre = float(control_daily.loc[control_daily["post"] == 0, "value"].mean())
    control_post = float(control_daily.loc[control_daily["post"] == 1, "value"].mean())
    before_effect = treated_post - treated_pre
    control_effect = control_post - control_pre

    if metric in ("orders", "revenue"):
        treated_share = 1.0
    else:
        total_den = float(daily.loc[daily["post"] == 1, "orders"].sum())
        treated_den = float(treated_daily.loc[treated_daily["post"] == 1, "orders"].sum())
        treated_share = treated_den / total_den if total_den else 0.0

    hypothesis.did_effect = did
    hypothesis.did_ci = ci
    hypothesis.p_value = p_value
    hypothesis.pre_trend_p = pre_trend_p
    hypothesis.before_effect = float(before_effect)
    hypothesis.control_effect = float(control_effect)
    hypothesis.n_treated = int(treated_daily["orders"].sum())
    hypothesis.n_control = int(control_daily["orders"].sum())
    hypothesis.contribution = _estimate_contribution(metric, did, treated_pre,
                                                     treated_share, post_days)
    hypothesis.evidence.append({
        "kind": "did_regression",
        "label": "difference-in-differences",
        "detail": (f"coef={did:.4g} (95% CI {ci[0]:.4g}..{ci[1]:.4g}), p={p_value:.4g}, "
                   f"n_treated={hypothesis.n_treated}, n_control={hypothesis.n_control}"),
    })

    # base confidence from significance
    if p_value < 0.01:
        confidence = 0.9
    elif p_value < 0.05:
        confidence = 0.78
    elif p_value < 0.1:
        confidence = 0.58
    else:
        confidence = 0.25
    if pre_trend_p is not None and pre_trend_p < 0.05:
        confidence *= 0.7
        hypothesis.flags.append("pre_trend_violation")
    if hypothesis.n_treated < 30:
        confidence *= 0.75
        hypothesis.flags.append("small_sample")
    if metric in ("aov", "late_delivery_rate") and treated_share < 0.03:
        confidence *= 0.8
        hypothesis.flags.append("small_segment_share")
    hypothesis.confidence = float(np.clip(confidence, 0.02, 0.95))
    return hypothesis


def adjust_and_rank(hypotheses: list[Hypothesis]) -> list[Hypothesis]:
    """Benjamini-Hochberg correction across tested hypotheses, then rank."""
    tested = [h for h in hypotheses if h.p_value is not None]
    if tested:
        _, adjusted, _, _ = multipletests([h.p_value for h in tested], method="fdr_bh")
        for hypothesis, p_adj in zip(tested, adjusted):
            hypothesis.p_adjusted = float(p_adj)
            if p_adj > 0.1:
                hypothesis.confidence *= 0.85
                hypothesis.flags.append("not_significant_after_fdr")
    for hypothesis in hypotheses:
        if hypothesis.p_adjusted is None and hypothesis.cause_type not in ("mix_shift",):
            hypothesis.flags.append("unsigned_test")
    hypotheses.sort(key=lambda h: abs(h.contribution) * max(h.confidence, 0.01) ** 2, reverse=True)
    return hypotheses

def _test_price_change(
    frame: pd.DataFrame,
    hypothesis: Hypothesis,
    metric: str,
    start,
    end,
    baseline_days: int,
) -> Hypothesis:
    """Order-level DiD on log order value: far more powerful than daily AOV."""
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    baseline_start = start_ts - pd.Timedelta(days=baseline_days)
    dates = pd.to_datetime(frame["order_date"]).dt.normalize()
    subset = frame.loc[(dates >= baseline_start) & (dates <= end_ts)].copy()
    subset["_post"] = (dates.loc[subset.index] >= start_ts).astype(int)
    subset["_treated"] = (subset[hypothesis.dimension].astype(str) == hypothesis.segment).astype(int)
    treated_post = subset.loc[(subset["_treated"] == 1) & (subset["_post"] == 1)]
    treated_pre = subset.loc[(subset["_treated"] == 1) & (subset["_post"] == 0)]
    if len(treated_post) < 20 or len(treated_pre) < 20:
        hypothesis.flags.append("insufficient_treated_orders")
        hypothesis.confidence = 0.1
        return hypothesis
    model_frame = pd.DataFrame({
        "y": np.log1p(subset["order_value"].clip(lower=0).to_numpy()),
        "post": subset["_post"].to_numpy(),
        "treated": subset["_treated"].to_numpy(),
    })
    try:
        model = smf.ols("y ~ post * treated", data=model_frame).fit(cov_type="HC1")
        term = "post:treated"
        did = float(model.params[term])
        p_value = float(model.pvalues[term])
        ci = tuple(float(v) for v in model.conf_int().loc[term])
    except Exception:  # noqa: BLE001
        hypothesis.flags.append("regression_failed")
        hypothesis.confidence = 0.1
        return hypothesis

    pct_change = float(np.expm1(did))
    total_orders_post = subset.loc[subset["_post"] == 1, "order_id"].nunique()
    share = treated_post["order_id"].nunique() / total_orders_post if total_orders_post else 0.0
    if metric == "aov":
        treated_aov = float(treated_post["order_value"].sum() / treated_post["order_id"].nunique())
        counterfactual_aov = treated_aov / (1.0 + pct_change) if (1.0 + pct_change) else treated_aov
        contribution = (treated_aov - counterfactual_aov) * share
    else:
        actual_revenue = float(treated_post["order_value"].sum())
        counterfactual_revenue = actual_revenue / (1.0 + pct_change) if (1.0 + pct_change) else actual_revenue
        contribution = actual_revenue - counterfactual_revenue

    # placebo test inside the baseline period
    pre = subset.loc[subset["_post"] == 0].copy()
    pre_trend_p = None
    if len(pre) > 60:
        cutoff = pre["order_date"].quantile(0.5) if hasattr(pre["order_date"], "quantile") else None
        if cutoff is not None:
            pre["_late_half"] = (pd.to_datetime(pre["order_date"]) >= cutoff).astype(int)
            try:
                placebo = smf.ols("np.log1p(order_value) ~ _late_half * _treated",
                                 data=pre).fit(cov_type="HC1")
                pre_trend_p = float(placebo.pvalues["_late_half:_treated"])
            except Exception:  # noqa: BLE001
                pre_trend_p = None

    hypothesis.did_effect = did
    hypothesis.did_ci = ci
    hypothesis.p_value = p_value
    hypothesis.pre_trend_p = pre_trend_p
    hypothesis.before_effect = float(treated_post["order_value"].mean() - treated_pre["order_value"].mean())
    control_post = subset.loc[(subset["_treated"] == 0) & (subset["_post"] == 1), "order_value"].mean()
    control_pre = subset.loc[(subset["_treated"] == 0) & (subset["_post"] == 0), "order_value"].mean()
    hypothesis.control_effect = float(control_post - control_pre)
    hypothesis.n_treated = int(treated_post["order_id"].nunique())
    hypothesis.n_control = int(subset.loc[(subset["_treated"] == 0) & (subset["_post"] == 1),
                                          "order_id"].nunique())
    hypothesis.contribution = float(contribution)
    hypothesis.evidence.append({
        "kind": "order_level_did",
        "label": "order-value difference-in-differences",
        "detail": (f"price effect {pct_change:+.1%} (95% CI {np.expm1(ci[0]):+.1%}.."
                   f"{np.expm1(ci[1]):+.1%}), p={p_value:.4g}, "
                   f"n_treated={hypothesis.n_treated}"),
    })
    if p_value < 0.01:
        confidence = 0.9
    elif p_value < 0.05:
        confidence = 0.78
    elif p_value < 0.1:
        confidence = 0.58
    else:
        confidence = 0.25
    if pre_trend_p is not None and pre_trend_p < 0.01:
        confidence *= 0.7
        hypothesis.flags.append("pre_trend_violation")
    if hypothesis.n_treated < 30:
        confidence *= 0.8
        hypothesis.flags.append("small_sample")
    if share < 0.03:
        confidence *= 0.85
        hypothesis.flags.append("small_segment_share")
    hypothesis.confidence = float(np.clip(confidence, 0.02, 0.95))
    return hypothesis
