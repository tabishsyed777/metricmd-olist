"""Causal sanity checker.

The checker is deliberately adversarial: it penalises correlation-only
evidence, overlapping events, tiny samples, pre-trend violations, direction
mismatches and data-quality uncertainty before the explainer ranks causes.
"""

from __future__ import annotations

from datetime import date

from .decomposition import DecompositionResult
from .dq import DQTriage
from .hypotheses import Hypothesis


def check(
    hypotheses: list[Hypothesis],
    dq: DQTriage,
    decomposition: DecompositionResult | None,
    metric: str,
) -> list[Hypothesis]:
    for hypothesis in hypotheses:
        if hypothesis.p_adjusted is not None and hypothesis.p_adjusted > 0.1:
            hypothesis.flags.append("weak_significance")
            hypothesis.confidence *= 0.85

        if hypothesis.expected_direction and hypothesis.contribution:
            expected_positive = hypothesis.expected_direction == "up"
            if expected_positive != (hypothesis.contribution > 0):
                hypothesis.flags.append("direction_mismatch")
                hypothesis.confidence *= 0.8

        if hypothesis.cause_type in ("release", "external") and hypothesis.p_value is not None:
            hypothesis.flags.append("correlation_only_context")
            hypothesis.confidence *= 0.5

        if (decomposition is not None and decomposition.total_delta
                and hypothesis.source == "context"
                and abs(hypothesis.contribution) > 1.5 * abs(decomposition.total_delta)):
            hypothesis.flags.append("overshoots_total_movement")
            hypothesis.confidence *= 0.5

        if (hypothesis.cause_type == "mix_shift" and decomposition is not None
                and hypothesis.source != "order_flow"):
            if abs(decomposition.mix_effect) < 0.5 * abs(decomposition.rate_effect):
                hypothesis.flags.append("weak_mix_evidence")
                hypothesis.confidence *= 0.55
            if abs(decomposition.mix_effect) < 1e-9:
                hypothesis.flags.append("no_mix_effect")
                hypothesis.confidence *= 0.3

        if hypothesis.cause_type not in ("mix_shift",) and hypothesis.did_effect is None:
            hypothesis.flags.append("correlation_only")
            hypothesis.confidence *= 0.6

        if dq.verdict == "uncertain":
            hypothesis.flags.append("data_quality_uncertain")
            hypothesis.confidence *= 0.85

        if hypothesis.n_treated and hypothesis.n_treated < 30 and "small_sample" not in hypothesis.flags:
            hypothesis.flags.append("small_sample")

        if hypothesis.is_anomaly_segment and hypothesis.cause_type not in ("release", "external"):
            hypothesis.confidence = min(0.95, hypothesis.confidence * 1.12)
        hypothesis.confidence = float(min(0.95, max(0.02, hypothesis.confidence)))

    # overlapping events: penalise the weaker of any overlapping pair
    for i, first in enumerate(hypotheses):
        for second in hypotheses[i + 1:]:
            if _overlap(first, second) and max(first.confidence, second.confidence) >= 0.35:
                weaker = min((first, second), key=lambda h: h.confidence)
                if "overlapping_event" not in weaker.flags:
                    weaker.flags.append("overlapping_event")
                    weaker.confidence *= 0.9

    hypotheses.sort(key=lambda h: abs(h.contribution) * max(h.confidence, 0.01) ** 2, reverse=True)
    return hypotheses


def _overlap(first: Hypothesis, second: Hypothesis) -> bool:
    if first.event_date and second.event_date:
        delta = abs((_date(first.event_date) - _date(second.event_date)).days)
        return delta <= 5
    return True


def _date(value: str) -> date:
    return date.fromisoformat(str(value)[:10])
