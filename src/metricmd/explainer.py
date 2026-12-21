"""Explainer output models and assembly.

The explainer turns tested hypotheses into a ranked, typed list of causes with
estimated contributions, confidence and evidence links.  The output is a
Pydantic model so it can be consumed by the API, the frontend and the task
adapter without a second schema.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .anomaly import Anomaly
from .decomposition import DecompositionResult
from .dq import DQTriage
from .hypotheses import Hypothesis


class Evidence(BaseModel):
    kind: str
    label: str
    detail: str | None = None
    href: str | None = None


class RankedCause(BaseModel):
    rank: int
    cause_type: str
    family: str
    dimension: str
    segment: str
    from_segment: str | None = None
    to_segment: str | None = None
    estimated_contribution: float
    contribution_pct: float
    confidence: float = Field(ge=0.0, le=1.0)
    p_value: float | None = None
    p_adjusted: float | None = None
    flags: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)


class Explanation(BaseModel):
    incident_id: str
    metric: str
    verdict: Literal["data_issue", "real_change", "uncertain", "no_anomaly"]
    verdict_confidence: float
    summary: str
    total_delta: float
    total_delta_pct: float
    mode: str
    causes: list[RankedCause] = Field(default_factory=list)
    anomaly: dict | None = None
    decomposition: dict | None = None
    dq: dict | None = None
    hypotheses: list[dict] = Field(default_factory=list)
    timings_ms: dict = Field(default_factory=dict)


def _pct(contribution: float, total: float) -> float:
    if abs(total) < 1e-12:
        return 0.0
    return float(contribution / total * 100.0)


def _cause_from_hypothesis(
    rank: int,
    hypothesis: Hypothesis,
    incident_id: str,
    metric: str,
    total_delta: float,
) -> RankedCause:
    evidence = [Evidence(kind="metric", label=f"KPI series · {metric}",
                         href=f"metricmd://{incident_id}/metric/{metric}")]
    for item in hypothesis.evidence:
        evidence.append(Evidence(kind=item.get("kind", "test"), label=item.get("label", "evidence"),
                                 detail=item.get("detail")))
    if hypothesis.event_id:
        evidence.append(Evidence(kind="context", label=f"Context event {hypothesis.event_id}",
                                 detail=hypothesis.event_type,
                                 href=f"metricmd://{incident_id}/context/{hypothesis.event_id}"))
    evidence.append(Evidence(kind="query", label="Decomposition query",
                             href=f"metricmd://{incident_id}/decomposition"))
    return RankedCause(
        rank=rank,
        cause_type=hypothesis.cause_type,
        family=hypothesis.family,
        dimension=hypothesis.dimension,
        segment=hypothesis.segment,
        from_segment=hypothesis.from_segment,
        to_segment=hypothesis.to_segment,
        estimated_contribution=float(hypothesis.contribution),
        contribution_pct=_pct(hypothesis.contribution, total_delta),
        confidence=float(min(0.99, max(0.0, hypothesis.confidence))),
        p_value=hypothesis.p_value,
        p_adjusted=hypothesis.p_adjusted,
        flags=list(dict.fromkeys(hypothesis.flags)),
        evidence=evidence,
    )


def build_real_change_explanation(
    incident_id: str,
    metric: str,
    anomaly: Anomaly,
    dq: DQTriage,
    decomposition: DecompositionResult,
    hypotheses: list[Hypothesis],
    timings_ms: dict,
) -> Explanation:
    ranked = [
        _cause_from_hypothesis(i + 1, h, incident_id, metric, decomposition.total_delta)
        for i, h in enumerate(hypotheses[:5])
    ]
    verdict = "real_change"
    verdict_confidence = dq.confidence
    if ranked:
        lead = ranked[0]
        summary = (
            f"{metric} moved {decomposition.total_delta_pct:+.1%} versus baseline. "
            f"Leading cause: {lead.cause_type.replace('_', ' ')} in "
            f"{lead.dimension}={lead.segment} (confidence {lead.confidence:.0%})."
        )
        if lead.confidence < 0.6:
            verdict = "uncertain"
            verdict_confidence = float(lead.confidence)
            summary = (f"{metric} moved {decomposition.total_delta_pct:+.1%}, but no cause "
                       f"cleared the confidence bar (best: {lead.cause_type} in "
                       f"{lead.segment}, {lead.confidence:.0%}).")
    else:
        verdict = "uncertain"
        verdict_confidence = 0.3
        summary = f"{metric} moved {decomposition.total_delta_pct:+.1%}; no cause survived testing."
    return Explanation(
        incident_id=incident_id,
        metric=metric,
        verdict=verdict,
        verdict_confidence=verdict_confidence,
        summary=summary,
        total_delta=float(decomposition.total_delta),
        total_delta_pct=float(decomposition.total_delta_pct),
        mode="real_change",
        causes=ranked,
        anomaly=anomaly.to_dict(),
        decomposition=decomposition.to_dict(),
        dq=dq.to_dict(),
        hypotheses=[h.to_dict() for h in hypotheses],
        timings_ms=timings_ms,
    )


def build_data_issue_explanation(
    incident_id: str,
    metric: str,
    anomaly: Anomaly | None,
    dq: DQTriage,
    total_delta: float,
    total_delta_pct: float,
    timings_ms: dict,
) -> Explanation:
    missing = []
    for dimension, values in dq.missing_dimensions.items():
        missing.extend(f"{dimension}={value}" for value in values)
    segment = missing[0] if missing else "global"
    dimension = segment.split("=")[0] if "=" in segment else "global"
    value = segment.split("=", 1)[1] if "=" in segment else "all"
    cause = RankedCause(
        rank=1,
        cause_type="tracking_outage",
        family="data",
        dimension=dimension,
        segment=value,
        estimated_contribution=float(total_delta),
        contribution_pct=_pct(total_delta, total_delta),
        confidence=float(dq.confidence),
        flags=["data_quality", "not_a_business_cause"],
        evidence=[
            Evidence(kind="dq", label="Data-quality checks", detail=dq.summary,
                     href=f"metricmd://{incident_id}/data-quality"),
            Evidence(kind="metric", label=f"KPI series · {metric}",
                     href=f"metricmd://{incident_id}/metric/{metric}"),
        ],
    )
    return Explanation(
        incident_id=incident_id,
        metric=metric,
        verdict="data_issue",
        verdict_confidence=dq.confidence,
        summary="The movement is a data problem, not a demand change. " + dq.summary,
        total_delta=float(total_delta),
        total_delta_pct=float(total_delta_pct),
        mode="data_issue",
        causes=[cause],
        anomaly=anomaly.to_dict() if anomaly else None,
        dq=dq.to_dict(),
        timings_ms=timings_ms,
    )


def build_no_anomaly_explanation(
    incident_id: str,
    metric: str,
    timings_ms: dict,
) -> Explanation:
    return Explanation(
        incident_id=incident_id,
        metric=metric,
        verdict="no_anomaly",
        verdict_confidence=0.8,
        summary=f"No significant anomaly detected for {metric} in this window.",
        total_delta=0.0,
        total_delta_pct=0.0,
        mode="no_anomaly",
        causes=[],
        timings_ms=timings_ms,
    )
