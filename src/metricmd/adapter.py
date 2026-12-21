"""Task adapter registry.

A task type is a typed contract between an inbound payload and the
investigation machinery.  The canonical task is
``"explain this metric movement"``: input is an incident (or an ad-hoc metric
window), output is the ranked-cause explanation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field

from .agents.graph import run_investigation
from .config import Settings
from .explainer import Explanation
from .incidents import load_context, load_incidents
from .olist import load_base
from .pipeline import investigate_incident

MetricName = Literal["revenue", "orders", "aov", "late_delivery_rate"]


class ExplainMetricMovementInput(BaseModel):
    incident_id: str | None = Field(default=None, description="Benchmark incident id, e.g. INC-0001")
    metric: MetricName | None = None
    start: date | None = None
    end: date | None = None
    dimensions: list[str] | None = None


class ExplainMetricMovementOutput(BaseModel):
    task: str
    incident_id: str
    explanation: Explanation
    elapsed_ms: float


@dataclass(frozen=True)
class TaskSpec:
    name: str
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    handler: Callable[[BaseModel], BaseModel]


TASKS: dict[str, TaskSpec] = {}


def register_task(name: str, input_model: type[BaseModel], output_model: type[BaseModel]):
    def decorator(handler: Callable[[BaseModel], BaseModel]):
        TASKS[name] = TaskSpec(name, input_model, output_model, handler)
        return handler
    return decorator


@register_task("explain this metric movement", ExplainMetricMovementInput, ExplainMetricMovementOutput)
def explain_metric_movement(payload: ExplainMetricMovementInput) -> ExplainMetricMovementOutput:
    import time

    started = time.perf_counter()
    settings = Settings()
    context = load_context()
    if payload.incident_id:
        incidents = {incident.id: incident for incident in load_incidents()}
        if payload.incident_id not in incidents:
            raise KeyError(f"unknown incident {payload.incident_id!r}")
        incident = incidents[payload.incident_id]
        artifact = investigate_incident(load_base(), incident, context, settings)
        explanation = Explanation.model_validate(artifact.explanation)
        incident_id = incident.id
    else:
        if not (payload.metric and payload.start and payload.end):
            raise ValueError("provide incident_id or metric+start+end")
        explanation = run_investigation(
            load_base(), payload.metric, payload.start, payload.end,
            context=context, incident_id="AD-HOC", settings=settings,
        )
        incident_id = "AD-HOC"
    elapsed = (time.perf_counter() - started) * 1000.0
    return ExplainMetricMovementOutput(
        task="explain this metric movement",
        incident_id=incident_id,
        explanation=explanation,
        elapsed_ms=round(elapsed, 2),
    )


def list_tasks() -> list[dict]:
    return [
        {
            "name": spec.name,
            "input": spec.input_model.model_json_schema(),
            "output": spec.output_model.__name__,
        }
        for spec in TASKS.values()
    ]


def run_task(name: str, payload: dict[str, Any]) -> BaseModel:
    if name not in TASKS:
        raise KeyError(f"unknown task type {name!r}; have {sorted(TASKS)}")
    spec = TASKS[name]
    return spec.handler(spec.input_model.model_validate(payload))
