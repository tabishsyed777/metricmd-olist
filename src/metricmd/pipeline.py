"""Per-incident investigation orchestration and artifact persistence."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .agents.graph import run_investigation
from .config import INVESTIGATIONS_DIR, Settings
from .injector import Incident, daily_metric, inject


@dataclass
class InvestigationArtifact:
    incident_id: str
    metric: str
    explanation: dict
    truth: dict
    incident: dict
    rows: int
    elapsed_ms: float
    window: dict
    metric_series: list[dict]
    context_events: list[dict]

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def investigate_incident(
    base: pd.DataFrame,
    incident: Incident,
    context: pd.DataFrame,
    settings: Settings | None = None,
) -> InvestigationArtifact:
    settings = settings or Settings()
    started = time.perf_counter()
    injected = inject(base, incident, measure=False)
    explanation = run_investigation(
        injected.frame,
        incident.target_metric,
        incident.start,
        incident.end,
        context=context,
        incident_id=incident.id,
        settings=settings,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    truth = {
        "type": incident.type,
        "expected_verdict": incident.expected_verdict,
        "primary": incident.primary.to_dict(),
        "causes": [c.to_dict() for c in incident.causes],
        "true_effects": incident.true_effects,
    }
    return InvestigationArtifact(
        incident_id=incident.id,
        metric=incident.target_metric,
        explanation=explanation.model_dump(mode="json"),
        truth=truth,
        incident=incident.to_dict(),
        rows=len(injected.frame),
        elapsed_ms=round(elapsed_ms, 2),
        window={"start": str(incident.start), "end": str(incident.end)},
        metric_series=daily_metric(
            injected.frame, incident.target_metric,
            pd.Timestamp(incident.start) - pd.Timedelta(days=28),
            pd.Timestamp(incident.end) + pd.Timedelta(days=14),
        ),
        context_events=_overlapping_events(context, incident.start, incident.end),
    )


def investigate_clean_window(
    base: pd.DataFrame,
    metric: str,
    start,
    end,
    context: pd.DataFrame,
    window_id: str,
    settings: Settings | None = None,
) -> InvestigationArtifact:
    settings = settings or Settings()
    started = time.perf_counter()
    explanation = run_investigation(
        base,
        metric,
        start,
        end,
        context=context,
        incident_id=window_id,
        settings=settings,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    truth = {"type": "clean_window", "expected_verdict": "no_anomaly", "primary": None, "causes": []}
    return InvestigationArtifact(
        incident_id=window_id,
        metric=metric,
        explanation=explanation.model_dump(mode="json"),
        truth=truth,
        incident={"id": window_id, "type": "clean_window", "target_metric": metric},
        rows=len(base),
        elapsed_ms=round(elapsed_ms, 2),
        window={"start": str(start), "end": str(end)},
        metric_series=daily_metric(
            base, metric, pd.Timestamp(start) - pd.Timedelta(days=28),
            pd.Timestamp(end) + pd.Timedelta(days=14),
        ),
        context_events=_overlapping_events(context, start, end),
    )


def save_artifact(artifact: InvestigationArtifact, directory: Path = INVESTIGATIONS_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{artifact.incident_id}.json"
    path.write_text(json.dumps(artifact.to_dict(), indent=2, default=str))
    return path


def load_artifact(incident_id: str, directory: Path = INVESTIGATIONS_DIR) -> dict:
    return json.loads((directory / f"{incident_id}.json").read_text())


def _overlapping_events(context: pd.DataFrame, start, end) -> list[dict]:
    if context is None or context.empty:
        return []
    dates = pd.to_datetime(context["date"])
    ends = pd.to_datetime(context["end_date"])
    mask = (dates <= pd.Timestamp(end) + pd.Timedelta(days=7)) & (
        ends >= pd.Timestamp(start) - pd.Timedelta(days=7))
    return context.loc[mask].to_dict(orient="records")
