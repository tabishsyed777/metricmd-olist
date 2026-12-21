"""Assemble the dashboard payload from investigation artifacts."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import duckdb
import pandas as pd

from .anomaly import kpi_markers
from .config import BASE_DUCKDB, DASHBOARD_JSON, INVESTIGATIONS_DIR, SCORECARD_JSON, Settings
from .incidents import load_context, load_incidents
from .metric_layer import MetricLayer
from .olist import load_base
from .pipeline import investigate_incident, save_artifact

KPI_METRICS = ["revenue", "orders", "aov", "late_delivery_rate"]


def _kpi(ml: MetricLayer, metric: str, end: pd.Timestamp) -> dict:
    definition = ml.get(metric)
    frame = ml.daily(metric, end - pd.Timedelta(days=180), end)
    recent = frame.loc[frame["date"] > end - pd.Timedelta(days=28)]
    previous = frame.loc[(frame["date"] <= end - pd.Timedelta(days=28))
                         & (frame["date"] > end - pd.Timedelta(days=56))]
    if definition.is_ratio:
        value = recent["numerator"].sum() / max(recent["denominator"].sum(), 1e-9)
        prior = previous["numerator"].sum() / max(previous["denominator"].sum(), 1e-9)
    else:
        value = float(recent["numerator"].sum())
        prior = float(previous["numerator"].sum())
    delta_pct = (value - prior) / prior if prior else 0.0
    markers = kpi_markers(ml, metric)
    cutoff = (end - pd.Timedelta(days=120)).date()
    markers = [m for m in markers if pd.Timestamp(m["start"]).date() >= cutoff]
    series = [
        {"date": row.date.date().isoformat(), "value": None if pd.isna(row.value) else float(row.value)}
        for row in frame.loc[frame["date"] > end - pd.Timedelta(days=120)].itertuples()
    ]
    return {
        "metric": metric,
        "label": definition.label,
        "unit": definition.unit,
        "kind": definition.kind,
        "value": float(value),
        "delta_pct": float(delta_pct),
        "direction": definition.direction,
        "series": series,
        "markers": markers,
    }


def build_dashboard(run_missing: bool = True, settings: Settings | None = None) -> dict:
    settings = settings or Settings()
    base = load_base()
    incidents = load_incidents()
    context = load_context()
    con = duckdb.connect(str(BASE_DUCKDB), read_only=True)
    try:
        ml = MetricLayer(con)
        end = pd.Timestamp(base["order_date"].max())
        kpis = [_kpi(ml, metric, end) for metric in KPI_METRICS]
    finally:
        con.close()

    rows = []
    for incident in incidents:
        path = INVESTIGATIONS_DIR / f"{incident.id}.json"
        if not path.exists() and run_missing:
            artifact = investigate_incident(base, incident, context, settings)
            save_artifact(artifact)
        if not path.exists():
            continue
        artifact = json.loads(path.read_text())
        explanation = artifact["explanation"]
        causes = explanation.get("causes") or []
        top = causes[0] if causes else {}
        rows.append({
            "id": incident.id,
            "type": incident.type,
            "metric": incident.target_metric,
            "start": str(incident.start),
            "end": str(incident.end),
            "verdict": explanation.get("verdict"),
            "verdict_confidence": explanation.get("verdict_confidence"),
            "top_cause": {
                "cause_type": top.get("cause_type"),
                "dimension": top.get("dimension"),
                "segment": top.get("segment"),
                "from_segment": top.get("from_segment"),
                "to_segment": top.get("to_segment"),
                "contribution": top.get("estimated_contribution"),
                "confidence": top.get("confidence"),
            } if top else None,
            "truth": {
                "cause_type": artifact["truth"]["primary"].get("cause_type"),
                "dimension": artifact["truth"]["primary"].get("dimension"),
                "segment": artifact["truth"]["primary"].get("segment"),
            },
            "elapsed_ms": artifact.get("elapsed_ms"),
            "total_delta_pct": explanation.get("total_delta_pct"),
        })

    scorecard = json.loads(SCORECARD_JSON.read_text()) if SCORECARD_JSON.exists() else None
    context_counts = (
        context.groupby("type").size().sort_values(ascending=False).to_dict()
        if context is not None and not context.empty else {}
    )
    dashboard = {
        "generated_at": datetime.now(UTC).isoformat(),
        "kpis": kpis,
        "investigations": rows,
        "scorecard": scorecard,
        "context": {
            "events": len(context) if context is not None else 0,
            "by_type": {str(k): int(v) for k, v in context_counts.items()},
        },
        "meta": {
            "base_rows": len(base),
            "start": str(base["order_date"].min()),
            "end": str(base["order_date"].max()),
            "incidents": len(incidents),
        },
    }
    DASHBOARD_JSON.write_text(json.dumps(dashboard, indent=2, default=str))
    return dashboard
