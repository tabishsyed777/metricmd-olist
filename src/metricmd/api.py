"""Starlette API and static frontend server."""

from __future__ import annotations

import json
from pathlib import Path

from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from .adapter import run_task
from .config import (
    DASHBOARD_JSON,
    INCIDENTS_JSON,
    INVESTIGATIONS_DIR,
    METRICS_DIR,
    SCORECARD_JSON,
    WEB_DIR,
    Settings,
)
from .dashboard import build_dashboard
from .incidents import generate_one, load_context
from .metric_layer import load_metrics
from .olist import load_base
from .pipeline import investigate_incident, save_artifact


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _missing(name: str) -> JSONResponse:
    return JSONResponse(
        {"error": f"{name} not built yet", "hint": "run `make eval` and `make dashboard`"},
        status_code=404,
    )


async def health(request) -> JSONResponse:
    return JSONResponse({
        "status": "ok",
        "dashboard": DASHBOARD_JSON.exists(),
        "scorecard": SCORECARD_JSON.exists(),
        "investigations": len(list(INVESTIGATIONS_DIR.glob("*.json"))) if INVESTIGATIONS_DIR.exists() else 0,
    })


async def overview(request) -> JSONResponse:
    payload = _read_json(DASHBOARD_JSON)
    if payload is None:
        return _missing("dashboard")
    return JSONResponse(payload)


async def investigations(request) -> JSONResponse:
    payload = _read_json(DASHBOARD_JSON)
    if payload is None:
        return _missing("dashboard")
    return JSONResponse({"investigations": payload.get("investigations", [])})


async def investigation_detail(request) -> JSONResponse:
    incident_id = request.path_params["incident_id"]
    path = INVESTIGATIONS_DIR / f"{incident_id}.json"
    payload = _read_json(path)
    if payload is None:
        return JSONResponse({"error": f"unknown investigation {incident_id}"}, status_code=404)
    return JSONResponse(payload)


async def scorecard(request) -> JSONResponse:
    payload = _read_json(SCORECARD_JSON)
    if payload is None:
        return _missing("scorecard")
    return JSONResponse(payload)


async def metrics(request) -> JSONResponse:
    definitions = load_metrics(METRICS_DIR)
    return JSONResponse([
        {
            "name": d.name,
            "label": d.label,
            "description": d.description,
            "kind": d.kind,
            "unit": d.unit,
            "dimensions": list(d.allowed_dimensions),
            "hierarchies": d.hierarchies,
        }
        for d in definitions.values()
    ])


async def context_events(request) -> JSONResponse:
    try:
        frame = load_context()
    except Exception:  # noqa: BLE001
        return _missing("context store")
    return JSONResponse({"events": frame.to_dict(orient="records")})


async def incidents_raw(request) -> JSONResponse:
    payload = _read_json(INCIDENTS_JSON)
    if payload is None:
        return _missing("incidents")
    return JSONResponse(payload)


async def inject(request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:  # noqa: BLE001
        body = {}
    base = load_base()
    context = load_context()
    incident = generate_one(base, body.get("type"), body.get("seed"))
    artifact = investigate_incident(base, incident, context, Settings())
    save_artifact(artifact)
    build_dashboard(run_missing=False)
    return JSONResponse(artifact.to_dict())


async def explain_task(request) -> JSONResponse:
    body = await request.json()
    result = run_task("explain this metric movement", body)
    return JSONResponse(result.model_dump(mode="json"))


async def not_found(request, exc) -> Response:
    return JSONResponse({"error": "not found"}, status_code=404)


routes = [
    Route("/api/health", health),
    Route("/api/overview", overview),
    Route("/api/investigations", investigations),
    Route("/api/investigations/{incident_id}", investigation_detail),
    Route("/api/scorecard", scorecard),
    Route("/api/metrics", metrics),
    Route("/api/context", context_events),
    Route("/api/incidents", incidents_raw),
    Route("/api/inject", inject, methods=["POST"]),
    Route("/api/tasks/explain", explain_task, methods=["POST"]),
]

if WEB_DIR.exists():
    routes.append(Mount("/", app=StaticFiles(directory=str(WEB_DIR), html=True), name="web"))

app = Starlette(routes=routes, exception_handlers={404: not_found})
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
