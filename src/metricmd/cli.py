"""Command line entry point: ``python -m metricmd.cli <command>``."""

from __future__ import annotations

import argparse
import json
import sys

from .adapter import list_tasks, run_task
from .config import Settings
from .incidents import build_benchmark, load_context, load_incidents
from .olist import build_base, load_base
from .pipeline import investigate_incident


def _build_data(args) -> None:
    build_base(force=args.force)


def _build_incidents(args) -> None:
    build_benchmark(load_base(), force=args.force)


def _eval(args) -> None:
    from .evaluate import evaluate, format_scorecard

    settings = Settings(bootstrap_rounds=args.bootstrap)
    scorecard = evaluate(limit=args.limit, clean_windows=args.clean_windows,
                         settings=settings, save=True)
    print(format_scorecard(scorecard))


def _dashboard(args) -> None:
    from .dashboard import build_dashboard

    payload = build_dashboard(run_missing=not args.no_run_missing)
    print(f"dashboard: {len(payload['kpis'])} KPI tiles, "
          f"{len(payload['investigations'])} investigations -> {args.output or 'data/artifacts/dashboard.json'}")


def _investigate(args) -> None:
    base = load_base()
    context = load_context()
    if args.incident_id:
        incident = {i.id: i for i in load_incidents()}[args.incident_id]
    elif args.metric and args.start and args.end:
        from .agents.graph import run_investigation

        explanation = run_investigation(base, args.metric, args.start, args.end,
                                        context=context, incident_id="AD-HOC",
                                        settings=Settings())
        print(json.dumps(explanation.model_dump(mode="json"), indent=2))
        return
    else:
        raise SystemExit("provide --incident-id or --metric/--start/--end")
    artifact = investigate_incident(base, incident, context, Settings())
    print(json.dumps(artifact.to_dict(), indent=2))


def _serve(args) -> None:
    import uvicorn

    uvicorn.run("metricmd.api:app", host=args.host, port=args.port, reload=args.reload)


def _tasks(args) -> None:
    if args.name:
        payload = json.loads(args.payload) if args.payload else {}
        result = run_task(args.name, payload)
        print(result.model_dump_json(indent=2))
    else:
        print(json.dumps(list_tasks(), indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="metricmd", description="Autonomous KPI root-cause analysis")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build-data", help="build the Olist warehouse fact table")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=_build_data)

    p = sub.add_parser("build-incidents", help="generate the 60 injected incidents")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=_build_incidents)

    p = sub.add_parser("eval", help="run the benchmark")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--clean-windows", type=int, default=30)
    p.add_argument("--bootstrap", type=int, default=500)
    p.set_defaults(func=_eval)

    p = sub.add_parser("dashboard", help="build the dashboard JSON payload")
    p.add_argument("--no-run-missing", action="store_true")
    p.add_argument("--output", default=None)
    p.set_defaults(func=_dashboard)

    p = sub.add_parser("investigate", help="run one investigation")
    p.add_argument("--incident-id")
    p.add_argument("--metric")
    p.add_argument("--start")
    p.add_argument("--end")
    p.set_defaults(func=_investigate)

    p = sub.add_parser("serve", help="serve the API + frontend")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--reload", action="store_true")
    p.set_defaults(func=_serve)

    p = sub.add_parser("tasks", help="list or run registered task types")
    p.add_argument("--name")
    p.add_argument("--payload", default="{}")
    p.set_defaults(func=_tasks)

    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
