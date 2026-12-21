"""LangGraph investigation agents.

The graph is intentionally deterministic (no LLM dependency): each node is an
"agent" with a narrow job and a typed state contract.

    anomaly_detector -> triage_agent -> decomposer
                     -> hypothesis_agent -> causal_sanity_checker -> explainer

The hypothesis agent can be swapped for an LLM-backed proposer without touching
the rest of the graph: proposal and testing are separate nodes.
"""

from __future__ import annotations

import time
from dataclasses import asdict
from typing import Any, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph

from ..anomaly import Anomaly, scan_metric
from ..config import Settings
from ..decomposition import DecompositionResult, decompose
from ..dq import DQTriage, triage
from ..explainer import (
    Explanation,
    build_data_issue_explanation,
    build_no_anomaly_explanation,
    build_real_change_explanation,
)
from ..hypotheses import Hypothesis, adjust_and_rank, propose, test_hypothesis
from ..metric_layer import MetricLayer, open_memory_db
from ..sanity import check as sanity_check


class InvestigationState(TypedDict, total=False):
    incident_id: str
    metric: str
    focus_start: str
    focus_end: str
    frame: Any
    context: Any
    settings: dict
    ml: Any
    con: Any
    anomaly: Anomaly
    anomaly_window: tuple[str, str]
    dq: DQTriage
    decomposition: DecompositionResult
    hypotheses: list[Hypothesis]
    explanation: Explanation
    timings_ms: dict


DIMENSIONS = ("state", "category", "payment_type")


def _timed(timings: dict, name: str, started: float) -> dict:
    updated = dict(timings)
    updated[name] = round((time.perf_counter() - started) * 1000.0, 2)
    return updated


# --------------------------------------------------------------------------- #
# nodes
# --------------------------------------------------------------------------- #
def anomaly_detector(state: InvestigationState) -> dict:
    started = time.perf_counter()
    settings = Settings(**(state.get("settings") or {}))
    ml: MetricLayer = state["ml"]
    # the alert metric plus its main driver: revenue alerts are localised much
    # better through order volume than through noisy daily revenue
    driver_metrics = [state["metric"]]
    if state["metric"] == "revenue" or state["metric"] == "aov":
        driver_metrics.append("orders")
    anomalies = []
    for metric_name in driver_metrics:
        anomalies.extend(scan_metric(
            ml,
            metric_name,
            state["focus_start"],
            state["focus_end"],
            dimensions=DIMENSIONS,
            threshold=settings.anomaly_threshold / max(settings.sensitivity, 0.1),
            min_days=settings.min_anomaly_days,
            min_volume=settings.min_segment_volume,
        ))
    deduped: dict[tuple, Any] = {}
    for anomaly in anomalies:
        key = (anomaly.dimension, anomaly.segment)
        if key not in deduped or anomaly.score > deduped[key].score:
            deduped[key] = anomaly
    anomalies = sorted(deduped.values(), key=lambda a: a.score, reverse=True)
    timings = _timed(state.get("timings_ms", {}), "anomaly_detection", started)
    best = anomalies[0] if anomalies else None
    # The alert gives the investigation window; the anomaly localises the
    # segment but its flag-day span is a poor estimation window on its own.
    update: dict = {
        "anomaly_window": (str(pd.Timestamp(state["focus_start"]).date()),
                           str(pd.Timestamp(state["focus_end"]).date())),
        "timings_ms": timings,
    }
    if best is not None:
        update["anomaly"] = best
    return update


def triage_agent(state: InvestigationState) -> dict:
    started = time.perf_counter()
    settings = Settings(**(state.get("settings") or {}))
    start, end = state["anomaly_window"]
    result = triage(state["frame"], start, end, baseline_days=settings.baseline_days)
    timings = _timed(state.get("timings_ms", {}), "data_quality_triage", started)
    update: dict = {"dq": result, "timings_ms": timings}
    if result.verdict == "data_issue":
        ml: MetricLayer = state["ml"]
        actual = ml.total(state["metric"], start, end)
        baseline = ml.total(
            state["metric"],
            pd.Timestamp(start) - pd.Timedelta(days=settings.baseline_days),
            pd.Timestamp(start) - pd.Timedelta(days=1),
        )
        definition = ml.get(state["metric"])
        if not definition.is_ratio and pd.notna(baseline):
            baseline = baseline / settings.baseline_days * ((pd.Timestamp(end) - pd.Timestamp(start)).days + 1)
        delta = float(actual - baseline) if pd.notna(actual) and pd.notna(baseline) else 0.0
        pct = float(delta / baseline) if baseline else 0.0
        update["explanation"] = build_data_issue_explanation(
            state["incident_id"], state["metric"], state.get("anomaly"), result,
            delta, pct, timings,
        )
    elif state.get("anomaly") is None:
        update["explanation"] = build_no_anomaly_explanation(
            state["incident_id"], state["metric"], timings
        )
    return update


def decomposer(state: InvestigationState) -> dict:
    started = time.perf_counter()
    settings = Settings(**(state.get("settings") or {}))
    start, end = state["anomaly_window"]
    if state["metric"] == "aov":
        dimensions = ("category",)
    elif state["metric"] == "late_delivery_rate":
        dimensions = ("state",)
    else:
        dimensions = DIMENSIONS
    result = decompose(state["frame"], state["metric"], start, end,
                       dimensions=dimensions, baseline_days=settings.baseline_days)
    timings = _timed(state.get("timings_ms", {}), "decomposition", started)
    return {"decomposition": result, "timings_ms": timings}


def hypothesis_agent(state: InvestigationState) -> dict:
    started = time.perf_counter()
    start, end = state["anomaly_window"]
    hypotheses = propose(
        state["metric"], state["decomposition"],
        state.get("context", pd.DataFrame()), start, end,
        anomaly=state.get("anomaly"),
    )
    timings = _timed(state.get("timings_ms", {}), "hypothesis_proposal", started)
    return {"hypotheses": hypotheses, "timings_ms": timings}


def test_hypotheses(state: InvestigationState) -> dict:
    started = time.perf_counter()
    settings = Settings(**(state.get("settings") or {}))
    start, end = state["anomaly_window"]
    tested = [
        test_hypothesis(state["frame"], hypothesis, state["metric"], start, end,
                        baseline_days=settings.baseline_days,
                        decomposition=state["decomposition"])
        for hypothesis in state.get("hypotheses", [])
    ]
    tested = adjust_and_rank(tested)
    timings = _timed(state.get("timings_ms", {}), "hypothesis_tests", started)
    return {"hypotheses": tested, "timings_ms": timings}


def causal_sanity_checker(state: InvestigationState) -> dict:
    started = time.perf_counter()
    checked = sanity_check(state.get("hypotheses", []), state["dq"],
                           state.get("decomposition"), state["metric"])
    timings = _timed(state.get("timings_ms", {}), "causal_sanity", started)
    return {"hypotheses": checked, "timings_ms": timings}


def explainer(state: InvestigationState) -> dict:
    started = time.perf_counter()
    timings = _timed(state.get("timings_ms", {}), "explainer", started)
    explanation = build_real_change_explanation(
        state["incident_id"], state["metric"], state["anomaly"], state["dq"],
        state["decomposition"], state.get("hypotheses", []), timings,
    )
    return {"explanation": explanation, "timings_ms": timings}


# --------------------------------------------------------------------------- #
# graph
# --------------------------------------------------------------------------- #
def _after_detection(state: InvestigationState) -> str:
    return "stop" if state.get("explanation") else "continue"


def _after_triage(state: InvestigationState) -> str:
    return "stop" if state.get("explanation") else "continue"


def build_graph():
    graph = StateGraph(InvestigationState)
    graph.add_node("anomaly_detector", anomaly_detector)
    graph.add_node("triage_agent", triage_agent)
    graph.add_node("decomposer", decomposer)
    graph.add_node("hypothesis_agent", hypothesis_agent)
    graph.add_node("test_hypotheses", test_hypotheses)
    graph.add_node("causal_sanity_checker", causal_sanity_checker)
    graph.add_node("explainer", explainer)

    graph.add_edge(START, "anomaly_detector")
    graph.add_edge("anomaly_detector", "triage_agent")
    graph.add_conditional_edges("triage_agent", _after_triage,
                               {"continue": "decomposer", "stop": END})
    graph.add_edge("decomposer", "hypothesis_agent")
    graph.add_edge("hypothesis_agent", "test_hypotheses")
    graph.add_edge("test_hypotheses", "causal_sanity_checker")
    graph.add_edge("causal_sanity_checker", "explainer")
    graph.add_edge("explainer", END)
    return graph.compile()


_GRAPH = None


def run_investigation(
    frame: pd.DataFrame,
    metric: str,
    focus_start,
    focus_end,
    context: pd.DataFrame | None = None,
    incident_id: str = "AD-HOC",
    settings: Settings | None = None,
) -> Explanation:
    """Run the full agent graph against a fact frame and return the explanation."""
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build_graph()
    con = open_memory_db(frame)
    try:
        ml = MetricLayer(con)
        initial: InvestigationState = {
            "incident_id": incident_id,
            "metric": metric,
            "focus_start": str(focus_start),
            "focus_end": str(focus_end),
            "frame": frame,
            "context": context if context is not None else pd.DataFrame(),
            "settings": asdict(settings or Settings()),
            "ml": ml,
            "con": con,
            "timings_ms": {},
        }
        final = _GRAPH.invoke(initial, config={"recursion_limit": 50})
        return final["explanation"]
    finally:
        con.close()
