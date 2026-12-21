"""Benchmark: 60 injected incidents, 30 clean windows, bootstrap CIs.

Scores
* top-1 / top-3 cause accuracy versus the "largest contributing segment" baseline
* contribution error (MAE, as a percentage of the true effect)
* false-alarm rate on incident-free windows
* data-issue classification accuracy
* time to explanation
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable

import numpy as np
import pandas as pd

from .config import SCORECARD_JSON, Settings
from .decomposition import decompose
from .injector import Incident, inject
from .olist import load_base
from .pipeline import investigate_clean_window, investigate_incident, save_artifact


# --------------------------------------------------------------------------- #
# matching
# --------------------------------------------------------------------------- #
def _truth_cause(cause) -> dict:
    return {
        "family": cause.family,
        "cause_type": cause.cause_type,
        "dimension": cause.dimension,
        "segment": cause.segment,
        "from_segment": cause.from_segment,
        "to_segment": cause.to_segment,
    }


def _pair(cause: dict) -> set[str]:
    pair = {cause.get("from_segment"), cause.get("to_segment")} - {None, ""}
    if pair:
        return pair
    segment = str(cause.get("segment", ""))
    if "->" in segment:
        return set(segment.split("->"))
    return {segment} - {""}


def match_cause(truth: dict, prediction: dict) -> bool:
    """Mechanism-family + segment match (mix uses the unordered category pair)."""
    truth_family = truth.get("family")
    pred_family = prediction.get("family")
    if truth_family == "data":
        if pred_family != "data" and prediction.get("cause_type") != "tracking_outage":
            return False
        if truth.get("dimension") == "global" or truth.get("segment") in ("all", None):
            return True
        return (prediction.get("dimension") == truth.get("dimension")
                and prediction.get("segment") == truth.get("segment"))
    if truth_family != pred_family:
        return False
    if truth_family == "mix":
        truth_pair, pred_pair = _pair(truth), _pair(prediction)
        if truth_pair and pred_pair:
            return truth_pair == pred_pair
        return False
    return (prediction.get("dimension") == truth.get("dimension")
            and str(prediction.get("segment")) == str(truth.get("segment")))


def _baseline_cause(segment, metric: str, mix_dominant: bool) -> dict:
    if mix_dominant:
        family, cause_type = "mix", "mix_shift"
    elif metric in ("aov", "late_delivery_rate"):
        family, cause_type = "price", "price_change"
    else:
        family = "volume"
        cause_type = "promotion" if segment.contribution > 0 else "segment_drop"
    return {
        "family": family,
        "cause_type": cause_type,
        "dimension": segment.dimension,
        "segment": segment.segment,
        "from_segment": None,
        "to_segment": None,
        "contribution": float(segment.contribution),
    }


def baseline_predictions(frame: pd.DataFrame, incident: Incident,
                         settings: Settings) -> list[dict]:
    """The baseline: largest-contributing segment only (with a naive family)."""
    result = decompose(frame, incident.target_metric, incident.start, incident.end,
                       dimensions=("state", "category", "payment_type"),
                       baseline_days=settings.baseline_days)
    mix_dominant = (
        incident.target_metric in ("aov", "late_delivery_rate")
        and abs(result.mix_effect) > abs(result.rate_effect)
    )
    return [_baseline_cause(segment, incident.target_metric, mix_dominant)
            for segment in result.top_segments(3)]


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #
def bootstrap_ci(
    values: list[float],
    statistic: Callable[[np.ndarray], float] = np.mean,
    rounds: int = 500,
    seed: int = 42,
) -> dict:
    array = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if array.size == 0:
        return {"value": None, "ci_low": None, "ci_high": None, "n": 0}
    rng = np.random.default_rng(seed)
    samples = [statistic(rng.choice(array, size=array.size, replace=True)) for _ in range(rounds)]
    return {
        "value": float(statistic(array)),
        "ci_low": float(np.percentile(samples, 2.5)),
        "ci_high": float(np.percentile(samples, 97.5)),
        "n": int(array.size),
    }


def _paired_delta_ci(system: list[float], baseline: list[float], rounds: int = 500) -> dict:
    a, b = np.asarray(system, float), np.asarray(baseline, float)
    rng = np.random.default_rng(7)
    diffs = []
    for _ in range(rounds):
        idx = rng.integers(0, len(a), len(a))
        diffs.append(a[idx].mean() - b[idx].mean())
    return {"value": float(a.mean() - b.mean()),
            "ci_low": float(np.percentile(diffs, 2.5)),
            "ci_high": float(np.percentile(diffs, 97.5))}


def _clean_windows(base: pd.DataFrame, n: int, seed: int = 2024) -> list[dict]:
    rng = random.Random(seed)
    start_min = pd.Timestamp(base["order_date"].min()) + pd.Timedelta(days=35)
    start_max = pd.Timestamp(base["order_date"].max()) - pd.Timedelta(days=40)
    metrics = ["revenue", "orders", "aov", "late_delivery_rate"]
    windows = []
    for i in range(n):
        span = rng.randint(14, 21)
        offset = rng.randint(0, (start_max - start_min).days - span)
        start = start_min + pd.Timedelta(days=offset)
        end = start + pd.Timedelta(days=span - 1)
        windows.append({
            "id": f"CLEAN-{i + 1:03d}",
            "metric": metrics[i % len(metrics)],
            "start": start.date(),
            "end": end.date(),
        })
    return windows


# --------------------------------------------------------------------------- #
# main evaluation
# --------------------------------------------------------------------------- #
def evaluate(
    limit: int | None = None,
    clean_windows: int = 30,
    settings: Settings | None = None,
    save: bool = True,
    progress: bool = True,
) -> dict:
    settings = settings or Settings()
    base = load_base()
    incidents = []
    from .incidents import load_context, load_incidents
    incidents = load_incidents()
    context = load_context()
    if limit:
        incidents = incidents[:limit]

    system_top1, baseline_top1 = [], []
    system_top3, baseline_top3 = [], []
    contribution_errors, baseline_contribution_errors = [], []
    data_issue_correct, outage_flags, non_outage_data_flags = [], [], []
    times_ms = []
    per_type: dict[str, dict[str, list]] = {}

    for idx, incident in enumerate(incidents):
        if progress:
            print(f"[{idx + 1}/{len(incidents)}] {incident.id} {incident.type}", flush=True)
        artifact = investigate_incident(base, incident, context, settings)
        if save:
            save_artifact(artifact)
        explanation = artifact.explanation
        causes = explanation.get("causes", [])
        truths = [_truth_cause(c) for c in incident.causes]
        primary = truths[0]

        top1 = bool(causes) and any(match_cause(t, causes[0]) for t in truths)
        top3 = bool(causes) and any(match_cause(primary, c) for c in causes[:3])
        system_top1.append(float(top1))
        system_top3.append(float(top3))

        injected = inject(base, incident, measure=False)
        baseline_causes = baseline_predictions(injected.frame, incident, settings)
        b_top1 = bool(baseline_causes) and any(match_cause(t, baseline_causes[0]) for t in truths)
        b_top3 = bool(baseline_causes) and any(match_cause(primary, c) for c in baseline_causes[:3])
        baseline_top1.append(float(b_top1))
        baseline_top3.append(float(b_top3))

        # contribution error on a correct top-1
        if top1 and causes:
            matched = next((t for t in truths if match_cause(t, causes[0])), None)
            if matched is not None:
                true_effect = _true_effect_for(incident, matched)
                if true_effect is not None and abs(true_effect) > 1e-9:
                    contribution_errors.append(
                        min(200.0, abs(causes[0]["estimated_contribution"] - true_effect)
                            / abs(true_effect) * 100.0))
        if b_top1 and baseline_causes:
            matched = next((t for t in truths if match_cause(t, baseline_causes[0])), None)
            if matched is not None:
                true_effect = _true_effect_for(incident, matched)
                if true_effect is not None and abs(true_effect) > 1e-9:
                    baseline_contribution_errors.append(
                        min(200.0, abs(baseline_causes[0]["contribution"] - true_effect)
                            / abs(true_effect) * 100.0))

        is_outage = incident.expected_verdict == "data_issue"
        verdict_data = explanation.get("verdict") == "data_issue"
        data_issue_correct.append(float(verdict_data == is_outage))
        if is_outage:
            outage_flags.append(float(verdict_data))
        else:
            non_outage_data_flags.append(float(verdict_data))

        times_ms.append(float(artifact.elapsed_ms))
        bucket = per_type.setdefault(incident.type, {"top1": [], "top3": [], "time_ms": []})
        bucket["top1"].append(float(top1))
        bucket["top3"].append(float(top3))
        bucket["time_ms"].append(float(artifact.elapsed_ms))

    # ---- clean windows / false alarms --------------------------------------
    false_alarms, no_anomaly = [], []
    for idx, window in enumerate(_clean_windows(base, clean_windows)):
        if progress:
            print(f"[clean {idx + 1}/{clean_windows}] {window['id']}", flush=True)
        artifact = investigate_clean_window(
            base, window["metric"], window["start"], window["end"], context,
            window["id"], settings,
        )
        if save:
            save_artifact(artifact)
        verdict = artifact.explanation.get("verdict")
        false_alarms.append(float(verdict in ("real_change", "data_issue")))
        no_anomaly.append(float(verdict == "no_anomaly"))

    rounds = settings.bootstrap_rounds
    scorecard = {
        "meta": {
            "incidents": len(incidents),
            "clean_windows": clean_windows,
            "bootstrap_rounds": rounds,
            "seed": settings.seed,
            "base_dataset": "Olist Brazilian e-commerce",
        },
        "system": {
            "top1_accuracy": bootstrap_ci(system_top1, rounds=rounds),
            "top3_accuracy": bootstrap_ci(system_top3, rounds=rounds),
            "contribution_error_pct_mae": bootstrap_ci(contribution_errors, rounds=rounds),
            "contribution_error_median": (
                float(np.median(contribution_errors)) if contribution_errors else None),
            "data_issue_accuracy": bootstrap_ci(data_issue_correct, rounds=rounds),
            "data_issue_recall": bootstrap_ci(outage_flags, rounds=rounds),
            "data_issue_false_positive_rate": bootstrap_ci(non_outage_data_flags, rounds=rounds),
            "false_alarm_rate": bootstrap_ci(false_alarms, rounds=rounds),
            "no_anomaly_rate": bootstrap_ci(no_anomaly, rounds=rounds),
            "time_to_explanation_ms": bootstrap_ci(times_ms, rounds=rounds),
            "time_to_explanation_median_ms": float(np.median(times_ms)) if times_ms else None,
        },
        "baseline": {
            "top1_accuracy": bootstrap_ci(baseline_top1, rounds=rounds),
            "top3_accuracy": bootstrap_ci(baseline_top3, rounds=rounds),
            "contribution_error_pct_mae": bootstrap_ci(baseline_contribution_errors, rounds=rounds),
        },
        "top1_delta_vs_baseline": _paired_delta_ci(system_top1, baseline_top1, rounds),
        "top3_delta_vs_baseline": _paired_delta_ci(system_top3, baseline_top3, rounds),
        "per_type": {
            key: {
                "top1_accuracy": float(np.mean(value["top1"])) if value["top1"] else None,
                "top3_accuracy": float(np.mean(value["top3"])) if value["top3"] else None,
                "mean_time_ms": float(np.mean(value["time_ms"])) if value["time_ms"] else None,
                "n": len(value["top1"]),
            }
            for key, value in per_type.items()
        },
    }
    if save:
        SCORECARD_JSON.write_text(json.dumps(scorecard, indent=2))
    return scorecard


def _true_effect_for(incident: Incident, matched: dict) -> float | None:
    effects = incident.true_effects or {}
    per_cause = effects.get("per_cause") or []
    for i, cause in enumerate(incident.causes):
        if _truth_cause(cause) == matched:
            return float(per_cause[i]) if i < len(per_cause) else effects.get("total")
    return effects.get("total")


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #
def _fmt_raw(block: dict) -> str:
    if not block or block.get("value") is None:
        return "n/a"
    return (f"{block['value']:6.1f}% [{block['ci_low']:.1f}, {block['ci_high']:.1f}]")


def _fmt(block: dict, pct: bool = True) -> str:
    if not block or block.get("value") is None:
        return "n/a"
    scale = 100.0 if pct else 1.0
    return (f"{block['value'] * scale:6.1f}% [{block['ci_low'] * scale:.1f}, "
            f"{block['ci_high'] * scale:.1f}]")


def format_scorecard(scorecard: dict) -> str:
    system = scorecard["system"]
    baseline = scorecard["baseline"]
    lines = [
        "",
        "MetricMD evaluation",
        f"  {scorecard['meta']['incidents']} incidents · "
        f"{scorecard['meta']['clean_windows']} clean windows · "
        f"{scorecard['meta']['bootstrap_rounds']} bootstrap rounds · Olist base data",
        "",
        "  Cause accuracy (95% bootstrap CI)",
        f"    Top-1   system {_fmt(system['top1_accuracy'])}   "
        f"baseline {_fmt(baseline['top1_accuracy'])}   "
        f"Δ {scorecard['top1_delta_vs_baseline']['value'] * 100:+.1f} pts",
        f"    Top-3   system {_fmt(system['top3_accuracy'])}   "
        f"baseline {_fmt(baseline['top3_accuracy'])}   "
        f"Δ {scorecard['top3_delta_vs_baseline']['value'] * 100:+.1f} pts",
        "",
        "  Calibration & operations",
        f"    Contribution error (MAE)      {_fmt_raw(system['contribution_error_pct_mae'])}",
        f"    Contribution error (median)   {system['contribution_error_median']:.1f}%"
        if system["contribution_error_median"] is not None else
        "    Contribution error (median)   n/a",
        f"    Data-issue accuracy           {_fmt(system['data_issue_accuracy'])}",
        f"    Data-issue recall             {_fmt(system['data_issue_recall'])}",
        f"    Data-issue false positives    {_fmt(system['data_issue_false_positive_rate'])}",
        f"    False-alarm rate (clean)      {_fmt(system['false_alarm_rate'])}",
        f"    No-anomaly rate (clean)       {_fmt(system['no_anomaly_rate'])}",
        f"    Time to explanation           {system['time_to_explanation_ms']['value']:.0f} ms "
        f"mean / {system['time_to_explanation_median_ms']:.0f} ms median",
        "",
        "  By incident type",
    ]
    for key, value in sorted(scorecard["per_type"].items()):
        lines.append(f"    {key:<18} n={value['n']:<3} top-1 {value['top1_accuracy'] * 100:5.1f}%   "
                     f"top-3 {value['top3_accuracy'] * 100:5.1f}%   "
                     f"{value['mean_time_ms']:.0f} ms")
    lines.append("")
    return "\n".join(lines)
