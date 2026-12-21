"""Paths and runtime configuration.

All paths can be relocated with the ``METRICMD_HOME`` environment variable,
which is useful for tests and for running against a different warehouse.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = Path(os.environ.get("METRICMD_HOME", PACKAGE_ROOT))
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
ARTIFACTS_DIR = DATA_DIR / "artifacts"
CONFIG_DIR = PROJECT_ROOT / "config"
METRICS_DIR = CONFIG_DIR / "metrics"
WEB_DIR = PROJECT_ROOT / "web"

BASE_PARQUET = ARTIFACTS_DIR / "base_orders.parquet"
BASE_DUCKDB = ARTIFACTS_DIR / "base.duckdb"
INCIDENTS_YAML = ARTIFACTS_DIR / "incidents.yaml"
INCIDENTS_JSON = ARTIFACTS_DIR / "incidents.json"
CONTEXT_PARQUET = ARTIFACTS_DIR / "context_events.parquet"
SCORECARD_JSON = ARTIFACTS_DIR / "scorecard.json"
DASHBOARD_JSON = ARTIFACTS_DIR / "dashboard.json"
INVESTIGATIONS_DIR = ARTIFACTS_DIR / "investigations"


@dataclass(frozen=True)
class Settings:
    """Small immutable settings bag shared by the pipeline."""

    sensitivity: float = 1.0
    anomaly_threshold: float = 4.5
    min_anomaly_days: int = 2
    baseline_days: int = 28
    min_segment_volume: float = 8.0
    bootstrap_rounds: int = 500
    seed: int = 42

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            sensitivity=float(os.environ.get("METRICMD_SENSITIVITY", "1.0")),
            anomaly_threshold=float(os.environ.get("METRICMD_ANOMALY_THRESHOLD", "4.5")),
            baseline_days=int(os.environ.get("METRICMD_BASELINE_DAYS", "28")),
            bootstrap_rounds=int(os.environ.get("METRICMD_BOOTSTRAP_ROUNDS", "500")),
        )


def ensure_dirs() -> None:
    for path in (RAW_DIR, ARTIFACTS_DIR, INVESTIGATIONS_DIR):
        path.mkdir(parents=True, exist_ok=True)
