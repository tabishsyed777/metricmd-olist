"""The metric layer: YAML metric definitions executed through DuckDB.

A metric definition owns its SQL, grain, allowed dimensions and dimension
hierarchies.  The layer validates dimension names before they are interpolated
into SQL and always binds dates / filter values as query parameters.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import pandas as pd
import yaml

from .config import METRICS_DIR

METRIC_KINDS = {"additive", "ratio"}


class MetricError(ValueError):
    """Raised for an invalid metric definition or request."""


@dataclass(frozen=True)
class MetricDefinition:
    name: str
    label: str
    description: str
    kind: str
    unit: str
    direction: str
    grain: tuple[str, ...]
    dimensions: tuple[str, ...]
    allowed_dimensions: tuple[str, ...]
    hierarchies: dict[str, list[str]] = field(default_factory=dict)
    sql: str = ""

    @property
    def is_ratio(self) -> bool:
        return self.kind == "ratio"

    @classmethod
    def from_yaml(cls, path: Path) -> MetricDefinition:
        payload = yaml.safe_load(path.read_text())
        required = {"name", "kind", "sql", "allowed_dimensions"}
        missing = required - payload.keys()
        if missing:
            raise MetricError(f"{path.name}: missing fields {sorted(missing)}")
        kind = payload["kind"]
        if kind not in METRIC_KINDS:
            raise MetricError(f"{path.name}: kind must be one of {sorted(METRIC_KINDS)}")
        if "{dim_select}" not in payload["sql"]:
            raise MetricError(f"{path.name}: SQL must contain a {{dim_select}} placeholder")
        dims = tuple(payload.get("dimensions") or payload["allowed_dimensions"])
        return cls(
            name=payload["name"],
            label=payload.get("label", payload["name"]),
            description=payload.get("description", ""),
            kind=kind,
            unit=payload.get("unit", ""),
            direction=payload.get("direction", "higher_is_better"),
            grain=tuple(payload.get("grain", ["day"])),
            dimensions=dims,
            allowed_dimensions=tuple(payload["allowed_dimensions"]),
            hierarchies={k: list(v) for k, v in (payload.get("hierarchies") or {}).items()},
            sql=payload["sql"],
        )


def load_metrics(metrics_dir: Path = METRICS_DIR) -> dict[str, MetricDefinition]:
    metrics: dict[str, MetricDefinition] = {}
    for path in sorted(Path(metrics_dir).glob("*.yaml")):
        definition = MetricDefinition.from_yaml(path)
        if definition.name in metrics:
            raise MetricError(f"duplicate metric name: {definition.name}")
        metrics[definition.name] = definition
    if not metrics:
        raise MetricError(f"no metric definitions found in {metrics_dir}")
    return metrics


class MetricLayer:
    """Executes metric definitions against a DuckDB connection."""

    FACT_TABLE = "fact_orders"

    def __init__(
        self,
        con: duckdb.DuckDBPyConnection,
        metrics_dir: Path = METRICS_DIR,
        fact_table: str = FACT_TABLE,
    ) -> None:
        self.con = con
        self.fact_table = fact_table
        self.metrics = load_metrics(metrics_dir)

    # ------------------------------------------------------------------ basics
    def names(self) -> list[str]:
        return sorted(self.metrics)

    def get(self, name: str) -> MetricDefinition:
        try:
            return self.metrics[name]
        except KeyError as exc:
            raise MetricError(f"unknown metric {name!r}; have {self.names()}") from exc

    def _validate_dimensions(self, definition: MetricDefinition, dimensions: Sequence[str]) -> None:
        bad = [d for d in dimensions if d not in definition.allowed_dimensions]
        if bad:
            raise MetricError(
                f"metric {definition.name!r} does not allow dimensions {bad}; "
                f"allowed: {list(definition.allowed_dimensions)}"
            )
        if len(set(dimensions)) != len(dimensions):
            raise MetricError(f"duplicate dimensions requested: {list(dimensions)}")

    def _sql(
        self,
        definition: MetricDefinition,
        dimensions: Sequence[str],
        filters: dict[str, object] | None,
    ) -> tuple[str, list[object]]:
        self._validate_dimensions(definition, dimensions)
        filters = filters or {}
        bad = [key for key in filters if key not in definition.allowed_dimensions]
        if bad:
            raise MetricError(f"cannot filter metric {definition.name!r} on {bad}")
        dim_select = "".join(f",\n        {dim}" for dim in dimensions)
        filter_sql = ""
        for key in filters:
            filter_sql += f" AND {key} = ?"
        sql = definition.sql.format(dim_select=dim_select, filter_sql=filter_sql)
        return sql, list(filters.values())

    @staticmethod
    def _value_column(frame: pd.DataFrame, definition: MetricDefinition) -> pd.DataFrame:
        if "numerator" not in frame or "denominator" not in frame:
            raise MetricError(f"metric SQL for {definition.name!r} must return numerator and denominator")
        frame = frame.copy()
        if definition.is_ratio:
            denominator = frame["denominator"].astype(float)
            frame["value"] = frame["numerator"].astype(float) / denominator.where(denominator != 0)
        else:
            frame["value"] = frame["numerator"]
        return frame

    # --------------------------------------------------------------- query API
    def daily(
        self,
        name: str,
        start,
        end,
        dimensions: Sequence[str] | None = None,
        filters: dict[str, object] | None = None,
    ) -> pd.DataFrame:
        """Daily metric by zero or more dimensions.

        Returns columns ``date``, the requested dimension columns, ``numerator``,
        ``denominator`` and ``value``.
        """
        definition = self.get(name)
        dims = tuple(dimensions or ())
        sql, params = self._sql(definition, dims, filters)
        frame = self.con.execute(sql, [start, end, *params]).df()
        if frame.empty:
            columns = ["date", *dims, "numerator", "denominator", "value"]
            return pd.DataFrame(columns=columns)
        frame["date"] = pd.to_datetime(frame["date"])
        frame = self._value_column(frame, definition)
        return frame.sort_values(["date", *dims]).reset_index(drop=True)

    def daily_long(
        self,
        name: str,
        start,
        end,
        dimension: str,
        filters: dict[str, object] | None = None,
    ) -> pd.DataFrame:
        """Daily metric for a single dimension in long form (``segment`` column)."""
        frame = self.daily(name, start, end, dimensions=[dimension], filters=filters)
        if frame.empty:
            return pd.DataFrame(columns=["date", "segment", "numerator", "denominator", "value"])
        frame = frame.rename(columns={dimension: "segment"})
        return frame[["date", "segment", "numerator", "denominator", "value"]]

    def total(
        self,
        name: str,
        start,
        end,
        filters: dict[str, object] | None = None,
    ) -> float:
        """Metric value over a period (ratio metrics aggregate numerator/denominator)."""
        frame = self.daily(name, start, end, filters=filters)
        return self.value_of(name, frame)

    def totals_by(
        self,
        name: str,
        start,
        end,
        dimension: str,
        filters: dict[str, object] | None = None,
    ) -> pd.DataFrame:
        """Period totals per segment for one dimension."""
        frame = self.daily(name, start, end, dimensions=[dimension], filters=filters)
        if frame.empty:
            return pd.DataFrame(columns=[dimension, "numerator", "denominator", "value"])
        grouped = (
            frame.groupby(dimension, as_index=False)[["numerator", "denominator"]]
            .sum()
            .rename(columns={dimension: "segment"})
        )
        return self._value_column(grouped, self.get(name))

    def value_of(self, name: str, frame: pd.DataFrame) -> float:
        """Collapse a metric frame to one value (ratio-aware)."""
        definition = self.get(name)
        if frame is None or frame.empty:
            return float("nan")
        numerator = float(frame["numerator"].sum())
        if definition.is_ratio:
            denominator = float(frame["denominator"].sum())
            return numerator / denominator if denominator else float("nan")
        return numerator

    def dimensions(self) -> list[str]:
        """Union of allowed dimensions, useful for generic scans."""
        dims: set[str] = set()
        for definition in self.metrics.values():
            dims.update(definition.allowed_dimensions)
        return sorted(dims)

    def describe(self) -> list[dict]:
        return [
            {
                "name": d.name,
                "label": d.label,
                "kind": d.kind,
                "unit": d.unit,
                "dimensions": list(d.allowed_dimensions),
                "hierarchies": d.hierarchies,
            }
            for d in self.metrics.values()
        ]


def open_memory_db(fact: pd.DataFrame, table: str = MetricLayer.FACT_TABLE) -> duckdb.DuckDBPyConnection:
    """Create an in-memory DuckDB with a registered fact table."""
    con = duckdb.connect()
    con.register("_fact_df", fact)
    con.execute(f"CREATE TABLE {table} AS SELECT * FROM _fact_df")
    con.unregister("_fact_df")
    return con
