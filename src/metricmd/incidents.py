"""Generate the 60-incident benchmark and the business context store."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import duckdb
import pandas as pd
import yaml

from .config import CONTEXT_PARQUET, INCIDENTS_JSON, INCIDENTS_YAML, ensure_dirs
from .injector import (
    FAMILY_DATA,
    FAMILY_MIX,
    FAMILY_PRICE,
    FAMILY_VOLUME,
    VERDICT_DATA,
    VERDICT_REAL,
    Cause,
    Incident,
    inject,
    summarize_segments,
)

N_INCIDENTS = 60
DEFAULT_SEED = 20240517
DATA_START = date(2017, 2, 15)
DATA_END = date(2018, 6, 30)
EXCLUDED = ((date(2017, 11, 15), date(2017, 12, 10)),)


@dataclass
class Catalog:
    states: list[str]
    promo_states: list[str]
    categories: list[str]
    high_categories: list[str]
    low_categories: list[str]
    payments: list[str]


# --------------------------------------------------------------------------- #
# catalog
# --------------------------------------------------------------------------- #
def build_catalog(base: pd.DataFrame) -> Catalog:
    states = summarize_segments(base, "state", min_daily=3.0)
    categories = summarize_segments(base, "category", min_daily=5.0)
    payments = summarize_segments(base, "payment_type", min_daily=1.0)

    state_names = states.loc[states["orders_per_day"] >= 7.0, "state"].tolist()
    promo_states = states.head(3)["state"].tolist()
    category_names = categories.head(12)["category"].tolist()
    volume_categories = categories.head(8)
    high = volume_categories.sort_values("aov", ascending=False).head(1)["category"].tolist()
    low = volume_categories.sort_values("aov").head(1)["category"].tolist()
    payment_names = payments["payment_type"].tolist()
    return Catalog(
        states=state_names,
        promo_states=promo_states,
        categories=category_names,
        high_categories=high,
        low_categories=low,
        payments=payment_names,
    )


# --------------------------------------------------------------------------- #
# windows and specs
# --------------------------------------------------------------------------- #
def _outside_excluded(start: date, end: date) -> bool:
    return all(not (start <= ex_end and end >= ex_start) for ex_start, ex_end in EXCLUDED)


def _random_window(rng: random.Random, duration: int) -> tuple[date, date]:
    for _ in range(500):
        span = (DATA_END - DATA_START).days - duration
        start = DATA_START + timedelta(days=rng.randint(0, span))
        end = start + timedelta(days=duration)
        if _outside_excluded(start, end):
            return start, end
    raise RuntimeError("could not place an incident window")


def _build_one(rng: random.Random, catalog: Catalog, incident_type: str, idx: int, seed: int) -> Incident:
    incident_id = f"INC-{idx + 1:04d}"
    causes: list[Cause] = []
    target = "orders"
    verdict = VERDICT_REAL
    notes = ""

    if incident_type == "segment_drop":
        state = rng.choice(catalog.states)
        start, end = _random_window(rng, rng.randint(10, 18))
        causes = [Cause("primary", FAMILY_VOLUME, "segment_drop", "state", state,
                        round(rng.uniform(0.28, 0.52), 3),
                        description=f"Order volume in {state} falls for {state} customers")]
        target = "orders"
    elif incident_type == "price_change":
        category = rng.choice(catalog.categories[:3])
        start, end = _random_window(rng, rng.randint(12, 18))
        magnitude = rng.choice([-0.25, -0.2, -0.15, 0.15, 0.2, 0.25])
        causes = [Cause("primary", FAMILY_PRICE, "price_change", "category", category,
                        float(magnitude), description=f"Price table moves {magnitude:+.0%} in {category}")]
        target = "aov"
    elif incident_type == "tracking_outage":
        start, end = _random_window(rng, rng.randint(4, 6))
        if rng.random() < 0.6:
            causes = [Cause("primary", FAMILY_DATA, "tracking_outage", "global", "all",
                            round(rng.uniform(0.25, 0.55), 3),
                            description="Order tracking feed loses whole days of rows")]
        else:
            dimension = "payment_type" if rng.random() < 0.6 else "state"
            pool = catalog.payments if dimension == "payment_type" else catalog.states
            segment = rng.choice(pool)
            causes = [Cause("primary", FAMILY_DATA, "tracking_outage", dimension, segment, 1.0,
                            description=f"Tracking rows missing for {segment}")]
        target = "revenue"
        verdict = VERDICT_DATA
        notes = "Rows disappear: this is a pipeline problem, not a demand problem."
    elif incident_type == "mix_shift":
        high = rng.choice(catalog.high_categories)
        low = rng.choice([c for c in catalog.low_categories if c != high])
        start, end = _random_window(rng, rng.randint(14, 20))
        causes = [Cause("primary", FAMILY_MIX, "mix_shift", "category", f"{high}->{low}",
                        round(rng.uniform(0.55, 0.8), 3), from_segment=high, to_segment=low,
                        description=f"Volume rotates from high-value {high} into low-value {low}")]
        target = "aov"
    elif incident_type == "promotion_combo":
        state = rng.choice(catalog.promo_states)
        start, end = _random_window(rng, rng.randint(8, 11))
        promo = Cause("primary", FAMILY_VOLUME, "promotion", "state", state,
                      round(rng.uniform(0.55, 0.9), 3),
                      description=f"Paid-media promotion spikes orders in {state}")
        roll = rng.random()
        if roll < 0.4:
            category = rng.choice([c for c in catalog.categories])
            second = Cause("secondary", FAMILY_PRICE, "price_change", "category", category,
                           float(rng.choice([-0.18, -0.12, 0.12, 0.18])),
                           description=f"Overlapping price change in {category}")
        elif roll < 0.75:
            state2 = rng.choice([s for s in catalog.states if s != state])
            second = Cause("secondary", FAMILY_VOLUME, "segment_drop", "state", state2,
                           round(rng.uniform(0.18, 0.32), 3),
                           description=f"Overlapping logistics-driven dip in {state2}")
        else:
            high = rng.choice(catalog.high_categories)
            low = rng.choice([c for c in catalog.low_categories if c != high])
            second = Cause("secondary", FAMILY_MIX, "mix_shift", "category", f"{high}->{low}",
                           round(rng.uniform(0.5, 0.7), 3), from_segment=high, to_segment=low,
                           description=f"Overlapping assortment rotation {high}->{low}")
        causes = [promo, second]
        target = "revenue"
        notes = "Promotion spike overlaps a second causal event."

    return Incident(
        id=incident_id,
        type=incident_type,
        seed=seed,
        start=start,
        end=end,
        target_metric=target,
        causes=causes,
        expected_verdict=verdict,
        notes=notes,
    )


TYPE_CYCLE = ["segment_drop", "price_change", "tracking_outage", "mix_shift", "promotion_combo"]


def generate_incidents(base: pd.DataFrame, n: int = N_INCIDENTS, seed: int = DEFAULT_SEED) -> list[Incident]:
    rng = random.Random(seed)
    catalog = build_catalog(base)
    order = [TYPE_CYCLE[i % len(TYPE_CYCLE)] for i in range(n)]
    rng.shuffle(order)
    incidents: list[Incident] = []
    for idx, incident_type in enumerate(order):
        incident = _build_one(rng, catalog, incident_type, idx, seed=1000 + idx)
        inject(base, incident, measure=True)
        incidents.append(incident)
    return incidents


# --------------------------------------------------------------------------- #
# persistence
# --------------------------------------------------------------------------- #
def incidents_to_payload(incidents: list[Incident]) -> dict:
    return {
        "meta": {
            "generator": "metricmd.injector",
            "seed": DEFAULT_SEED,
            "count": len(incidents),
            "base_dataset": "Olist Brazilian e-commerce",
            "types": TYPE_CYCLE,
        },
        "incidents": [incident.to_dict() for incident in incidents],
    }


def write_incidents(incidents: list[Incident]) -> None:
    ensure_dirs()
    payload = incidents_to_payload(incidents)
    INCIDENTS_YAML.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True))
    INCIDENTS_JSON.write_text(json.dumps(payload, indent=2, default=str))


def load_incidents(path: Path = INCIDENTS_YAML) -> list[Incident]:
    payload = yaml.safe_load(path.read_text())
    incidents: list[Incident] = []
    for row in payload["incidents"]:
        causes = [
            Cause(
                role=c["role"],
                family=c["family"],
                cause_type=c["cause_type"],
                dimension=c["dimension"],
                segment=c["segment"],
                magnitude=float(c.get("magnitude", 0.0)),
                from_segment=c.get("from_segment"),
                to_segment=c.get("to_segment"),
                description=c.get("description", ""),
            )
            for c in row["causes"]
        ]
        incidents.append(
            Incident(
                id=row["id"],
                type=row["type"],
                seed=int(row["seed"]),
                start=date.fromisoformat(str(row["start"])),
                end=date.fromisoformat(str(row["end"])),
                target_metric=row["target_metric"],
                causes=causes,
                expected_verdict=row["expected_verdict"],
                notes=row.get("notes", ""),
                true_effects=row.get("true_effects", {}),
            )
        )
    return incidents


# --------------------------------------------------------------------------- #
# context store (releases, campaigns, price changes, ...)
# --------------------------------------------------------------------------- #
FIXED_EVENTS = [
    ("2017-11-24", "2017-11-27", "campaign", "global", "all", "Black Friday marketplace campaign", "up", "high"),
    ("2017-12-15", "2017-12-20", "logistics", "global", "all", "Carrier holiday cut-off", "down", "medium"),
    ("2018-01-05", "2018-01-05", "release", "global", "all", "Checkout service release 2.4", "up", "low"),
    ("2018-02-12", "2018-02-14", "campaign", "global", "all", "Carnival campaign", "up", "medium"),
    ("2018-03-08", "2018-03-10", "logistics", "state", "SP", "Sao Paulo carrier strike", "down", "high"),
    ("2018-05-01", "2018-05-14", "campaign", "global", "all", "Mother's day campaign", "up", "medium"),
    ("2018-06-12", "2018-06-12", "release", "payment_type", "credit_card", "Payment gateway upgrade", "down", "low"),
    ("2017-08-20", "2017-08-20", "price_change", "category", "watches_gifts", "Price table update: watches & gifts", "up", "medium"),
    ("2018-04-03", "2018-04-04", "outage", "global", "all", "Tracking API degradation", "down", "high"),
    ("2018-02-20", "2018-02-20", "price_change", "category", "health_beauty", "Beauty supplier repricing", "down", "medium"),
    ("2017-09-11", "2017-09-11", "release", "global", "all", "Warehouse allocation service deploy", "up", "low"),
    ("2018-07-02", "2018-07-06", "campaign", "state", "RJ", "Rio retail week", "up", "medium"),
]

EVENT_TYPES = ["campaign", "price_change", "release", "outage", "logistics", "competitor", "holiday"]


def _event(idx: int, start: date, end: date, etype: str, dimension: str, segment: str,
           description: str, direction: str, strength: str) -> dict:
    return {
        "event_id": f"EVT-{idx:04d}",
        "date": str(start),
        "end_date": str(end),
        "type": etype,
        "dimension": dimension,
        "segment": segment,
        "description": description,
        "source": f"https://wiki.internal/metricmd/events/EVT-{idx:04d}",
        "expected_direction": direction,
        "strength": strength,
    }


def generate_context_events(incidents: list[Incident], catalog: Catalog, seed: int = DEFAULT_SEED) -> list[dict]:
    rng = random.Random(seed + 1)
    events: list[dict] = []
    for row in FIXED_EVENTS:
        start, end, etype, dim, seg, desc, direction, strength = row
        events.append(_event(len(events) + 1, date.fromisoformat(start), date.fromisoformat(end),
                             etype, dim, seg, desc, direction, strength))

    for incident in incidents:
        cause = incident.primary
        match_prob = {
            "segment_drop": 0.4,
            "price_change": 0.55,
            "tracking_outage": 0.7,
            "mix_shift": 0.5,
            "promotion_combo": 0.75,
        }[incident.type]
        if rng.random() < match_prob:
            if incident.type == "segment_drop":
                desc = f"Regional logistics notice for {cause.segment}"
                etype, direction = "logistics", "down"
            elif incident.type == "price_change":
                desc = f"Category price update in {cause.segment}"
                etype, direction = "price_change", "up" if cause.magnitude > 0 else "down"
            elif incident.type == "tracking_outage":
                desc = "Tracking pipeline incident review"
                etype, direction = "outage", "down"
            elif incident.type == "mix_shift":
                desc = f"Assortment rotation {cause.from_segment} -> {cause.to_segment}"
                etype, direction = "price_change", "down"
            else:
                desc = f"Paid media campaign in {cause.segment}"
                etype, direction = "campaign", "up"
            events.append(_event(len(events) + 1, incident.start, incident.end, etype,
                                 cause.dimension, cause.segment, desc, direction,
                                 rng.choice(["low", "medium", "high"])))

        for _ in range(rng.randint(1, 2)):
            offset = rng.randint(-5, 8)
            ev_date = incident.start + timedelta(days=offset)
            ev_end = ev_date + timedelta(days=rng.randint(0, 6))
            etype = rng.choice(EVENT_TYPES)
            dimension = rng.choice(["state", "category", "payment_type", "global"])
            if dimension == "state":
                pool = catalog.states
            elif dimension == "category":
                pool = catalog.categories
            elif dimension == "payment_type":
                pool = catalog.payments
            else:
                pool = ["all"]
            segment = rng.choice(pool)
            if (dimension, segment) == (cause.dimension, cause.segment):
                continue
            desc = f"{etype.replace('_', ' ').title()} event affecting {segment}"
            events.append(_event(len(events) + 1, ev_date, ev_end, etype, dimension, segment,
                                 desc, rng.choice(["up", "down"]),
                                 rng.choice(["low", "medium", "high"])))

    # de-duplicate on the meaningful fields
    seen: set[tuple] = set()
    unique: list[dict] = []
    for event in events:
        key = (event["date"], event["type"], event["dimension"], event["segment"], event["description"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(event)
    return unique


def write_context(events: list[dict]) -> None:
    ensure_dirs()
    frame = pd.DataFrame(events)
    con = duckdb.connect()
    try:
        con.register("events_df", frame)
        con.execute(f"COPY (SELECT * FROM events_df) TO '{CONTEXT_PARQUET}' (FORMAT PARQUET)")
    finally:
        con.close()


def load_context() -> pd.DataFrame:
    con = duckdb.connect()
    try:
        return con.execute(f"SELECT * FROM read_parquet('{CONTEXT_PARQUET}')").df()
    finally:
        con.close()


def build_benchmark(base: pd.DataFrame, force: bool = False) -> list[Incident]:
    if INCIDENTS_YAML.exists() and not force:
        return load_incidents()
    incidents = generate_incidents(base)
    write_incidents(incidents)
    catalog = build_catalog(base)
    write_context(generate_context_events(incidents, catalog))
    return incidents


def generate_one(base: pd.DataFrame, incident_type: str | None = None,
                 seed: int | None = None) -> Incident:
    """Create (and measure) a single fresh incident, for the inject button."""
    import time

    seed = int(seed if seed is not None else time.time_ns() % 1_000_000)
    rng = random.Random(seed)
    catalog = build_catalog(base)
    incident_type = incident_type or rng.choice(TYPE_CYCLE)
    if incident_type not in TYPE_CYCLE:
        raise ValueError(f"unknown incident type {incident_type!r}")
    incident = _build_one(rng, catalog, incident_type, idx=9000 + seed % 1000, seed=seed)
    incident.id = f"INC-LIVE-{seed:06d}"
    inject(base, incident, measure=True)
    return incident
