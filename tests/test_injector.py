import pandas as pd
import pytest

from metricmd.injector import Cause, Incident, inject, metric_value


def _fact(days: int = 90) -> pd.DataFrame:
    rows = []
    base = pd.Timestamp("2018-01-01")
    for day in range(days):
        for state, count in (("SP", 12), ("RJ", 6), ("MG", 4)):
            for i in range(count):
                category = "high" if (day + i) % 3 == 0 else "low"
                value = 220.0 if category == "high" else 90.0
                rows.append({
                    "order_id": f"{state}-{day}-{i}",
                    "order_date": base + pd.Timedelta(days=day),
                    "state": state,
                    "category": category,
                    "payment_type": "credit_card" if i % 3 else "boleto",
                    "price": value,
                    "freight": 0.0,
                    "order_value": value,
                    "delivered_date": base,
                    "estimated_date": base,
                    "delivered": True,
                    "late": i % 10 == 0,
                })
    frame = pd.DataFrame(rows)
    frame["order_date"] = pd.to_datetime(frame["order_date"])
    return frame


def _incident(cause: Cause, start="2018-03-01", end="2018-03-14", metric="orders") -> Incident:
    return Incident("INC-T", cause.cause_type, 7, pd.Timestamp(start).date(),
                    pd.Timestamp(end).date(), metric, [cause], "real_change")


def test_segment_drop_reduces_orders_and_keeps_aov():
    base = _fact()
    incident = _incident(Cause("primary", "volume", "segment_drop", "state", "RJ", 0.5))
    result = inject(base, incident)
    assert metric_value(result.frame, "orders", incident.start, incident.end) < \
        metric_value(base, "orders", incident.start, incident.end)
    rj = result.frame.loc[result.frame["state"] == "RJ"]
    # random row removal preserves the value distribution up to sampling noise
    assert rj["order_value"].mean() == pytest.approx(
        base.loc[base["state"] == "RJ", "order_value"].mean(), rel=0.05)
    assert incident.true_effects["primary"] < 0


def test_price_change_moves_aov_and_not_orders():
    base = _fact()
    incident = _incident(Cause("primary", "price", "price_change", "category", "high", 0.25),
                         metric="aov")
    result = inject(base, incident)
    assert metric_value(result.frame, "orders", incident.start, incident.end) == \
        metric_value(base, "orders", incident.start, incident.end)
    assert metric_value(result.frame, "aov", incident.start, incident.end) > \
        metric_value(base, "aov", incident.start, incident.end)
    assert incident.true_effects["primary"] > 0


def test_tracking_outage_removes_rows():
    base = _fact()
    incident = _incident(Cause("primary", "data", "tracking_outage", "global", "all", 0.5),
                         metric="revenue")
    result = inject(base, incident)
    assert len(result.frame) < len(base)
    assert metric_value(result.frame, "revenue", incident.start, incident.end) < \
        metric_value(base, "revenue", incident.start, incident.end)


def test_mix_shift_keeps_orders_and_lowers_aov():
    base = _fact()
    incident = _incident(Cause("primary", "mix", "mix_shift", "category", "high->low", 0.8,
                               from_segment="high", to_segment="low"), metric="aov")
    result = inject(base, incident)
    assert metric_value(result.frame, "orders", incident.start, incident.end) == \
        metric_value(base, "orders", incident.start, incident.end)
    assert metric_value(result.frame, "aov", incident.start, incident.end) < \
        metric_value(base, "aov", incident.start, incident.end)


def test_promotion_increases_orders():
    base = _fact()
    incident = _incident(Cause("primary", "volume", "promotion", "state", "SP", 0.6),
                         metric="orders")
    result = inject(base, incident)
    assert metric_value(result.frame, "orders", incident.start, incident.end) > \
        metric_value(base, "orders", incident.start, incident.end)
    assert result.frame["order_id"].is_unique


def test_incident_is_deterministic_given_seed():
    base = _fact()
    first = _incident(Cause("primary", "volume", "segment_drop", "state", "MG", 0.3))
    second = _incident(Cause("primary", "volume", "segment_drop", "state", "MG", 0.3))
    a = inject(base, first).frame
    b = inject(base, second).frame
    pd.testing.assert_frame_equal(a, b)
