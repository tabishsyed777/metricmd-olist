import pandas as pd
import pytest

from metricmd.injector import metric_value
from metricmd.metric_layer import MetricError, MetricLayer, open_memory_db


def _fact() -> pd.DataFrame:
    rows = []
    base = pd.Timestamp("2018-01-01")
    for day in range(40):
        for i in range(6):
            rows.append({
                "order_id": f"O-{day}-{i}",
                "order_date": base + pd.Timedelta(days=day),
                "state": "SP" if i % 3 else "RJ",
                "category": "A" if i % 2 else "B",
                "payment_type": "credit_card" if i % 4 else "boleto",
                "price": 100.0 + i,
                "freight": 5.0,
                "order_value": 105.0 + i,
                "delivered_date": base,
                "estimated_date": base,
                "delivered": True,
                "late": i % 5 == 0,
            })
    frame = pd.DataFrame(rows)
    frame["order_date"] = pd.to_datetime(frame["order_date"])
    return frame


@pytest.fixture
def layer():
    con = open_memory_db(_fact())
    yield MetricLayer(con)
    con.close()


def test_loads_all_metric_definitions(layer):
    assert layer.names() == ["aov", "late_delivery_rate", "orders", "revenue"]
    revenue = layer.get("revenue")
    assert revenue.kind == "additive"
    assert "state" in revenue.allowed_dimensions
    assert "geography" in revenue.hierarchies


def test_daily_additive_and_ratio(layer):
    revenue = layer.daily("revenue", "2018-01-01", "2018-01-05")
    assert len(revenue) == 5
    assert revenue["value"].sum() == pytest.approx(revenue["numerator"].sum())
    aov = layer.daily("aov", "2018-01-01", "2018-01-05")
    assert (aov["value"] == aov["numerator"] / aov["denominator"]).all()


def test_dimension_query_and_filter(layer):
    frame = layer.daily("orders", "2018-01-01", "2018-01-10", dimensions=["state"])
    assert set(frame["state"]) == {"SP", "RJ"}
    filtered = layer.daily("orders", "2018-01-01", "2018-01-10", dimensions=["state"],
                           filters={"state": "SP"})
    assert set(filtered["state"]) == {"SP"}


def test_rejects_unknown_dimension(layer):
    with pytest.raises(MetricError):
        layer.daily("revenue", "2018-01-01", "2018-01-05", dimensions=["seller_id"])
    with pytest.raises(MetricError):
        layer.daily("revenue", "2018-01-01", "2018-01-05", filters={"seller_id": "x"})


def test_metric_layer_matches_injector_semantics(layer):
    fact = _fact()
    for metric in ("revenue", "orders", "aov", "late_delivery_rate"):
        expected = metric_value(fact, metric, "2018-01-10", "2018-01-25")
        actual = layer.total(metric, "2018-01-10", "2018-01-25")
        assert actual == pytest.approx(expected, rel=1e-9, nan_ok=True)
