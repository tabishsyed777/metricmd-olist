import numpy as np
import pandas as pd

from metricmd.anomaly import detect_series, robust_z, scan_metric
from metricmd.metric_layer import MetricLayer, open_memory_db


def _fact(days: int = 150, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    start = pd.Timestamp("2018-01-01")
    for day in range(days):
        date = start + pd.Timedelta(days=day)
        counts = {"SP": 24, "RJ": 12, "MG": 10}
        for state, count in counts.items():
            n = max(0, int(rng.normal(count, 2)))
            for i in range(n):
                rows.append({
                    "order_id": f"{state}-{day}-{i}",
                    "order_date": date,
                    "state": state,
                    "category": "A" if i % 2 else "B",
                    "payment_type": "credit_card",
                    "price": 100.0,
                    "freight": 0.0,
                    "order_value": 100.0,
                    "delivered_date": date,
                    "estimated_date": date,
                    "delivered": True,
                    "late": i % 20 == 0,
                })
    frame = pd.DataFrame(rows)
    frame["order_date"] = pd.to_datetime(frame["order_date"])
    return frame


def test_robust_z_is_mad_scaled():
    z = robust_z([1, 2, 3, 4, 5, 100])
    assert z[-1] > 20
    assert z[-1] > 10 * max(abs(v) for v in z[:-1])


def test_detect_series_finds_sustained_level_shift():
    index = pd.date_range("2018-01-01", periods=120, freq="D")
    values = pd.Series(100.0 + 5 * np.sin(np.arange(120)), index=index)
    values.iloc[60:75] *= 0.5
    anomalies = detect_series(values, "revenue", "overall", "all", threshold=4.0, min_days=2)
    assert anomalies
    best = max(anomalies, key=lambda a: a.score)
    assert pd.Timestamp("2018-03-01") <= pd.Timestamp(best.end)
    assert best.direction == "down"


def test_detect_series_is_quiet_on_stable_series():
    index = pd.date_range("2018-01-01", periods=120, freq="D")
    values = pd.Series(np.full(120, 100.0), index=index)
    assert detect_series(values, "orders", "overall", "all", threshold=4.0) == []


def test_scan_metric_identifies_dropped_state():
    frame = _fact()
    # 60% drop in RJ for 12 days
    mask = ((frame["state"] == "RJ")
            & (frame["order_date"] >= "2018-04-01")
            & (frame["order_date"] <= "2018-04-12"))
    keep = np.random.default_rng(3).random(int(mask.sum())) > 0.6
    drop_index = frame.index[mask][~keep]
    frame = frame.drop(index=drop_index).reset_index(drop=True)

    con = open_memory_db(frame)
    ml = MetricLayer(con)
    anomalies = scan_metric(ml, "orders", "2018-04-01", "2018-04-12",
                            dimensions=["state"], threshold=4.0, min_volume=5.0)
    assert anomalies
    assert any(a.dimension == "state" and a.segment == "RJ" for a in anomalies)
    assert anomalies[0].direction == "down"
