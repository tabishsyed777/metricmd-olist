import math

import pandas as pd

from metricmd.decomposition import decompose


def test_ratio_mix_only(ratio_mix_frame):
    result = decompose(ratio_mix_frame, "aov", "2018-01-29", "2018-02-11",
                       dimensions=["category"], baseline_days=28)
    assert result.total_delta == result.actual_value - result.expected_value
    # weights move from 50/50 to 20/80 with unchanged rates -> pure mix
    assert abs(result.rate_effect) < 1e-6
    assert abs(result.mix_effect - result.total_delta) < 1e-6
    assert result.total_delta < 0
    contributions = sum(s.contribution for s in result.dimensions["category"].segments)
    assert math.isclose(contributions, result.total_delta, rel_tol=1e-9, abs_tol=1e-9)


def test_ratio_rate_only():
    rows = []
    start = pd.Timestamp("2018-01-01")
    for day in range(42):
        date = start + pd.Timedelta(days=day)
        in_window = day >= 28
        for i in range(10):
            rows.append({"order_id": f"A-{day}-{i}", "order_date": date, "category": "A",
                         "order_value": 120.0 if in_window else 100.0})
            rows.append({"order_id": f"B-{day}-{i}", "order_date": date, "category": "B",
                         "order_value": 50.0})
    frame = pd.DataFrame(rows)
    frame["order_date"] = pd.to_datetime(frame["order_date"])
    result = decompose(frame, "aov", "2018-01-29", "2018-02-11", dimensions=["category"])
    assert abs(result.mix_effect) < 1e-6
    assert abs(result.rate_effect - result.total_delta) < 1e-6
    assert result.total_delta > 0


def test_additive_contributions_sum(ratio_mix_frame):
    result = decompose(ratio_mix_frame, "revenue", "2018-01-29", "2018-02-11",
                       dimensions=["category"])
    total = sum(s.contribution for s in result.dimensions["category"].segments)
    assert math.isclose(total, result.total_delta, rel_tol=1e-9, abs_tol=1e-6)


def test_shapley_sums_to_game_value(ratio_mix_frame):
    result = decompose(ratio_mix_frame, "aov", "2018-01-29", "2018-02-11",
                       dimensions=["category", "state"])
    assert result.shapley
    assert all(v >= 0 for v in result.shapley.values())
    assert abs(sum(result.shapley.values())) > 0
    assert abs(sum(a.shapley_share for a in result.dimensions.values()) - 1.0) < 1e-9


def test_late_rate_decomposition():
    rows = []
    start = pd.Timestamp("2018-01-01")
    for day in range(42):
        date = start + pd.Timedelta(days=day)
        in_window = day >= 28
        for i in range(20):
            late = (i < (8 if in_window and day % 2 == 0 else 2))
            rows.append({"order_id": f"S-{day}-{i}", "order_date": date, "state": "SP",
                         "order_value": 100.0, "delivered": True, "late": late})
        for i in range(20):
            rows.append({"order_id": f"R-{day}-{i}", "order_date": date, "state": "RJ",
                         "order_value": 100.0, "delivered": True, "late": i < 2})
    frame = pd.DataFrame(rows)
    frame["order_date"] = pd.to_datetime(frame["order_date"])
    result = decompose(frame, "late_delivery_rate", "2018-01-29", "2018-02-11",
                       dimensions=["state"])
    assert result.total_delta > 0
    assert math.isclose(result.rate_effect + result.mix_effect, result.total_delta,
                        rel_tol=1e-9, abs_tol=1e-9)
