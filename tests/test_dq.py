import pandas as pd

from metricmd.dq import VERDICT_DATA, VERDICT_REAL, VERDICT_UNCERTAIN, triage


def _frame(days: int = 60, start: str = "2018-01-01") -> pd.DataFrame:
    rows = []
    date = pd.Timestamp(start)
    for day in range(days):
        for state, count in (("SP", 20), ("RJ", 8), ("MG", 6)):
            for i in range(count):
                rows.append({
                    "order_id": f"{state}-{day}-{i}",
                    "order_date": date + pd.Timedelta(days=day),
                    "state": state,
                    "category": "A" if i % 2 else "B",
                    "payment_type": "credit_card" if i % 4 else "voucher",
                    "price": 100.0,
                    "freight": 5.0,
                    "order_value": 105.0,
                    "delivered_date": date,
                    "estimated_date": date,
                    "delivered": True,
                    "late": False,
                })
    frame = pd.DataFrame(rows)
    frame["order_date"] = pd.to_datetime(frame["order_date"])
    return frame


WINDOW = ("2018-02-15", "2018-02-24")


def test_clean_window_is_real_change():
    result = triage(_frame(), *WINDOW)
    assert result.verdict == VERDICT_REAL
    assert result.confidence >= 0.8


def test_global_outage_is_data_issue():
    frame = _frame()
    mask = (frame["order_date"] >= "2018-02-18") & (frame["order_date"] <= "2018-02-19")
    result = triage(frame.loc[~mask], *WINDOW)
    assert result.verdict == VERDICT_DATA
    names = {c.name for c in result.critical()}
    assert "date_coverage" in names


def test_segment_outage_is_data_issue():
    frame = _frame()
    mask = ((frame["payment_type"] == "voucher")
            & (frame["order_date"] >= "2018-02-15")
            & (frame["order_date"] <= "2018-02-24"))
    result = triage(frame.loc[~mask], *WINDOW)
    assert result.verdict == VERDICT_DATA
    assert "payment_type" in result.missing_dimensions


def test_moderate_row_drop_is_uncertain():
    frame = _frame()
    rng_mask = (frame["order_date"] >= "2018-02-15") & (frame["order_date"] <= "2018-02-24")
    subset = frame.loc[rng_mask].sample(frac=0.72, random_state=1)
    result = triage(pd.concat([frame.loc[~rng_mask], subset]), *WINDOW)
    assert result.verdict == VERDICT_UNCERTAIN


def test_duplicate_keys_are_flagged():
    frame = _frame()
    window_rows = frame.loc[frame["order_date"] >= "2018-02-15"].head(30)
    frame = pd.concat([frame, window_rows], ignore_index=True)
    result = triage(frame, *WINDOW)
    assert result.verdict == VERDICT_DATA
    assert any(c.name == "duplicate_order_keys" and c.status == "critical" for c in result.checks)
