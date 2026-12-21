"""Shared test fixtures."""

import sys
from pathlib import Path

import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def make_frame(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    frame["order_date"] = pd.to_datetime(frame["order_date"])
    for column, default in (
        ("state", "SP"),
        ("category", "A"),
        ("payment_type", "credit_card"),
        ("delivered", True),
        ("late", False),
        ("freight", 0.0),
        ("price", 0.0),
        ("delivered_date", None),
        ("estimated_date", None),
    ):
        if column not in frame:
            frame[column] = default
    frame["order_value"] = frame["order_value"].astype(float)
    return frame


@pytest.fixture
def ratio_mix_frame() -> pd.DataFrame:
    rows = []
    start = pd.Timestamp("2018-01-01")
    for day in range(42):
        date = start + pd.Timedelta(days=day)
        in_window = day >= 28
        a_count = 4 if in_window else 10
        b_count = 16 if in_window else 10
        for i in range(a_count):
            rows.append({"order_id": f"A-{day}-{i}", "order_date": date, "category": "A",
                         "order_value": 100.0})
        for i in range(b_count):
            rows.append({"order_id": f"B-{day}-{i}", "order_date": date, "category": "B",
                         "order_value": 50.0})
    return make_frame(rows)
