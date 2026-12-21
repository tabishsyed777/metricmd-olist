"""Olist data acquisition and the warehouse fact table.

The raw data is the public Brazilian e-commerce dataset from Olist.  The fact
table is one row per order with the dimensions used by the metric layer
(customer state, dominant product category, dominant payment type) and the
delivery facts needed for the late-delivery KPI.

If the raw CSV files are absent, the loader downloads the public Kaggle
archive (no credentials are required for this dataset endpoint) and extracts
only the files used here.
"""

from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

import duckdb
import pandas as pd

from .config import BASE_DUCKDB, BASE_PARQUET, RAW_DIR, ensure_dirs

KAGGLE_URL = "https://www.kaggle.com/api/v1/datasets/download/olistbr/brazilian-ecommerce"

RAW_FILES = {
    "customers": "olist_customers_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "products": "olist_products_dataset.csv",
    "translation": "product_category_name_translation.csv",
}

DATE_START = "2017-01-01"
DATE_END = "2018-08-31"


def _download_archive(dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading Olist archive -> {dest}")
    with urllib.request.urlopen(KAGGLE_URL, timeout=120) as response:
        payload = response.read()
    dest.write_bytes(payload)


def ensure_raw(raw_dir: Path = RAW_DIR) -> Path:
    """Make sure the CSVs used by the pipeline exist. Returns the raw dir."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    missing = [name for name in RAW_FILES.values() if not (raw_dir / name).exists()]
    if not missing:
        return raw_dir
    archive = raw_dir / "olist.zip"
    if not archive.exists():
        _download_archive(archive)
    with zipfile.ZipFile(archive) as zf:
        available = set(zf.namelist())
        for name in missing:
            if name in available:
                zf.extract(name, raw_dir)
    still_missing = [name for name in RAW_FILES.values() if not (raw_dir / name).exists()]
    if still_missing:
        raise FileNotFoundError(f"missing Olist raw files: {still_missing}")
    return raw_dir


def build_fact(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Join the Olist entities into one order-level fact table."""
    raw_dir = ensure_raw(raw_dir)
    p = {key: str(raw_dir / name) for key, name in RAW_FILES.items()}
    con = duckdb.connect()
    try:
        query = f"""
        WITH items AS (
            SELECT
                i.order_id,
                SUM(i.price)                       AS price,
                SUM(i.freight_value)               AS freight,
                arg_max(coalesce(t.product_category_name_english,
                                 p.product_category_name, 'unknown'), i.price) AS category
            FROM read_csv_auto('{p["items"]}') i
            JOIN read_csv_auto('{p["products"]}') p USING (product_id)
            LEFT JOIN read_csv_auto('{p["translation"]}') t
                   ON p.product_category_name = t.product_category_name
            GROUP BY i.order_id
        ),
        payments AS (
            SELECT order_id, arg_max(payment_type, payment_value) AS payment_type
            FROM read_csv_auto('{p["payments"]}')
            GROUP BY order_id
        ),
        customers AS (
            SELECT customer_id, customer_state AS state
            FROM read_csv_auto('{p["customers"]}')
        ),
        orders AS (
            SELECT
                o.order_id,
                CAST(o.order_purchase_timestamp AS DATE)     AS order_date,
                o.order_delivered_customer_date               AS delivered_ts,
                o.order_estimated_delivery_date               AS estimated_ts,
                o.order_status,
                c.state
            FROM read_csv_auto('{p["orders"]}') o
            JOIN customers c USING (customer_id)
        )
        SELECT
            o.order_id,
            o.order_date,
            coalesce(o.state, 'unknown')                     AS state,
            coalesce(i.category, 'unknown')                  AS category,
            coalesce(pay.payment_type, 'not_defined')        AS payment_type,
            coalesce(i.price, 0.0)                           AS price,
            coalesce(i.freight, 0.0)                         AS freight,
            coalesce(i.price, 0.0) + coalesce(i.freight, 0.0) AS order_value,
            CAST(o.delivered_ts AS DATE)                     AS delivered_date,
            CAST(o.estimated_ts AS DATE)                     AS estimated_date,
            (o.delivered_ts IS NOT NULL)                     AS delivered,
            (o.delivered_ts IS NOT NULL AND o.delivered_ts > o.estimated_ts) AS late
        FROM orders o
        JOIN items i USING (order_id)
        LEFT JOIN payments pay USING (order_id)
        WHERE o.order_date BETWEEN DATE '{DATE_START}' AND DATE '{DATE_END}'
        """
        df = con.execute(query).df()
    finally:
        con.close()

    df["order_date"] = pd.to_datetime(df["order_date"]).dt.date
    df["delivered_date"] = pd.to_datetime(df["delivered_date"]).dt.date
    df["estimated_date"] = pd.to_datetime(df["estimated_date"]).dt.date
    df["delivered"] = df["delivered"].fillna(False).astype(bool)
    df["late"] = df["late"].fillna(False).astype(bool)
    df = df.sort_values(["order_date", "order_id"]).reset_index(drop=True)
    return df


def build_base(force: bool = False) -> Path:
    """Materialise the base warehouse (DuckDB + Parquet)."""
    ensure_dirs()
    if BASE_DUCKDB.exists() and BASE_PARQUET.exists() and not force:
        return BASE_DUCKDB
    df = build_fact()
    if BASE_DUCKDB.exists():
        BASE_DUCKDB.unlink()
    con = duckdb.connect(str(BASE_DUCKDB))
    try:
        con.register("orders_df", df)
        con.execute("CREATE TABLE fact_orders AS SELECT * FROM orders_df")
        con.execute("CREATE INDEX idx_orders_date ON fact_orders(order_date)")
        con.execute(f"COPY fact_orders TO '{BASE_PARQUET}' (FORMAT PARQUET)")
    finally:
        con.close()
    print(f"base warehouse: {len(df):,} orders -> {BASE_DUCKDB}")
    return BASE_DUCKDB


def load_base() -> pd.DataFrame:
    """Load the order fact as a pandas frame (building it if necessary)."""
    if not BASE_DUCKDB.exists():
        build_base()
    con = duckdb.connect(str(BASE_DUCKDB), read_only=True)
    try:
        return con.execute("SELECT * FROM fact_orders ORDER BY order_date, order_id").df()
    finally:
        con.close()


def base_summary() -> dict:
    df = load_base()
    return {
        "rows": len(df),
        "orders": int(df["order_id"].nunique()),
        "start": str(df["order_date"].min()),
        "end": str(df["order_date"].max()),
        "states": int(df["state"].nunique()),
        "categories": int(df["category"].nunique()),
        "payment_types": int(df["payment_type"].nunique()),
    }


if __name__ == "__main__":
    build_base(force=True)
    print(base_summary())
