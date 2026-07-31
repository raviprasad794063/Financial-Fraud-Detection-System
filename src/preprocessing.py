"""Preprocessing and cleansing functions for fraud analytics."""

from __future__ import annotations

import logging

import pandas as pd

LOGGER = logging.getLogger(__name__)


REQUIRED_COLUMNS = {
    "transaction_id",
    "customer_id",
    "transaction_date",
    "amount",
    "merchant",
    "category",
    "country",
    "device_type",
    "failed_login_count",
    "account_age_days",
}


def _coerce_bool(series: pd.Series) -> pd.Series:
    """Convert common boolean representations to booleans."""

    if series.dtype == bool:
        return series
    return series.astype(str).str.lower().isin(["true", "1", "yes", "y"])


def preprocess_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Clean missing values, remove duplicates, and standardize transaction fields."""

    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required transaction columns: {sorted(missing)}")

    clean = df.copy()
    before = len(clean)
    clean = clean.drop_duplicates(subset=["transaction_id"])
    LOGGER.info("Removed %s duplicate transactions", before - len(clean))

    clean["transaction_date"] = pd.to_datetime(clean["transaction_date"], errors="coerce")
    clean = clean.dropna(subset=["transaction_date"])
    clean["amount"] = pd.to_numeric(clean["amount"], errors="coerce")
    clean["amount"] = clean["amount"].fillna(clean["amount"].median()).clip(lower=0)

    for column, default in {
        "merchant": "unknown",
        "category": "other",
        "country": "unknown",
        "device_type": "unknown",
    }.items():
        clean[column] = clean[column].fillna(default).astype(str).str.strip().str.lower()

    clean["customer_id"] = clean["customer_id"].fillna("unknown").astype(str)
    clean["failed_login_count"] = pd.to_numeric(clean["failed_login_count"], errors="coerce").fillna(0).clip(lower=0)
    clean["account_age_days"] = pd.to_numeric(clean["account_age_days"], errors="coerce").fillna(0).clip(lower=0)

    if "is_foreign_transaction" in clean.columns:
        clean["is_foreign_transaction"] = _coerce_bool(clean["is_foreign_transaction"])
    else:
        clean["is_foreign_transaction"] = clean["country"].ne("us")

    if "is_fraud" in clean.columns:
        clean["is_fraud"] = pd.to_numeric(clean["is_fraud"], errors="coerce").fillna(0).astype(int)

    return clean.sort_values(["customer_id", "transaction_date"]).reset_index(drop=True)
