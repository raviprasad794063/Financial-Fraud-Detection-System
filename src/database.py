"""SQLite integration for fraud analytics."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd


def create_sqlite_database(scored_df: pd.DataFrame, database_path: str | Path) -> None:
    """Create Customers, Transactions, and FraudPredictions tables."""

    db_path = Path(database_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        customers = (
            scored_df.groupby("customer_id")
            .agg(
                first_seen=("transaction_date", "min"),
                last_seen=("transaction_date", "max"),
                total_spend=("amount", "sum"),
                transaction_count=("transaction_id", "count"),
                avg_risk_score=("risk_score", "mean"),
                max_risk_score=("risk_score", "max"),
                fraud_count=("fraud_prediction", "sum"),
                account_age_days=("account_age_days", "max"),
            )
            .reset_index()
        )
        transactions = scored_df[
            [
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
                "is_foreign_transaction",
                "is_fraud",
            ]
        ].copy()
        predictions = scored_df[
            ["transaction_id", "fraud_probability", "risk_score", "risk_band", "fraud_prediction"]
        ].copy()
        customers.to_sql("Customers", conn, if_exists="replace", index=False)
        transactions.to_sql("Transactions", conn, if_exists="replace", index=False)
        predictions.to_sql("FraudPredictions", conn, if_exists="replace", index=False)


def run_query(database_path: str | Path, query: str, params: tuple | None = None) -> pd.DataFrame:
    """Run a SQL query against the generated SQLite database."""

    with sqlite3.connect(database_path) as conn:
        return pd.read_sql_query(query, conn, params=params)
