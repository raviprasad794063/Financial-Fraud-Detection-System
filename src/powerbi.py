"""Power BI dataset exports."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def export_powerbi_datasets(df: pd.DataFrame, output_dir: str | Path) -> None:
    """Create dashboard-friendly CSV tables for Power BI."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    data = df.copy()
    data["date"] = data["transaction_date"].dt.date
    data["month"] = data["transaction_date"].dt.to_period("M").astype(str)

    fraud_summary = pd.DataFrame(
        {
            "total_transactions": [len(data)],
            "fraud_predictions": [int(data["fraud_prediction"].sum())],
            "confirmed_fraud": [int(data.get("is_fraud", pd.Series(dtype=int)).sum())],
            "total_amount": [data["amount"].sum()],
            "average_risk_score": [data["risk_score"].mean()],
        }
    )
    country_risk = _risk_group(data, "country")
    merchant_risk = _risk_group(data, "merchant")
    daily_transactions = data.groupby("date").agg(
        transactions=("transaction_id", "count"),
        fraud_predictions=("fraud_prediction", "sum"),
        amount=("amount", "sum"),
        average_risk=("risk_score", "mean"),
    ).reset_index()
    monthly_trends = data.groupby("month").agg(
        transactions=("transaction_id", "count"),
        fraud_predictions=("fraud_prediction", "sum"),
        amount=("amount", "sum"),
        average_risk=("risk_score", "mean"),
    ).reset_index()
    customer_risk = data.groupby("customer_id").agg(
        transactions=("transaction_id", "count"),
        total_spend=("amount", "sum"),
        average_risk=("risk_score", "mean"),
        max_risk=("risk_score", "max"),
        fraud_predictions=("fraud_prediction", "sum"),
    ).reset_index()

    tables = {
        "fraud_summary.csv": fraud_summary,
        "country_risk.csv": country_risk,
        "merchant_risk.csv": merchant_risk,
        "daily_transactions.csv": daily_transactions,
        "monthly_trends.csv": monthly_trends,
        "customer_risk.csv": customer_risk,
    }
    for filename, table in tables.items():
        table.to_csv(output / filename, index=False)


def _risk_group(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Aggregate risk metrics by a dimension."""

    return df.groupby(column).agg(
        transactions=("transaction_id", "count"),
        fraud_predictions=("fraud_prediction", "sum"),
        confirmed_fraud=("is_fraud", "sum"),
        total_amount=("amount", "sum"),
        average_risk=("risk_score", "mean"),
        max_risk=("risk_score", "max"),
    ).reset_index().sort_values("average_risk", ascending=False)
