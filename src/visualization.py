"""Visualization helpers for fraud and risk analytics."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs") / ".matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def _save(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def generate_eda_visualizations(df: pd.DataFrame, output_dir: str | Path) -> None:
    """Generate static and interactive EDA charts."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(7, 4))
    sns.countplot(data=df, x="is_fraud")
    plt.title("Fraud Distribution")
    _save(output / "fraud_distribution.png")

    plt.figure(figsize=(8, 4))
    sns.histplot(df["amount"], bins=50, log_scale=True)
    plt.title("Transaction Amount Distribution")
    _save(output / "transaction_amount_distribution.png")

    for column, filename, title in [
        ("country", "fraud_by_country.png", "Fraud by Country"),
        ("merchant", "fraud_by_merchant.png", "Fraud by Merchant"),
    ]:
        rates = df.groupby(column)["is_fraud"].mean().sort_values(ascending=False).head(12).reset_index()
        plt.figure(figsize=(9, 5))
        sns.barplot(data=rates, x="is_fraud", y=column)
        plt.title(title)
        plt.xlabel("Fraud Rate")
        _save(output / filename)

    daily = df.set_index("transaction_date").resample("D")["is_fraud"].sum().reset_index()
    plt.figure(figsize=(10, 4))
    sns.lineplot(data=daily, x="transaction_date", y="is_fraud")
    plt.title("Fraud Over Time")
    _save(output / "fraud_over_time.png")

    numeric = df.select_dtypes(include=["number", "bool"]).copy()
    plt.figure(figsize=(11, 8))
    sns.heatmap(numeric.corr(numeric_only=True), cmap="vlag", center=0)
    plt.title("Correlation Heatmap")
    _save(output / "correlation_heatmap.png")

    spending = df.groupby("customer_id")["amount"].sum().reset_index()
    plt.figure(figsize=(8, 4))
    sns.histplot(spending["amount"], bins=40)
    plt.title("Customer Spending Distribution")
    _save(output / "customer_spending_distribution.png")

    plt.figure(figsize=(8, 4))
    sns.histplot(df["risk_score"], bins=25)
    plt.title("Fraud Risk Score Distribution")
    _save(output / "risk_distribution.png")

    _generate_plotly_charts(df, output)


def _generate_plotly_charts(df: pd.DataFrame, output: Path) -> None:
    """Generate optional Plotly HTML charts."""

    try:
        import plotly.express as px
    except Exception:
        return

    px.histogram(df, x="risk_score", color="risk_band", title="Interactive Risk Distribution").write_html(
        output / "interactive_risk_distribution.html"
    )
    px.line(
        df.set_index("transaction_date").resample("D").agg(transactions=("transaction_id", "count"), fraud=("is_fraud", "sum")).reset_index(),
        x="transaction_date",
        y=["transactions", "fraud"],
        title="Interactive Daily Transactions and Fraud",
    ).write_html(output / "interactive_daily_trends.html")
    px.scatter(
        df,
        x="amount",
        y="risk_score",
        color="risk_band",
        hover_data=["transaction_id", "customer_id", "merchant", "country"],
        title="Interactive Amount vs Risk",
        log_x=True,
    ).write_html(output / "interactive_amount_vs_risk.html")


def plot_risk_distribution(df: pd.DataFrame, output_path: str) -> None:
    """Plot and save distribution of risk scores."""

    plt.figure(figsize=(8, 5))
    df["risk_score"].hist(bins=20, color="#3b82f6", alpha=0.85)
    plt.title("Fraud Risk Score Distribution")
    plt.xlabel("Risk Score")
    plt.ylabel("Count")
    plt.grid(axis="y", alpha=0.3)
    _save(Path(output_path))
