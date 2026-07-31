"""Streamlit dashboard for fraud detection and risk analytics."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

try:
    import plotly.express as px
    import streamlit as st
except Exception as exc:  # pragma: no cover - dashboard dependency guard
    raise SystemExit("Install dashboard dependencies with `pip install -r requirements.txt`.") from exc

from config import settings
from src.database import run_query


st.set_page_config(page_title="Financial Fraud Detection", page_icon="FD", layout="wide")


@st.cache_data
def load_scored_data() -> pd.DataFrame:
    path = settings.processed_data_path
    if not path.exists():
        st.error("Run `python -m src.main` first to generate outputs.")
        st.stop()
    df = pd.read_csv(path, parse_dates=["transaction_date"])
    return df


df = load_scored_data()
pages = ["Home", "EDA", "Fraud Detection", "Risk Analytics", "Model Performance", "SQL Reports"]
page = st.sidebar.radio("Page", pages)
risk_filter = st.sidebar.multiselect("Risk band", sorted(df["risk_band"].unique()), default=sorted(df["risk_band"].unique()))
country_filter = st.sidebar.multiselect("Country", sorted(df["country"].unique()), default=sorted(df["country"].unique()))
customer_search = st.sidebar.text_input("Customer search")
merchant_search = st.sidebar.text_input("Merchant search")

filtered = df[df["risk_band"].isin(risk_filter) & df["country"].isin(country_filter)]
if customer_search:
    filtered = filtered[filtered["customer_id"].astype(str).str.contains(customer_search, case=False, na=False)]
if merchant_search:
    filtered = filtered[filtered["merchant"].str.contains(merchant_search, case=False, na=False)]


def kpis(data: pd.DataFrame) -> None:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Transactions", f"{len(data):,}")
    col2.metric("Predicted Fraud", f"{int(data['fraud_prediction'].sum()):,}")
    col3.metric("Avg Risk", f"{data['risk_score'].mean():.1f}")
    col4.metric("Amount", f"${data['amount'].sum():,.0f}")


if page == "Home":
    st.title("Financial Fraud Detection & Risk Analytics")
    kpis(filtered)
    st.plotly_chart(px.histogram(filtered, x="risk_score", color="risk_band"), use_container_width=True)
    st.dataframe(filtered.sort_values("risk_score", ascending=False).head(50), use_container_width=True)

elif page == "EDA":
    st.title("Exploratory Data Analysis")
    st.plotly_chart(px.histogram(filtered, x="amount", color="is_fraud", log_x=True), use_container_width=True)
    daily = filtered.set_index("transaction_date").resample("D").agg(transactions=("transaction_id", "count"), fraud=("is_fraud", "sum")).reset_index()
    st.plotly_chart(px.line(daily, x="transaction_date", y=["transactions", "fraud"]), use_container_width=True)
    st.plotly_chart(px.box(filtered, x="risk_band", y="amount", color="risk_band", log_y=True), use_container_width=True)

elif page == "Fraud Detection":
    st.title("Fraud Detection")
    st.plotly_chart(px.scatter(filtered, x="amount", y="risk_score", color="risk_band", hover_data=["customer_id", "merchant"], log_x=True), use_container_width=True)
    st.dataframe(filtered[filtered["fraud_prediction"] == 1].sort_values("risk_score", ascending=False), use_container_width=True)

elif page == "Risk Analytics":
    st.title("Risk Analytics")
    country = filtered.groupby("country").agg(avg_risk=("risk_score", "mean"), transactions=("transaction_id", "count")).reset_index()
    merchant = filtered.groupby("merchant").agg(avg_risk=("risk_score", "mean"), transactions=("transaction_id", "count")).reset_index()
    st.plotly_chart(px.bar(country.sort_values("avg_risk", ascending=False), x="country", y="avg_risk"), use_container_width=True)
    st.plotly_chart(px.bar(merchant.sort_values("avg_risk", ascending=False).head(15), x="merchant", y="avg_risk"), use_container_width=True)

elif page == "Model Performance":
    st.title("Model Performance")
    metrics_path = settings.model_metrics_path
    if metrics_path.exists():
        metrics = pd.read_csv(metrics_path)
        st.dataframe(metrics, use_container_width=True)
        st.plotly_chart(px.bar(metrics, x="model", y=["precision", "recall", "f1", "roc_auc"], barmode="group"), use_container_width=True)
    else:
        st.warning("Model metrics have not been generated yet.")

elif page == "SQL Reports":
    st.title("SQL Reports")
    queries = {
        "Highest risk customers": "SELECT * FROM Customers ORDER BY max_risk_score DESC LIMIT 25;",
        "Monthly fraud count": "SELECT substr(transaction_date, 1, 7) AS month, SUM(fraud_prediction) AS fraud_count FROM Transactions JOIN FraudPredictions USING(transaction_id) GROUP BY month ORDER BY month;",
        "Top risky merchants": "SELECT merchant, COUNT(*) AS transactions, AVG(risk_score) AS avg_risk FROM Transactions JOIN FraudPredictions USING(transaction_id) GROUP BY merchant ORDER BY avg_risk DESC LIMIT 20;",
        "Country statistics": "SELECT country, COUNT(*) AS transactions, AVG(risk_score) AS avg_risk, SUM(fraud_prediction) AS predicted_fraud FROM Transactions JOIN FraudPredictions USING(transaction_id) GROUP BY country ORDER BY avg_risk DESC;",
    }
    selected = st.selectbox("Report", list(queries))
    if Path(settings.database_path).exists():
        st.dataframe(run_query(settings.database_path, queries[selected]), use_container_width=True)
    else:
        st.warning("SQLite database has not been generated yet.")
