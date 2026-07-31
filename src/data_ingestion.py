"""Data ingestion and synthetic transaction generation."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)


def load_transaction_data(path: str | Path) -> pd.DataFrame:
    """Load transaction data from a CSV file."""

    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Transaction data file not found: {csv_path}")
    try:
        return pd.read_csv(csv_path, parse_dates=["transaction_date"])
    except ValueError:
        return pd.read_csv(csv_path)


def generate_synthetic_transactions(
    output_path: str | Path,
    n_rows: int = 5_000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate a realistic labeled fraud dataset for portfolio demos."""

    rng = np.random.default_rng(random_state)
    output = Path(output_path)
    countries = np.array(["US", "GB", "IN", "DE", "BR", "NG", "RU", "CN", "AE", "ZA"])
    high_risk_countries = {"NG", "RU", "CN"}
    merchants = np.array(
        ["Amazon", "Walmart", "Target", "Shell", "Uber", "Airbnb", "CryptoHub", "WireFast", "BestBuy", "Starbucks"]
    )
    categories = np.array(["retail", "fuel", "travel", "food", "electronics", "money_transfer", "crypto"])
    devices = np.array(["ios", "android", "web", "atm", "pos"])

    customer_ids = rng.integers(10_000, 11_000, n_rows)
    start = pd.Timestamp("2025-01-01")
    minute_offsets = rng.integers(0, 525_600, n_rows)
    transaction_dates = start + pd.to_timedelta(minute_offsets, unit="m")
    country = rng.choice(countries, n_rows, p=[0.42, 0.12, 0.12, 0.08, 0.07, 0.06, 0.04, 0.04, 0.03, 0.02])
    merchant = rng.choice(merchants, n_rows)
    category = rng.choice(categories, n_rows, p=[0.30, 0.11, 0.10, 0.18, 0.13, 0.10, 0.08])
    device_type = rng.choice(devices, n_rows, p=[0.29, 0.31, 0.26, 0.06, 0.08])
    amount = rng.lognormal(mean=4.2, sigma=1.05, size=n_rows).round(2)
    failed_logins = rng.poisson(0.35, n_rows)
    account_age_days = rng.integers(1, 3650, n_rows)

    hour = pd.Series(transaction_dates).dt.hour.to_numpy()
    country_risk = np.isin(country, list(high_risk_countries)).astype(int)
    night = ((hour <= 5) | (hour >= 23)).astype(int)
    risky_category = np.isin(category, ["money_transfer", "crypto"]).astype(int)
    very_large_amount = (amount > np.percentile(amount, 92)).astype(int)
    new_account = (account_age_days < 45).astype(int)
    suspicious_device = np.isin(device_type, ["web", "atm"]).astype(int)

    fraud_probability = (
        0.015
        + 0.08 * country_risk
        + 0.06 * risky_category
        + 0.07 * very_large_amount
        + 0.04 * night
        + 0.05 * (failed_logins >= 3)
        + 0.06 * new_account
        + 0.03 * suspicious_device
    )
    is_fraud = rng.binomial(1, np.clip(fraud_probability, 0, 0.85), n_rows)
    amount = np.where(is_fraud == 1, amount * rng.uniform(1.2, 3.5, n_rows), amount).round(2)

    df = pd.DataFrame(
        {
            "transaction_id": np.arange(1, n_rows + 1),
            "customer_id": customer_ids,
            "transaction_date": transaction_dates,
            "amount": amount,
            "merchant": merchant,
            "category": category,
            "country": country,
            "device_type": device_type,
            "failed_login_count": failed_logins,
            "account_age_days": account_age_days,
            "is_foreign_transaction": country != "US",
            "is_fraud": is_fraud,
        }
    ).sort_values("transaction_date")

    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    LOGGER.info("Generated synthetic dataset with %s rows at %s", len(df), output)
    return df


def load_or_create_transactions(path: str | Path, random_state: int = 42) -> pd.DataFrame:
    """Load transactions, generating synthetic data when no CSV exists."""

    csv_path = Path(path)
    if csv_path.exists():
        return load_transaction_data(csv_path)
    return generate_synthetic_transactions(csv_path, random_state=random_state)


def sample_transaction_query() -> str:
    """Example SQL query to retrieve recent transactions."""

    return """
SELECT *
FROM Transactions
WHERE transaction_date >= date('now', '-3 months');
"""
