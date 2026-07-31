"""Feature engineering for fraud detection and risk analytics."""

from __future__ import annotations

import numpy as np
import pandas as pd

HIGH_RISK_COUNTRIES = {"ng", "ru", "cn", "ir", "kp"}
AMOUNT_LABELS = ["micro", "small", "medium", "large", "very_large"]
CATEGORICAL_FEATURES = ["merchant", "category", "country", "device_type", "amount_bucket"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create analytical and model-ready features from cleaned transactions."""

    features = df.copy().sort_values(["customer_id", "transaction_date"])
    features["transaction_hour"] = features["transaction_date"].dt.hour
    features["day_of_week"] = features["transaction_date"].dt.dayofweek
    features["is_weekend"] = features["day_of_week"].isin([5, 6]).astype(int)
    features["amount_log"] = np.log1p(features["amount"])
    features["amount_bucket"] = pd.cut(
        features["amount"],
        bins=[-0.01, 25, 100, 500, 2_000, np.inf],
        labels=AMOUNT_LABELS,
    ).astype(str)

    features["avg_spending_per_user"] = features.groupby("customer_id")["amount"].transform("mean")
    previous_txn = features.groupby("customer_id")["transaction_date"].shift(1)
    features["time_since_previous_transaction"] = (
        (features["transaction_date"] - previous_txn).dt.total_seconds().div(3600).fillna(9999).clip(upper=9999)
    )
    features["merchant_frequency"] = features.groupby("merchant")["transaction_id"].transform("count")
    features["device_frequency"] = features.groupby("device_type")["transaction_id"].transform("count")
    features["country_risk"] = features["country"].isin(HIGH_RISK_COUNTRIES).astype(int)
    features["transaction_velocity_24h"] = _rolling_transaction_count(features)
    features["amount_to_user_average"] = features["amount"] / features["avg_spending_per_user"].replace(0, np.nan)
    features["amount_to_user_average"] = features["amount_to_user_average"].replace([np.inf, -np.inf], np.nan).fillna(1)

    return features.reset_index(drop=True)


def _rolling_transaction_count(df: pd.DataFrame) -> pd.Series:
    """Count prior customer transactions within a 24-hour rolling window."""

    counts = pd.Series(index=df.index, dtype=float)
    for _, group in df.groupby("customer_id", sort=False):
        timed = group.set_index("transaction_date")["transaction_id"].rolling("24h").count()
        counts.loc[group.index] = timed.to_numpy()
    return counts.fillna(1).astype(int)


def get_model_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return feature columns appropriate for model training."""

    excluded = {"transaction_id", "transaction_date", "is_fraud", "risk_score", "risk_band"}
    return [column for column in df.columns if column not in excluded]


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split engineered transactions into X and y."""

    if "is_fraud" not in df.columns:
        raise ValueError("Training requires an 'is_fraud' target column.")
    return df[get_model_feature_columns(df)], df["is_fraud"].astype(int)
