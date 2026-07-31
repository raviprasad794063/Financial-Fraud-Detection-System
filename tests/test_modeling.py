import pandas as pd

from src.feature_engineering import engineer_features, split_features_target
from src.preprocessing import preprocess_transactions
from src.risk_score import score_transactions
from src.train import train_supervised_models


def _sample_df():
    return pd.DataFrame(
        {
            "transaction_id": range(1, 9),
            "customer_id": ["1001", "1001", "1002", "1002", "1003", "1003", "1004", "1004"],
            "transaction_date": pd.date_range("2026-05-01", periods=8, freq="h"),
            "amount": [12, 4_500, 70, 8_000, 45, 65, 200, 9_500],
            "merchant": ["a", "wirefast", "b", "cryptohub", "c", "c", "d", "wirefast"],
            "category": ["food", "money_transfer", "retail", "crypto", "food", "food", "retail", "money_transfer"],
            "country": ["us", "ng", "us", "ru", "in", "us", "gb", "cn"],
            "device_type": ["ios", "web", "android", "web", "pos", "ios", "android", "atm"],
            "failed_login_count": [0, 4, 0, 3, 0, 0, 1, 5],
            "account_age_days": [500, 10, 900, 2, 300, 301, 80, 5],
            "is_fraud": [0, 1, 0, 1, 0, 0, 0, 1],
        }
    )


def test_preprocess_and_engineer_features():
    clean = preprocess_transactions(_sample_df())
    engineered = engineer_features(clean)

    assert "transaction_hour" in engineered.columns
    assert "time_since_previous_transaction" in engineered.columns
    assert "transaction_velocity_24h" in engineered.columns
    assert engineered["amount"].min() >= 0


def test_train_and_score_transactions():
    engineered = engineer_features(preprocess_transactions(_sample_df()))
    X, y = split_features_target(engineered)
    model = train_supervised_models(X, y, random_state=42)["Random Forest"]
    scored = score_transactions(model, X, engineered)

    assert "risk_score" in scored.columns
    assert scored["risk_score"].between(0, 100).all()
