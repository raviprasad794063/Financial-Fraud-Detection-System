"""Backward-compatible feature API."""

from __future__ import annotations

import pandas as pd

from src.feature_engineering import engineer_features, get_model_feature_columns


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create model features using the newer feature engineering module."""

    engineered = engineer_features(df)
    return engineered[get_model_feature_columns(engineered)]
