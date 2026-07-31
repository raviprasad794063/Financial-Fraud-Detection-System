"""Prediction entrypoints for saved fraud models."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from src.risk_score import score_transactions


def load_model(model_path: str | Path):
    """Load a serialized model pipeline."""

    return joblib.load(model_path)


def predict_fraud_risk(model_path: str | Path, X: pd.DataFrame, base_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Load a model and score incoming transactions."""

    model = load_model(model_path)
    return score_transactions(model, X, base_df=base_df)
