"""Fraud risk score generation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.train import predict_scores


def risk_band(score: float) -> str:
    """Map a 0-100 risk score to a business risk band."""

    if score <= 20:
        return "Low"
    if score <= 50:
        return "Medium"
    if score <= 75:
        return "High"
    return "Critical"


def score_transactions(model, X: pd.DataFrame, base_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Generate fraud probabilities, 0-100 risk scores, and risk bands."""

    probabilities = predict_scores(model, X)
    result = base_df.copy() if base_df is not None else X.copy()
    result["fraud_probability"] = probabilities
    result["risk_score"] = np.round(probabilities * 100, 2)
    result["risk_band"] = result["risk_score"].apply(risk_band)
    result["fraud_prediction"] = (result["risk_score"] >= 50).astype(int)
    return result
