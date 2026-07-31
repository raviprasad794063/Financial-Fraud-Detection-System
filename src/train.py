"""Fraud detection model training."""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.evaluate import classification_metrics, save_confusion_matrix
from src.feature_engineering import CATEGORICAL_FEATURES

LOGGER = logging.getLogger(__name__)


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build a robust preprocessing transformer for mixed-type features."""

    categorical = [column for column in CATEGORICAL_FEATURES if column in X.columns]
    numeric = [column for column in X.columns if column not in categorical]
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # pragma: no cover - older scikit-learn
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", encoder),
                    ]
                ),
                categorical,
            ),
        ]
    )


def _xgboost_classifier(random_state: int):
    """Return an XGBoost classifier when the package is installed."""

    try:
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=180,
            max_depth=4,
            learning_rate=0.06,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=random_state,
        )
    except Exception as exc:  # pragma: no cover - depends on optional package
        LOGGER.warning("XGBoost unavailable, skipping model: %s", exc)
        return None


def train_supervised_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int,
) -> dict[str, Pipeline]:
    """Train Logistic Regression, Random Forest, and optional XGBoost models."""

    preprocessor = build_preprocessor(X_train)
    estimators = {
        "Logistic Regression": LogisticRegression(max_iter=1_000, class_weight="balanced", random_state=random_state),
        "Random Forest": RandomForestClassifier(
            n_estimators=220,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        ),
    }
    xgb = _xgboost_classifier(random_state)
    if xgb is not None:
        estimators["XGBoost"] = xgb

    models = {}
    for name, estimator in estimators.items():
        model = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
        model.fit(X_train, y_train)
        models[name] = model
    return models


def train_anomaly_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int,
) -> dict[str, Pipeline]:
    """Train Isolation Forest and Local Outlier Factor novelty models."""

    preprocessor = build_preprocessor(X_train)
    contamination = float(np.clip(y_train.mean(), 0.01, 0.20))
    models = {
        "Isolation Forest": Pipeline(
            [
                ("preprocessor", preprocessor),
                ("model", IsolationForest(n_estimators=200, contamination=contamination, random_state=random_state)),
            ]
        ),
        "Local Outlier Factor": Pipeline(
            [
                ("preprocessor", preprocessor),
                ("model", LocalOutlierFactor(n_neighbors=35, novelty=True, contamination=contamination)),
            ]
        ),
    }
    for model in models.values():
        model.fit(X_train)
    return models


def predict_scores(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Return normalized fraud scores for classifiers or anomaly detectors."""

    estimator = model.named_steps["model"]
    if hasattr(estimator, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    raw = -model.decision_function(X)
    return (raw - raw.min()) / (raw.max() - raw.min() + 1e-9)


def evaluate_models(
    models: dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    figures_dir: Path,
) -> pd.DataFrame:
    """Evaluate all trained models and save confusion matrices."""

    rows = []
    for name, model in models.items():
        scores = predict_scores(model, X_test)
        y_pred = (scores >= 0.5).astype(int)
        row = {"model": name, **classification_metrics(y_test, y_pred, scores)}
        rows.append(row)
        save_confusion_matrix(y_test, y_pred, name, figures_dir)
    return pd.DataFrame(rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)


def save_models(models: dict[str, Pipeline], models_dir: Path) -> None:
    """Serialize all trained model pipelines."""

    models_dir.mkdir(parents=True, exist_ok=True)
    for name, model in models.items():
        joblib.dump(model, models_dir / f"{name.lower().replace(' ', '_')}.joblib")


def train_fraud_model(features: pd.DataFrame) -> Pipeline:
    """Backward-compatible helper returning a random forest model."""

    if "is_fraud" in features.columns:
        X = features.drop(columns=["is_fraud"])
        y = features["is_fraud"].astype(int)
    else:
        X = features
        y = ((features.get("amount", 0) > 1_000) | (features.get("country_risk", 0) == 1)).astype(int)
    return train_supervised_models(X, y, random_state=42)["Random Forest"]
