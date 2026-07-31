"""Model evaluation utilities."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs") / ".matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(y_true, y_pred, y_score) -> dict[str, float]:
    """Calculate standard fraud detection metrics."""

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score) if len(set(y_true)) > 1 else 0.0,
    }


def save_confusion_matrix(y_true, y_pred, model_name: str, output_dir: Path) -> None:
    """Save a confusion matrix image for a model."""

    output_dir.mkdir(parents=True, exist_ok=True)
    matrix = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title(f"{model_name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(output_dir / f"confusion_matrix_{model_name.lower().replace(' ', '_')}.png", dpi=160)
    plt.close()


def metrics_to_frame(metrics: list[dict[str, float | str]]) -> pd.DataFrame:
    """Return a sorted metrics dataframe."""

    return pd.DataFrame(metrics).sort_values("roc_auc", ascending=False).reset_index(drop=True)
