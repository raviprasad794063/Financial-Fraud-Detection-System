"""Model explainability helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

import os

os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs") / ".matplotlib"))


def export_feature_importance(model, X: pd.DataFrame, output_dir: str | Path) -> pd.DataFrame:
    """Export model feature importance and optional SHAP summary artifacts."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    estimator = model.named_steps["model"]
    feature_names = _feature_names(model, X)

    if hasattr(estimator, "feature_importances_"):
        importance = pd.DataFrame({"feature": feature_names, "importance": estimator.feature_importances_})
    elif hasattr(estimator, "coef_"):
        importance = pd.DataFrame({"feature": feature_names, "importance": abs(estimator.coef_[0])})
    else:
        importance = pd.DataFrame({"feature": feature_names, "importance": 0.0})

    importance = importance.sort_values("importance", ascending=False).head(40)
    importance.to_csv(output / "feature_importance.csv", index=False)
    _try_shap(model, X, output)
    return importance


def _feature_names(model, X: pd.DataFrame) -> list[str]:
    preprocessor = model.named_steps["preprocessor"]
    try:
        return list(preprocessor.get_feature_names_out())
    except Exception:
        return list(X.columns)


def _try_shap(model, X: pd.DataFrame, output: Path) -> None:
    try:
        import matplotlib
        import matplotlib.pyplot as plt
        import shap

        matplotlib.use("Agg")
        transformed = model.named_steps["preprocessor"].transform(X.head(500))
        explainer = shap.Explainer(model.named_steps["model"], transformed)
        values = explainer(transformed)
        shap.summary_plot(values, transformed, show=False, max_display=20)
        plt.tight_layout()
        plt.savefig(output / "shap_summary.png", dpi=160)
        plt.close()
    except Exception:
        (output / "shap_unavailable.txt").write_text(
            "SHAP is optional. Install shap and use a compatible estimator to generate SHAP plots.\n",
            encoding="utf-8",
        )
