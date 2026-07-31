"""Main pipeline entrypoint for fraud detection and risk scoring."""

from __future__ import annotations

import logging

from sklearn.model_selection import train_test_split

from config import ensure_directories, settings
from src.data_ingestion import load_or_create_transactions
from src.database import create_sqlite_database
from src.explainability import export_feature_importance
from src.feature_engineering import engineer_features, split_features_target
from src.powerbi import export_powerbi_datasets
from src.preprocessing import preprocess_transactions
from src.risk_score import score_transactions
from src.train import evaluate_models, save_models, train_anomaly_models, train_supervised_models
from src.utils import configure_logging, save_dataframe, set_random_seed
from src.visualization import generate_eda_visualizations

LOGGER = logging.getLogger(__name__)


def main() -> None:
    """Run the full fraud detection and risk analytics workflow."""

    configure_logging()
    ensure_directories()
    set_random_seed(settings.random_state)

    LOGGER.info("Loading or creating transaction data")
    raw = load_or_create_transactions(settings.raw_data_path, random_state=settings.random_state)

    LOGGER.info("Preprocessing transactions")
    clean = preprocess_transactions(raw)

    LOGGER.info("Engineering features")
    engineered = engineer_features(clean)
    X, y = split_features_target(engineered)

    stratify = y if y.nunique() > 1 and y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=settings.random_state,
        stratify=stratify,
    )

    LOGGER.info("Training fraud detection models")
    models = {}
    models.update(train_supervised_models(X_train, y_train, settings.random_state))
    models.update(train_anomaly_models(X_train, y_train, settings.random_state))

    LOGGER.info("Evaluating models")
    metrics = evaluate_models(models, X_test, y_test, settings.figures_dir)
    save_dataframe(metrics, settings.model_metrics_path)

    best_name = metrics.iloc[0]["model"]
    best_model = models[best_name]
    LOGGER.info("Best model: %s", best_name)
    save_models(models, settings.models_dir)

    LOGGER.info("Scoring final dataset")
    scored = score_transactions(best_model, X, base_df=engineered)
    save_dataframe(scored, settings.processed_data_path)

    LOGGER.info("Creating visual analytics")
    generate_eda_visualizations(scored, settings.figures_dir)
    export_feature_importance(best_model, X, settings.outputs_dir)

    LOGGER.info("Creating SQLite database and Power BI datasets")
    create_sqlite_database(scored, settings.database_path)
    export_powerbi_datasets(scored, settings.powerbi_dir)

    LOGGER.info("Pipeline complete. Final dataset: %s", settings.processed_data_path)


if __name__ == "__main__":
    main()
