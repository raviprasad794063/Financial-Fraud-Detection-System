"""Project-wide configuration for the fraud analytics pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Centralized paths and reproducibility settings."""

    random_state: int = 42
    base_dir: Path = Path(__file__).resolve().parent
    data_dir: Path = base_dir / "data"
    outputs_dir: Path = base_dir / "outputs"
    figures_dir: Path = outputs_dir / "figures"
    powerbi_dir: Path = outputs_dir / "powerbi"
    models_dir: Path = base_dir / "models"
    sql_dir: Path = base_dir / "sql"
    dashboard_dir: Path = base_dir / "dashboard"
    database_path: Path = outputs_dir / "fraud_detection.sqlite"
    raw_data_path: Path = data_dir / "sample_transactions.csv"
    processed_data_path: Path = outputs_dir / "final_scored_transactions.csv"
    model_metrics_path: Path = outputs_dir / "model_metrics.csv"


settings = Settings()


def ensure_directories() -> None:
    """Create all runtime output directories."""

    for directory in (
        settings.data_dir,
        settings.outputs_dir,
        settings.figures_dir,
        settings.powerbi_dir,
        settings.models_dir,
        settings.sql_dir,
        settings.dashboard_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)
