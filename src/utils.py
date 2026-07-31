"""Shared utility helpers."""

from __future__ import annotations

import logging
import random
from pathlib import Path

import numpy as np


def configure_logging() -> None:
    """Configure human-readable application logging."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def set_random_seed(seed: int) -> None:
    """Set reproducible seeds for supported libraries."""

    random.seed(seed)
    np.random.seed(seed)


def save_dataframe(df, path: Path) -> None:
    """Persist a dataframe after ensuring the parent directory exists."""

    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
