import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .config import FIGURES_DIR, METRICS_DIR, MODELS_DIR, NOTEBOOKS_DIR, SUBMISSIONS_DIR


def ensure_directories() -> None:
    for path in [FIGURES_DIR, METRICS_DIR, MODELS_DIR, SUBMISSIONS_DIR, NOTEBOOKS_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def get_logger(name: str) -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger(name)


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def make_json_safe(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): make_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [make_json_safe(v) for v in value]
    return value


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(make_json_safe(payload), file, indent=2, ensure_ascii=False)
