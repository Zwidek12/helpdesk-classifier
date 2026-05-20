"""
Stratyfikowany podział indeksów: train / validation / test (np. 80% / 10% / 10%).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

logger = logging.getLogger("helpdesk.data_split")


def stratified_train_val_test_indices(
    y: np.ndarray,
    random_state: int,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        msg = "Suma train_ratio + val_ratio + test_ratio musi wynosić 1.0"
        raise ValueError(msg)
    n = len(y)
    indices = np.arange(n, dtype=np.int64)
    tr_val_idx, test_idx = train_test_split(
        indices,
        test_size=test_ratio,
        stratify=y,
        random_state=random_state,
    )
    y_tr_val = y[tr_val_idx]
    val_fraction_of_tr_val = val_ratio / (train_ratio + val_ratio)
    train_idx, val_idx = train_test_split(
        tr_val_idx,
        test_size=val_fraction_of_tr_val,
        stratify=y_tr_val,
        random_state=random_state,
    )
    return train_idx, val_idx, test_idx


def save_split_manifest(
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    path: Path,
) -> None:
    payload = {
        "train_indices": train_idx.tolist(),
        "val_indices": val_idx.tolist(),
        "test_indices": test_idx.tolist(),
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_test": int(len(test_idx)),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Zapisano manifest podziału zbiorów: %s", path)
