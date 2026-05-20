"""
Wagi klas (balanced) pod PyTorch CrossEntropyLoss — dla niezbalansowanych kategorii.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch
from sklearn.utils.class_weight import compute_class_weight

logger = logging.getLogger("helpdesk.class_weights")


def compute_balanced_class_weights(
    y_encoded: np.ndarray,
    num_classes: int,
) -> torch.Tensor:
    """
    Oblicza wagi w stylu 'balanced' dla indeksów 0 .. num_classes-1.
    Klasy nieobecne w y_encoded dostają wagę 1.0 (rzadkie przy stratyfikowanym train).
    """
    y_encoded = np.asarray(y_encoded, dtype=np.int64)
    present = np.unique(y_encoded)
    partial = compute_class_weight("balanced", classes=present, y=y_encoded)
    full = np.ones(num_classes, dtype=np.float64)
    for idx, cls in enumerate(present):
        full[int(cls)] = partial[idx]
    return torch.tensor(full, dtype=torch.float32)


def save_class_weights(weights: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    as_list = [float(x) for x in weights.tolist()]
    path.write_text(
        json.dumps({"weights": as_list}, indent=2),
        encoding="utf-8",
    )
    logger.info("Zapisano wagi klas (%s klas): %s", len(as_list), path)


def load_class_weights(path: Path) -> torch.Tensor:
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        logger.error("Brak pliku wag klas: %s", path)
        raise
    data = json.loads(raw)
    weights_list: list[float] = data["weights"]
    return torch.tensor(weights_list, dtype=torch.float32)
