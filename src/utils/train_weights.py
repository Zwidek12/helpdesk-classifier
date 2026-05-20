"""
Wagi klas liczone wyłącznie na zbiorze treningowym (indeksy z manifestu podziału).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from utils.class_weights import compute_balanced_class_weights
from utils.config import Settings
from utils.label_encoding import load_label_encoder, transform_labels

logger = logging.getLogger("helpdesk.train_weights")


def compute_train_class_weights_tensor(settings: Settings, num_classes: int) -> torch.Tensor:
    manifest_path: Path = settings.dataset_split_manifest_path
    raw = manifest_path.read_text(encoding="utf-8")
    manifest = json.loads(raw)
    train_idx = np.array(manifest["train_indices"], dtype=np.int64)
    df = pd.read_csv(settings.processed_tickets_path, sep=";", encoding="utf-8")
    le = load_label_encoder(settings.label_encoder_kategoria_path)
    y = transform_labels(le, df.iloc[train_idx]["Kategoria"]).to_numpy(dtype=np.int64)
    weights = compute_balanced_class_weights(y, num_classes)
    logger.info("Wagi klas (tylko train): %s", weights.tolist())
    return weights
