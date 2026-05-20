"""
Mapowanie etykiet tekstowych na indeksy (sklearn LabelEncoder) z zapisem / odczytem JSON.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger("helpdesk.labels")


def fit_label_encoder(values: pd.Series) -> LabelEncoder:
    le = LabelEncoder()
    le.fit(values.astype(str))
    return le


def save_label_encoder(le: LabelEncoder, path: Path) -> None:
    payload = {"classes": [str(c) for c in le.classes_]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Zapisano LabelEncoder (%s klas): %s", len(le.classes_), path)


def load_label_encoder(path: Path) -> LabelEncoder:
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        logger.error("Brak pliku LabelEncoder: %s", path)
        raise
    data = json.loads(raw)
    classes: list[str] = data["classes"]
    le = LabelEncoder()
    le.fit(classes)
    return le


def transform_labels(le: LabelEncoder, values: pd.Series) -> pd.Series:
    return pd.Series(le.transform(values.astype(str)), index=values.index, dtype="int64")
