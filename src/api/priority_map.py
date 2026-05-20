"""Domyślny priorytet wg kategorii — moda z historycznych danych (processed CSV)."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from utils.config import Settings

logger = logging.getLogger("helpdesk.priority_map")


def load_category_priority_map(settings: Settings) -> dict[str, str]:
    path: Path = settings.processed_tickets_path
    try:
        df = pd.read_csv(path, sep=";", encoding="utf-8")
    except FileNotFoundError:
        logger.warning("Brak %s — priorytet domyślnie Średni", path)
        return {}
    if "Kategoria" not in df.columns or "Priorytet" not in df.columns:
        logger.warning("Brak kolumn Kategoria/Priorytet w CSV")
        return {}
    result: dict[str, str] = {}
    for cat in df["Kategoria"].dropna().unique():
        sub = df.loc[df["Kategoria"] == cat, "Priorytet"].dropna()
        if sub.empty:
            continue
        mode = sub.mode()
        result[str(cat)] = str(mode.iloc[0]) if len(mode) > 0 else "Średni"
    return result
