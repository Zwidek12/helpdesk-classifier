"""
Analiza eksploracyjna (EDA): rozkład klas dla kategorii i priorytetu.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger("helpdesk.eda")

REQUIRED_PROCESSED_COLUMNS: tuple[str, ...] = ("text", "Kategoria", "Priorytet")


def load_processed_tickets(path: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, sep=";", encoding="utf-8")
    except FileNotFoundError:
        logger.error("Brak pliku processed: %s", path)
        raise
    missing = [c for c in REQUIRED_PROCESSED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Brak kolumn w pliku processed: {missing}")
    return df


def _counts_and_percent(series: pd.Series) -> dict[str, dict[str, float]]:
    counts = series.value_counts(dropna=False)
    total = int(counts.sum()) or 1
    percent = {str(k): round(100.0 * float(v) / total, 2) for k, v in counts.items()}
    counts_dict = {str(k): int(v) for k, v in counts.items()}
    return {"counts": counts_dict, "percent": percent}


def build_eda_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Zwraca słownik z liczebnością i % dla Kategoria i Priorytet."""
    return {
        "n_rows": int(len(df)),
        "kategoria": _counts_and_percent(df["Kategoria"]),
        "priorytet": _counts_and_percent(df["Priorytet"]),
    }


def save_eda_summary(summary: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Zapisano raport EDA: %s", path)
