"""
Wczytanie surowego CSV, połączenie Temat+Opis, czyszczenie, anonimizacja, zapis do processed.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from utils.anonymization import anonymize_text
from utils.config import get_settings
from utils.text_cleaning import clean_text

logger = logging.getLogger("helpdesk.ingest")

REQUIRED_COLUMNS: tuple[str, ...] = ("Temat", "Opis", "Kategoria", "Priorytet")


def load_raw_csv(path: Path) -> pd.DataFrame:
    """Wczytuje CSV z separatorem `;` i kodowaniem UTF-8."""
    try:
        df = pd.read_csv(path, sep=";", encoding="utf-8")
    except UnicodeDecodeError:
        logger.exception("Błąd kodowania przy wczytywaniu %s", path)
        raise
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        msg = f"Brak wymaganych kolumn: {missing}"
        raise ValueError(msg)
    return df


def combine_subject_body(df: pd.DataFrame) -> pd.DataFrame:
    """Łączy kolumny Temat i Opis w jeden tekst (przed czyszczeniem)."""
    out = df.copy()
    temat = out["Temat"].fillna("").astype(str).str.strip()
    opis = out["Opis"].fillna("").astype(str).str.strip()
    out["text_combined"] = (temat + " " + opis).str.strip()
    return out


def build_processed_text(text_combined: str) -> str:
    cleaned = clean_text(text_combined)
    return anonymize_text(cleaned)


def process_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Dodaje kolumnę `text` — oczyszczony i zanonimizowany tekst zgłoszenia."""
    combined = combine_subject_body(df)
    texts = [build_processed_text(str(raw)) for raw in combined["text_combined"].astype(str)]
    result = pd.DataFrame(
        {
            "text": texts,
            "Kategoria": combined["Kategoria"],
            "Priorytet": combined["Priorytet"],
        }
    )
    return result


def save_processed(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep=";", index=False, encoding="utf-8")
    logger.info("Zapisano przetworzone dane: %s (wierszy: %s)", path, len(df))


def run_ingestion(
    raw_path: Path | None = None,
    output_path: Path | None = None,
) -> Path:
    """
    Pełny potok: raw CSV → processed CSV.
    Zwraca ścieżkę pliku wyjściowego.
    """
    settings = get_settings()
    source = raw_path or settings.raw_tickets_path
    target = output_path or settings.processed_tickets_path

    try:
        if not source.is_file():
            raise FileNotFoundError(str(source))
        raw_df = load_raw_csv(source)
        processed = process_dataframe(raw_df)
        save_processed(processed, target)
    except FileNotFoundError:
        logger.error("Nie znaleziono pliku źródłowego: %s", source)
        raise
    except Exception:
        logger.exception("Ingestion nie powiodła się")
        raise
    return target


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    out = run_ingestion()
    print(f"OK: zapisano {out}")
