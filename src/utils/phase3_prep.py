"""
Faza 3: EDA, LabelEncoder (Kategoria, Priorytet), wagi klas dla Kategoria → artefakty w data/processed/.
"""

from __future__ import annotations

import logging

from utils.class_weights import (
    compute_balanced_class_weights,
    save_class_weights,
)
from utils.config import get_settings
from utils.eda import (
    build_eda_summary,
    load_processed_tickets,
    save_eda_summary,
)
from utils.label_encoding import (
    fit_label_encoder,
    save_label_encoder,
    transform_labels,
)

logger = logging.getLogger("helpdesk.phase3")


def run_phase3() -> None:
    """
    Wczytuje tickets_clean.csv, zapisuje eda_summary.json, encodery etykiet i class_weights_kategoria.json.
    """
    settings = get_settings()
    processed_path = settings.processed_tickets_path

    try:
        df = load_processed_tickets(processed_path)
        summary = build_eda_summary(df)
        save_eda_summary(summary, settings.eda_summary_path)

        le_kat = fit_label_encoder(df["Kategoria"])
        save_label_encoder(le_kat, settings.label_encoder_kategoria_path)

        le_pri = fit_label_encoder(df["Priorytet"])
        save_label_encoder(le_pri, settings.label_encoder_priorytet_path)

        y_kat = transform_labels(le_kat, df["Kategoria"]).to_numpy()
        n_classes = len(le_kat.classes_)
        weights = compute_balanced_class_weights(y_kat, n_classes)
        save_class_weights(weights, settings.class_weights_kategoria_path)
    except Exception:
        logger.exception("Faza 3 (EDA / etykiety / wagi) nie powiodła się")
        raise


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    run_phase3()
    print("OK: Faza 3 zakonczona - artefakty: data/processed/")
