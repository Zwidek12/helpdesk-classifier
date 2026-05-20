"""
Budowa zbiorów train/val/test: wczytanie CSV, LabelEncoder, tokenizer HF, TicketClassificationDataset.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from models.data_split import save_split_manifest, stratified_train_val_test_indices
from models.ticket_dataset import TicketClassificationDataset
from utils.config import Settings, get_settings
from utils.label_encoding import load_label_encoder, transform_labels

logger = logging.getLogger("helpdesk.prepare_datasets")


@dataclass(frozen=True)
class TicketDataBundle:
    train: TicketClassificationDataset
    val: TicketClassificationDataset
    test: TicketClassificationDataset
    tokenizer: PreTrainedTokenizerBase
    num_labels: int


def load_processed_classification_frame(settings: Settings) -> pd.DataFrame:
    path = settings.processed_tickets_path
    try:
        df = pd.read_csv(path, sep=";", encoding="utf-8")
    except FileNotFoundError:
        logger.error("Brak pliku processed: %s", path)
        raise
    required = ("text", "Kategoria")
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Brak kolumn: {missing}")
    return df.reset_index(drop=True)


def build_ticket_data_bundle(
    settings: Settings | None = None,
    tokenizer: PreTrainedTokenizerBase | None = None,
) -> TicketDataBundle:
    """
    Ładuje dane, dzieli 80/10/10 (stratyfikacja po Kategoria), tokenizuje allegro/herbert (lub model z .env).
    Zapisuje manifest indeksów (reprodukowalność).
    """
    cfg = settings or get_settings()
    df = load_processed_classification_frame(cfg)
    le = load_label_encoder(cfg.label_encoder_kategoria_path)
    y = transform_labels(le, df["Kategoria"]).to_numpy(dtype=np.int64)

    train_idx, val_idx, test_idx = stratified_train_val_test_indices(
        y,
        random_state=cfg.data_random_seed,
        train_ratio=cfg.train_split_ratio,
        val_ratio=cfg.val_split_ratio,
        test_ratio=cfg.test_split_ratio,
    )
    save_split_manifest(
        train_idx,
        val_idx,
        test_idx,
        cfg.dataset_split_manifest_path,
    )

    tok = tokenizer
    if tok is None:
        try:
            tok = AutoTokenizer.from_pretrained(
                cfg.hf_pretrained_model,
                use_fast=True,
            )
        except Exception:
            logger.exception("Nie udało się załadować tokenizera: %s", cfg.hf_pretrained_model)
            raise

    texts = df["text"].astype(str).tolist()

    def subset(indices: np.ndarray) -> tuple[list[str], list[int]]:
        idx_list = indices.tolist()
        t = [texts[i] for i in idx_list]
        lab = [int(y[i]) for i in idx_list]
        return t, lab

    tr_t, tr_y = subset(train_idx)
    va_t, va_y = subset(val_idx)
    te_t, te_y = subset(test_idx)

    max_len = cfg.max_seq_length
    train_ds = TicketClassificationDataset(tr_t, tr_y, tok, max_length=max_len)
    val_ds = TicketClassificationDataset(va_t, va_y, tok, max_length=max_len)
    test_ds = TicketClassificationDataset(te_t, te_y, tok, max_length=max_len)
    num_labels = len(le.classes_)

    logger.info(
        "Zbiory: train=%s, val=%s, test=%s, num_labels=%s, model=%s",
        len(train_ds),
        len(val_ds),
        len(test_ds),
        num_labels,
        cfg.hf_pretrained_model,
    )
    return TicketDataBundle(
        train=train_ds,
        val=val_ds,
        test=test_ds,
        tokenizer=tok,
        num_labels=num_labels,
    )
