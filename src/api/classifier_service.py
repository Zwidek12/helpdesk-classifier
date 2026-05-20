"""Ładowanie modelu z checkpointu i inferencja (jedna instancja na proces — lifespan)."""

from __future__ import annotations

import logging
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from api.priority_map import load_category_priority_map
from models.eval_paths import resolve_trained_model_dir
from utils.anonymization import anonymize_text
from utils.config import Settings
from utils.label_encoding import load_label_encoder
from utils.text_cleaning import clean_text

logger = logging.getLogger("helpdesk.classifier_service")


class TicketClassifier:
    def __init__(
        self,
        model: AutoModelForSequenceClassification,
        tokenizer: PreTrainedTokenizerBase,
        class_names: list[str],
        category_priority: dict[str, str],
        max_length: int,
        device: torch.device,
    ) -> None:
        self._model = model
        self._tokenizer = tokenizer
        self._class_names = class_names
        self._category_priority = category_priority
        self._max_length = max_length
        self._device = device

    @classmethod
    def load_from_settings(cls, settings: Settings) -> TicketClassifier:
        model_dir = resolve_trained_model_dir(settings)
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
        model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        model.eval()

        le_path = model_dir / "label_encoder_kategoria.json"
        if not le_path.is_file():
            le_path = settings.label_encoder_kategoria_path
        le = load_label_encoder(le_path)
        class_names = [str(c) for c in le.classes_]
        if model.config.num_labels != len(class_names):
            msg = (
                f"num_labels modelu ({model.config.num_labels}) != "
                f"liczba klas w encoderze ({len(class_names)})"
            )
            raise ValueError(msg)

        pri_map = load_category_priority_map(settings)
        logger.info(
            "Załadowano klasyfikator z %s (klas: %s, device=%s)",
            model_dir,
            len(class_names),
            device,
        )
        return cls(model, tokenizer, class_names, pri_map, settings.max_seq_length, device)

    def predict_category_and_priority(
        self,
        temat: str,
        opis: str,
    ) -> tuple[str, str, float]:
        combined = f"{temat.strip()} {opis.strip()}".strip()
        text = anonymize_text(clean_text(combined))
        encoded = self._tokenizer(
            text,
            truncation=True,
            max_length=self._max_length,
            padding="max_length",
            return_tensors="pt",
        )
        batch = {k: v.to(self._device) for k, v in encoded.items()}
        try:
            with torch.no_grad():
                logits = self._model(**batch).logits
        except Exception:
            logger.exception("Błąd inferencji modelu")
            raise
        probs = torch.softmax(logits, dim=-1)[0]
        conf_tensor, idx_tensor = torch.max(probs, dim=-1)
        idx = int(idx_tensor.item())
        confidence = float(conf_tensor.item())
        kategoria = self._class_names[idx]
        priorytet = self._category_priority.get(kategoria, "Średni")
        return kategoria, priorytet, confidence
