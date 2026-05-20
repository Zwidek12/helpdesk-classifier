"""Inferencja na zbiorze testowym (prawdziwe etykiety vs predykcje + prawdopodobieństwa)."""

from __future__ import annotations

import logging

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import PreTrainedModel, default_data_collator

from models.ticket_dataset import TicketClassificationDataset

logger = logging.getLogger("helpdesk.eval_inference")


def get_eval_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def predict_probabilities(
    model: PreTrainedModel,
    dataset: TicketClassificationDataset,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Zwraca: y_true, y_pred, max_proba (pewność wybranej klasy), pełna macierz prawdopodobieństw.
    """
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=default_data_collator,
    )
    model.eval()
    model.to(device)
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    try:
        with torch.no_grad():
            for batch in loader:
                labels = batch["labels"]
                batch_device = {k: v.to(device) for k, v in batch.items() if k != "labels"}
                outputs = model(**batch_device)
                logits = outputs.logits
                all_logits.append(logits.cpu().numpy())
                all_labels.append(labels.numpy())
    except Exception:
        logger.exception("Błąd inferencji na zbiorze testowym")
        raise

    logits_arr = np.concatenate(all_logits, axis=0)
    y_true = np.concatenate(all_labels, axis=0).astype(np.int64)
    probs = torch.softmax(torch.from_numpy(logits_arr), dim=-1).numpy()
    y_pred = np.argmax(probs, axis=-1).astype(np.int64)
    max_proba = np.max(probs, axis=-1)
    return y_true, y_pred, max_proba, probs
