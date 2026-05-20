"""
PyTorch Dataset: tekst zgłoszenia -> input_ids, attention_mask, labels (Kategoria).
"""

from __future__ import annotations

import torch
from torch.utils.data import Dataset
from transformers.tokenization_utils_base import PreTrainedTokenizerBase


class TicketClassificationDataset(Dataset):
    """Zwraca tensory gotowe do DataLoadera (padding do max_length, truncation)."""

    def __init__(
        self,
        texts: list[str],
        labels: list[int],
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 512,
    ) -> None:
        if len(texts) != len(labels):
            raise ValueError("texts i labels muszą mieć tę samą długość")
        self._texts = texts
        self._labels = labels
        self._tokenizer = tokenizer
        self._max_length = max_length

    @property
    def max_length(self) -> int:
        return self._max_length

    @property
    def texts(self) -> list[str]:
        return list(self._texts)

    @property
    def labels_list(self) -> list[int]:
        return list(self._labels)

    def __len__(self) -> int:
        return len(self._texts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        text = str(self._texts[idx])
        label = int(self._labels[idx])
        encoded = self._tokenizer(
            text,
            truncation=True,
            max_length=self._max_length,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"].squeeze(0).long(),
            "attention_mask": encoded["attention_mask"].squeeze(0).long(),
            "labels": torch.tensor(label, dtype=torch.long),
        }
