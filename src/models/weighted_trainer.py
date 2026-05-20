"""
Trainer z ważoną CrossEntropyLoss (niezbalansowane klasy).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import Trainer


class WeightedTrainer(Trainer):
    def __init__(self, *args: object, class_weights: torch.Tensor | None = None, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self._class_weights = class_weights

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, torch.Tensor],
        return_outputs: bool = False,
        num_items_in_batch: int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, object]:
        # num_items_in_batch — argument z nowszych wersji transformers.Trainer (nieużywany przy CE).
        _ = num_items_in_batch
        model_inputs = dict(inputs)
        labels = model_inputs.pop("labels")
        outputs = model(**model_inputs)
        logits = outputs.logits
        weight = None
        if self._class_weights is not None:
            weight = self._class_weights.to(logits.device, dtype=logits.dtype)
        loss_fn = nn.CrossEntropyLoss(weight=weight)
        loss = loss_fn(logits.view(-1, logits.size(-1)), labels.view(-1))
        if return_outputs:
            return loss, outputs
        return loss
