"""
LIME dla wyjaśnień tekstowych (wybrane próbki ze zbioru testowego).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from lime.lime_text import LimeTextExplainer
from transformers import AutoModelForSequenceClassification, PreTrainedTokenizerBase

logger = logging.getLogger("helpdesk.lime_explain")


def make_predict_proba_fn(
    model: AutoModelForSequenceClassification,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    max_length: int,
) -> Callable[[list[str]], np.ndarray]:
    model.eval()

    def predict_proba(texts: list[str]) -> np.ndarray:
        enc = tokenizer(
            list(texts),
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            logits = model(**enc).logits
        return torch.softmax(logits, dim=-1).cpu().numpy()

    return predict_proba


def run_lime_for_samples(
    *,
    texts: list[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    model: AutoModelForSequenceClassification,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    max_length: int,
    output_dir: Path,
    num_samples: int,
    max_texts: int,
    max_chars: int,
) -> None:
    lime_dir = output_dir / "lime"
    lime_dir.mkdir(parents=True, exist_ok=True)
    predict_proba = make_predict_proba_fn(model, tokenizer, device, max_length)
    explainer = LimeTextExplainer(class_names=list(class_names))

    n = min(max_texts, len(texts))
    for i in range(n):
        raw = texts[i][:max_chars]
        pred_label = int(y_pred[i])
        try:
            explanation = explainer.explain_instance(
                raw,
                predict_proba,
                num_features=16,
                labels=(pred_label,),
                num_samples=num_samples,
            )
            html = explanation.as_html()
            safe_name = f"lime_{i}_true{int(y_true[i])}_pred{pred_label}.html"
            (lime_dir / safe_name).write_text(html, encoding="utf-8")
            logger.info("LIME: zapisano %s", safe_name)
        except Exception:
            logger.exception("LIME nie powiodło się dla próbki i=%s", i)
