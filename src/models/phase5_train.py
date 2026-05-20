"""
Faza 5: fine-tuning (Herbert / AutoModel), Trainer, wagi klas, early stopping, najlepszy checkpoint + metadane.
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    EarlyStoppingCallback,
    TrainingArguments,
    default_data_collator,
)

from models.prepare_datasets import build_ticket_data_bundle
from models.reproducibility import set_training_seed
from models.training_metadata import build_training_metadata, save_training_metadata
from models.weighted_trainer import WeightedTrainer
from utils.config import Settings, get_settings
from utils.train_weights import compute_train_class_weights_tensor

logger = logging.getLogger("helpdesk.phase5")


def build_compute_metrics() -> Callable[..., dict[str, float]]:
    def compute_metrics(eval_pred: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": float(accuracy_score(labels, preds)),
            "f1_macro": float(f1_score(labels, preds, average="macro", zero_division=0)),
            "f1_micro": float(f1_score(labels, preds, average="micro", zero_division=0)),
        }

    return compute_metrics


def resolve_training_output_dir(settings: Settings) -> Path:
    run_id = settings.training_run_id.strip()
    if not run_id:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output = settings.model_checkpoint_path / f"run_{run_id}"
    output.mkdir(parents=True, exist_ok=True)
    return output


def run_training(settings: Settings | None = None) -> Path:
    cfg = settings or get_settings()
    set_training_seed(cfg.data_random_seed)
    output_dir: Path | None = None

    try:
        bundle = build_ticket_data_bundle(cfg)
        output_dir = resolve_training_output_dir(cfg)
        class_weights = compute_train_class_weights_tensor(cfg, bundle.num_labels)

        model = AutoModelForSequenceClassification.from_pretrained(
            cfg.hf_pretrained_model,
            num_labels=bundle.num_labels,
        )

        training_args = TrainingArguments(
            output_dir=str(output_dir),
            learning_rate=cfg.training_learning_rate,
            per_device_train_batch_size=cfg.training_per_device_batch_size,
            per_device_eval_batch_size=cfg.training_per_device_batch_size,
            num_train_epochs=cfg.training_num_epochs,
            weight_decay=cfg.training_weight_decay,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="eval_f1_macro",
            greater_is_better=True,
            save_total_limit=cfg.training_save_total_limit,
            logging_steps=cfg.training_logging_steps,
            seed=cfg.data_random_seed,
            report_to=[],
        )

        trainer = WeightedTrainer(
            class_weights=class_weights,
            model=model,
            args=training_args,
            train_dataset=bundle.train,
            eval_dataset=bundle.val,
            compute_metrics=build_compute_metrics(),
            data_collator=default_data_collator,
            callbacks=[
                EarlyStoppingCallback(
                    early_stopping_patience=cfg.training_early_stopping_patience,
                )
            ],
            processing_class=bundle.tokenizer,
        )

        trainer.train()
        trainer.save_model(str(output_dir))
        bundle.tokenizer.save_pretrained(str(output_dir))

        metadata = build_training_metadata(
            cfg,
            num_labels=bundle.num_labels,
            train_samples=len(bundle.train),
            val_samples=len(bundle.val),
            output_dir=output_dir,
        )
        save_training_metadata(metadata, output_dir / "training_metadata.json")
        shutil.copy2(
            cfg.label_encoder_kategoria_path,
            output_dir / "label_encoder_kategoria.json",
        )
    except Exception:
        logger.exception("Trening (Faza 5) nie powiódł się")
        raise

    if output_dir is None:
        raise RuntimeError("Brak katalogu wyjściowego po treningu")
    logger.info("Zapisano model i tokenizer w %s", output_dir)
    return output_dir


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    out = run_training()
    print(f"OK: checkpoint {out}")
