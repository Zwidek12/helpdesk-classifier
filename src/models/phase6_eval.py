"""
Faza 6: ewaluacja na zbiorze testowym — metryki, confusion matrix, błędy przy wysokiej pewności, LIME.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

from transformers import AutoModelForSequenceClassification, AutoTokenizer

from models.eval_inference import get_eval_device, predict_probabilities
from models.eval_paths import resolve_trained_model_dir
from models.eval_reporting import (
    build_test_metrics_dict,
    save_confusion_matrix_csv,
    save_confusion_matrix_png,
    save_high_confidence_errors_csv,
    save_test_metrics,
)
from models.lime_explain import run_lime_for_samples
from models.prepare_datasets import build_ticket_data_bundle
from utils.config import Settings, get_settings
from utils.label_encoding import load_label_encoder

logger = logging.getLogger("helpdesk.phase6")


def _new_evaluation_run_dir(base: Path) -> Path:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out = base / f"run_{run_id}"
    out.mkdir(parents=True, exist_ok=True)
    return out


def run_phase6(settings: Settings | None = None) -> Path:
    cfg = settings or get_settings()
    try:
        model_dir = resolve_trained_model_dir(cfg)
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
        bundle = build_ticket_data_bundle(cfg, tokenizer=tokenizer)
        model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
        device = get_eval_device()

        y_true, y_pred, max_proba, _ = predict_probabilities(
            model,
            bundle.test,
            cfg.evaluation_batch_size,
            device,
        )

        le = load_label_encoder(cfg.label_encoder_kategoria_path)
        class_names = [str(c) for c in le.classes_]
        if len(class_names) != model.config.num_labels:
            msg = (
                f"Niezgodność klas: encoder={len(class_names)}, "
                f"model.num_labels={model.config.num_labels}"
            )
            raise ValueError(msg)

        out_dir = _new_evaluation_run_dir(cfg.evaluation_reports_path)
        metrics = build_test_metrics_dict(y_true, y_pred, class_names)
        metrics["model_dir"] = str(model_dir.resolve())
        metrics["n_test"] = int(len(bundle.test))
        save_test_metrics(metrics, out_dir / "test_metrics.json")
        save_confusion_matrix_png(
            y_true, y_pred, class_names, out_dir / "confusion_matrix.png"
        )
        save_confusion_matrix_csv(
            y_true, y_pred, class_names, out_dir / "confusion_matrix.csv"
        )
        save_high_confidence_errors_csv(
            bundle.test.texts,
            y_true,
            y_pred,
            max_proba,
            class_names,
            cfg.high_confidence_error_threshold,
            out_dir / "high_confidence_errors.csv",
        )

        model.to(device)
        run_lime_for_samples(
            texts=bundle.test.texts,
            y_true=y_true,
            y_pred=y_pred,
            class_names=class_names,
            model=model,
            tokenizer=tokenizer,
            device=device,
            max_length=cfg.max_seq_length,
            output_dir=out_dir,
            num_samples=cfg.lime_num_samples,
            max_texts=cfg.lime_max_texts,
            max_chars=cfg.lime_max_chars,
        )
    except Exception:
        logger.exception("Faza 6 (ewaluacja) nie powiodła się")
        raise

    logger.info("Raport ewaluacji: %s", out_dir)
    return out_dir


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    report_path = run_phase6()
    print(f"OK: raport {report_path}")
