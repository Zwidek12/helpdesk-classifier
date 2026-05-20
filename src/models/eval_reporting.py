"""
Metryki klasyfikacji, macierz pomyłek, CSV z błędami przy bardzo wysokiej pewności modelu.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

logger = logging.getLogger("helpdesk.eval_reporting")


def _json_sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        x = float(obj)
        return None if math.isnan(x) else x
    if isinstance(obj, (np.integer, np.int64, int)):
        return int(obj)
    return obj


def build_test_metrics_dict(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    prec_u, rec_u, f1_u, _ = precision_recall_fscore_support(
        y_true, y_pred, average="micro", zero_division=0
    )
    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    return {
        "f1_macro": float(f1_m),
        "f1_micro": float(f1_u),
        "precision_macro": float(prec_m),
        "precision_micro": float(prec_u),
        "recall_macro": float(rec_m),
        "recall_micro": float(rec_u),
        "f1_weighted": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "classification_report": report,
    }


def save_test_metrics(metrics: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    safe = _json_sanitize(metrics)
    path.write_text(json.dumps(safe, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Zapisano metryki: %s", path)


def save_confusion_matrix_png(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    path: Path,
) -> None:
    labels_idx = np.arange(len(class_names))
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="Prawdziwa etykieta",
        xlabel="Predykcja",
        title="Confusion matrix (zbiór testowy)",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Zapisano macierz pomyłek (PNG): %s", path)


def save_confusion_matrix_csv(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    path: Path,
) -> None:
    labels_idx = np.arange(len(class_names))
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)
    df = pd.DataFrame(cm, index=class_names, columns=class_names)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep=";", encoding="utf-8")
    logger.info("Zapisano macierz pomyłek (CSV): %s", path)


def save_high_confidence_errors_csv(
    texts: list[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    max_proba: np.ndarray,
    class_names: list[str],
    confidence_threshold: float,
    path: Path,
) -> None:
    mask = (max_proba >= confidence_threshold) & (y_pred != y_true)
    idx = np.where(mask)[0]
    rows: list[dict[str, str | float]] = []
    for i in idx:
        rows.append(
            {
                "text": texts[int(i)],
                "true_label": class_names[int(y_true[i])],
                "predicted_label": class_names[int(y_pred[i])],
                "confidence": float(max_proba[i]),
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, sep=";", index=False, encoding="utf-8")
    logger.info(
        "Zapisano %s błędów z pewnością >= %s: %s",
        len(rows),
        confidence_threshold,
        path,
    )
