"""
Metadane przy zapisie checkpointu: hash danych, parametry treningu, opcjonalnie git SHA.
"""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from utils.config import PROJECT_ROOT, Settings

logger = logging.getLogger("helpdesk.training_metadata")


def compute_train_data_fingerprint(settings: Settings) -> str:
    """SHA-256: surowy plik processed + manifest podziału (reprodukowalność zbioru treningowego)."""
    csv_bytes = settings.processed_tickets_path.read_bytes()
    manifest_bytes = settings.dataset_split_manifest_path.read_bytes()
    h = hashlib.sha256()
    h.update(csv_bytes)
    h.update(b"|")
    h.update(manifest_bytes)
    return h.hexdigest()


def try_git_short_sha(project_root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None
    if result.returncode != 0:
        return None
    sha = result.stdout.strip()
    return sha or None


def build_training_metadata(
    settings: Settings,
    *,
    num_labels: int,
    train_samples: int,
    val_samples: int,
    output_dir: Path,
) -> dict[str, Any]:
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "hf_pretrained_model": settings.hf_pretrained_model,
        "num_labels": num_labels,
        "train_samples": train_samples,
        "val_samples": val_samples,
        "data_random_seed": settings.data_random_seed,
        "learning_rate": settings.training_learning_rate,
        "per_device_train_batch_size": settings.training_per_device_batch_size,
        "num_train_epochs": settings.training_num_epochs,
        "max_seq_length": settings.max_seq_length,
        "train_data_fingerprint_sha256": compute_train_data_fingerprint(settings),
        "git_commit_short": try_git_short_sha(PROJECT_ROOT),
        "output_dir": str(output_dir.resolve()),
    }


def save_training_metadata(metadata: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Zapisano metadane treningu: %s", path)
