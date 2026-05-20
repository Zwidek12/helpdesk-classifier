"""Rozwiązywanie katalogu checkpointu do ewaluacji (Faza 6)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from utils.config import PROJECT_ROOT, Settings

logger = logging.getLogger("helpdesk.eval_paths")


def is_complete_model_checkpoint(path: Path) -> bool:
    """Katalog po udanym zapisie HF ma config.json z polem model_type."""
    cfg = path / "config.json"
    if not cfg.is_file():
        return False
    try:
        data = json.loads(cfg.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    return bool(data.get("model_type"))


def resolve_trained_model_dir(settings: Settings) -> Path:
    raw = settings.trained_model_path.strip()
    if raw:
        path = Path(raw)
        if not path.is_absolute():
            path = (PROJECT_ROOT / path).resolve()
        else:
            path = path.resolve()
        if not path.is_dir():
            msg = f"TRAINED_MODEL_PATH nie wskazuje na katalog: {path}"
            raise FileNotFoundError(msg)
        if not is_complete_model_checkpoint(path):
            msg = (
                f"TRAINED_MODEL_PATH nie zawiera kompletnego checkpointu HF "
                f"(config.json + model_type): {path}"
            )
            raise FileNotFoundError(msg)
        logger.info("Model z konfiguracji: %s", path)
        return path

    root = settings.model_checkpoint_path
    if not root.is_dir():
        root.mkdir(parents=True, exist_ok=True)
    candidates = sorted(
        [
            p
            for p in root.iterdir()
            if p.is_dir()
            and p.name.startswith("run_")
            and is_complete_model_checkpoint(p)
        ],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        msg = (
            "Brak kompletnego checkpointu (run_* z config.json i model_type) w "
            "models/checkpoints. Usuń puste katalogi po nieudanym treningu, "
            "uruchom: python -m models.phase5_train lub ustaw TRAINED_MODEL_PATH."
        )
        raise FileNotFoundError(msg)
    chosen = candidates[0]
    logger.info("Najnowszy checkpoint: %s", chosen)
    return chosen
