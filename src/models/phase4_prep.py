"""
Faza 4: tokenizacja, podział 80/10/10, Dataset PyTorch — uruchomienie weryfikujące i zapis manifestu.
"""

from __future__ import annotations

import logging

from models.prepare_datasets import build_ticket_data_bundle
from utils.config import get_settings

logger = logging.getLogger("helpdesk.phase4")


def run_phase4() -> None:
    cfg = get_settings()
    try:
        bundle = build_ticket_data_bundle(cfg)
    except Exception:
        logger.exception("Faza 4 nie powiodła się")
        raise
    sample = bundle.train[0]
    for key in ("input_ids", "attention_mask", "labels"):
        if key not in sample:
            raise KeyError(key)
    seq_len = int(sample["input_ids"].shape[0])
    if seq_len != cfg.max_seq_length:
        raise ValueError(
            f"Oczekiwano długości sekwencji {cfg.max_seq_length}, otrzymano {seq_len}"
        )
    print(
        f"OK: Faza 4 - train={len(bundle.train)}, val={len(bundle.val)}, "
        f"test={len(bundle.test)}, num_labels={bundle.num_labels}, seq_len={seq_len}"
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    run_phase4()
