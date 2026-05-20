import json
from pathlib import Path

import numpy as np

from models.data_split import (
    save_split_manifest,
    stratified_train_val_test_indices,
)


def test_stratified_split_eighty_ten_ten_counts() -> None:
    n = 400
    y = np.array([i // 100 for i in range(n)], dtype=np.int64)
    train_idx, val_idx, test_idx = stratified_train_val_test_indices(
        y, random_state=0, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1
    )
    assert len(train_idx) == 320
    assert len(val_idx) == 40
    assert len(test_idx) == 40
    assert len(np.union1d(train_idx, np.union1d(val_idx, test_idx))) == n


def test_stratified_split_rejects_invalid_ratios() -> None:
    y = np.zeros(10, dtype=np.int64)
    try:
        stratified_train_val_test_indices(
            y,
            random_state=0,
            train_ratio=0.7,
            val_ratio=0.1,
            test_ratio=0.1,
        )
    except ValueError as e:
        assert "1.0" in str(e) or "Suma" in str(e)
    else:
        raise AssertionError("Oczekiwano ValueError")


def test_save_split_manifest_roundtrip(tmp_path: Path) -> None:
    tr = np.array([0, 1], dtype=np.int64)
    va = np.array([2], dtype=np.int64)
    te = np.array([3, 4, 5], dtype=np.int64)
    p = tmp_path / "m.json"
    save_split_manifest(tr, va, te, p)
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["n_train"] == 2
    assert data["train_indices"] == [0, 1]
