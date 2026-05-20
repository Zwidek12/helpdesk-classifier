import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from models.eval_paths import resolve_trained_model_dir
from models.eval_reporting import (
    build_test_metrics_dict,
    save_high_confidence_errors_csv,
    save_test_metrics,
)


def _write_minimal_hf_config(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(
        json.dumps({"model_type": "bert", "num_labels": 2}),
        encoding="utf-8",
    )


def test_resolve_trained_model_dir_prefers_explicit_path(tmp_path: Path) -> None:
    explicit = tmp_path / "my_model"
    _write_minimal_hf_config(explicit)
    root = tmp_path / "checkpoints"
    root.mkdir()
    _write_minimal_hf_config(root / "run_xyz")
    s = SimpleNamespace(
        trained_model_path=str(explicit),
        model_checkpoint_path=root,
    )
    assert resolve_trained_model_dir(s) == explicit.resolve()


def test_resolve_trained_model_dir_picks_newest_run(tmp_path: Path) -> None:
    root = tmp_path / "checkpoints"
    root.mkdir()
    old = root / "run_old"
    new = root / "run_new"
    _write_minimal_hf_config(old)
    _write_minimal_hf_config(new)
    os.utime(old, (100, 100))
    os.utime(new, (999999, 999999))
    s = SimpleNamespace(trained_model_path="", model_checkpoint_path=root)
    assert resolve_trained_model_dir(s) == new.resolve()


def test_build_test_metrics_dict_basic() -> None:
    y_true = np.array([0, 1, 0, 1])
    y_pred = np.array([0, 1, 1, 1])
    names = ["A", "B"]
    m = build_test_metrics_dict(y_true, y_pred, names)
    assert "f1_macro" in m
    assert "precision_micro" in m
    assert "recall_macro" in m
    assert "classification_report" in m


def test_save_test_metrics_json_roundtrip(tmp_path: Path) -> None:
    m = build_test_metrics_dict(
        np.array([0, 1]),
        np.array([0, 1]),
        ["x", "y"],
    )
    p = tmp_path / "m.json"
    save_test_metrics(m, p)
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["f1_macro"] == 1.0


def test_high_confidence_errors_csv_only_wrong_high_conf(tmp_path: Path) -> None:
    texts = ["a", "b", "c"]
    y_true = np.array([0, 0, 0])
    y_pred = np.array([0, 1, 0])
    max_p = np.array([0.5, 0.995, 0.99])
    save_high_confidence_errors_csv(
        texts,
        y_true,
        y_pred,
        max_p,
        ["K0", "K1"],
        0.99,
        tmp_path / "err.csv",
    )
    content = (tmp_path / "err.csv").read_text(encoding="utf-8")
    assert "b" in content
    assert content.count("\n") >= 2
