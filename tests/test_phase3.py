import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from utils.class_weights import (
    compute_balanced_class_weights,
    load_class_weights,
    save_class_weights,
)
from utils.eda import build_eda_summary, load_processed_tickets
from utils.label_encoding import (
    fit_label_encoder,
    load_label_encoder,
    save_label_encoder,
    transform_labels,
)
from utils.phase3_prep import run_phase3


def test_build_eda_summary_counts_and_percent() -> None:
    df = pd.DataFrame(
        {
            "text": ["a", "b", "c", "d"],
            "Kategoria": ["X", "X", "Y", "Y"],
            "Priorytet": ["L", "H", "L", "H"],
        }
    )
    s = build_eda_summary(df)
    assert s["n_rows"] == 4
    assert s["kategoria"]["counts"]["X"] == 2
    assert s["kategoria"]["percent"]["X"] == 50.0


def test_label_encoder_save_load_roundtrip(tmp_path: Path) -> None:
    le = fit_label_encoder(pd.Series(["B", "A", "B"]))
    path = tmp_path / "le.json"
    save_label_encoder(le, path)
    le2 = load_label_encoder(path)
    assert list(le2.classes_) == list(le.classes_)
    out = transform_labels(le2, pd.Series(["A", "B"]))
    assert list(out) == [0, 1]


def test_class_weights_length_matches_num_classes(tmp_path: Path) -> None:
    y = np.array([0, 0, 1, 2, 2, 2], dtype=np.int64)
    w = compute_balanced_class_weights(y, num_classes=3)
    assert w.shape == (3,)
    path = tmp_path / "cw.json"
    save_class_weights(w, path)
    w2 = load_class_weights(path)
    assert torch.allclose(w, w2)


def test_load_processed_tickets_minimal(tmp_path: Path) -> None:
    p = tmp_path / "t.csv"
    p.write_text(
        "text;Kategoria;Priorytet\nhello;A;x\n",
        encoding="utf-8",
    )
    df = load_processed_tickets(p)
    assert len(df) == 1


def test_run_phase3_writes_all_artifacts(tmp_path: Path, monkeypatch) -> None:
    csv_path = tmp_path / "tickets_clean.csv"
    df = pd.DataFrame(
        {
            "text": ["t1", "t2", "t3", "t4"],
            "Kategoria": ["Dostęp", "Sprzęt", "Dostęp", "Sieć"],
            "Priorytet": ["Niski", "Wysoki", "Średni", "Niski"],
        }
    )
    df.to_csv(csv_path, sep=";", index=False, encoding="utf-8")

    eda_p = tmp_path / "eda_summary.json"
    le_k_p = tmp_path / "label_encoder_kategoria.json"
    le_p_p = tmp_path / "label_encoder_priorytet.json"
    cw_p = tmp_path / "class_weights_kategoria.json"

    fake_settings = SimpleNamespace(
        processed_tickets_path=csv_path,
        eda_summary_path=eda_p,
        label_encoder_kategoria_path=le_k_p,
        label_encoder_priorytet_path=le_p_p,
        class_weights_kategoria_path=cw_p,
    )
    monkeypatch.setattr("utils.phase3_prep.get_settings", lambda: fake_settings)

    run_phase3()

    assert eda_p.is_file()
    data = json.loads(eda_p.read_text(encoding="utf-8"))
    assert data["n_rows"] == 4

    assert le_k_p.is_file()
    le_k = load_label_encoder(le_k_p)
    assert len(le_k.classes_) == 3

    assert cw_p.is_file()
    cw = load_class_weights(cw_p)
    assert cw.numel() == len(le_k.classes_)
