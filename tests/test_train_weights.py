import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from utils.train_weights import compute_train_class_weights_tensor


def test_compute_train_class_weights_uses_only_train_indices(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "text": [f"t{i}" for i in range(8)],
            "Kategoria": ["A", "A", "B", "B", "C", "C", "D", "D"],
        }
    )
    csv_p = tmp_path / "tickets_clean.csv"
    df.to_csv(csv_p, sep=";", index=False, encoding="utf-8")

    le_p = tmp_path / "le.json"
    le_p.write_text(
        json.dumps({"classes": ["A", "B", "C", "D"]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    manifest_p = tmp_path / "m.json"
    manifest_p.write_text(
        json.dumps(
            {
                "train_indices": [0, 1, 2, 3],
                "val_indices": [4, 5],
                "test_indices": [6, 7],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    settings = SimpleNamespace(
        processed_tickets_path=csv_p,
        label_encoder_kategoria_path=le_p,
        dataset_split_manifest_path=manifest_p,
    )
    w = compute_train_class_weights_tensor(settings, num_classes=4)
    assert w.shape == (4,)
    assert torch.all(torch.isfinite(w))
