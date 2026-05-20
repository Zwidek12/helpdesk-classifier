import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from transformers import AutoTokenizer

from models.prepare_datasets import build_ticket_data_bundle


@pytest.fixture(scope="module")
def tiny_tokenizer() -> AutoTokenizer:
    return AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-bert")


def _write_label_encoder(path: Path, classes: list[str]) -> None:
    path.write_text(
        json.dumps({"classes": classes}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def test_build_ticket_data_bundle_end_to_end(
    tmp_path: Path, tiny_tokenizer: AutoTokenizer, monkeypatch: pytest.MonkeyPatch
) -> None:
    classes = ["A", "B", "C", "D"]
    rows = []
    for i in range(80):
        cat = classes[i % 4]
        rows.append({"text": f"tekst zgloszenia {i}", "Kategoria": cat, "Priorytet": "Niski"})
    df = pd.DataFrame(rows)
    csv_path = tmp_path / "tickets_clean.csv"
    df.to_csv(csv_path, sep=";", index=False, encoding="utf-8")

    le_path = tmp_path / "label_encoder_kategoria.json"
    _write_label_encoder(le_path, classes)
    manifest_path = tmp_path / "dataset_split_manifest.json"

    settings = SimpleNamespace(
        processed_tickets_path=csv_path,
        label_encoder_kategoria_path=le_path,
        dataset_split_manifest_path=manifest_path,
        hf_pretrained_model="hf-internal-testing/tiny-random-bert",
        max_seq_length=32,
        data_random_seed=42,
        train_split_ratio=0.8,
        val_split_ratio=0.1,
        test_split_ratio=0.1,
    )

    monkeypatch.setattr(
        "models.prepare_datasets.AutoTokenizer.from_pretrained",
        lambda *_args, **_kwargs: tiny_tokenizer,
    )

    bundle = build_ticket_data_bundle(settings)
    assert bundle.num_labels == 4
    assert len(bundle.train) == 64
    assert len(bundle.val) == 8
    assert len(bundle.test) == 8

    sample = bundle.train[0]
    assert sample["input_ids"].shape == (32,)
    assert isinstance(sample["labels"], torch.Tensor)

    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["n_train"] == 64
    assert len(manifest["test_indices"]) == 8
