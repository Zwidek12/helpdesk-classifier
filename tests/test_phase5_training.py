import json
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoModelForSequenceClassification, TrainingArguments

from models.phase5_train import build_compute_metrics, resolve_training_output_dir
from models.training_metadata import build_training_metadata, compute_train_data_fingerprint
from models.weighted_trainer import WeightedTrainer


def test_compute_train_data_fingerprint_stable(tmp_path: Path) -> None:
    csv_p = tmp_path / "d.csv"
    csv_p.write_text("a;b\n1;2\n", encoding="utf-8")
    m_p = tmp_path / "m.json"
    m_p.write_text('{"train_indices": [0]}', encoding="utf-8")
    s = SimpleNamespace(processed_tickets_path=csv_p, dataset_split_manifest_path=m_p)
    h1 = compute_train_data_fingerprint(s)
    h2 = compute_train_data_fingerprint(s)
    assert h1 == h2
    assert len(h1) == 64


def test_build_compute_metrics() -> None:
    logits = __import__("numpy").array([[0.9, 0.1], [0.2, 0.8]])
    labels = __import__("numpy").array([0, 1])
    fn = build_compute_metrics()
    m = fn((logits, labels))
    assert m["accuracy"] == 1.0
    assert m["f1_macro"] == 1.0


def test_resolve_training_output_dir_uses_run_id(tmp_path: Path) -> None:
    s = SimpleNamespace(
        training_run_id="test_run_1",
        model_checkpoint_path=tmp_path,
    )
    out = resolve_training_output_dir(s)
    assert out == tmp_path / "run_test_run_1"
    assert out.is_dir()


def test_build_training_metadata_has_required_keys(tmp_path: Path) -> None:
    csv_p = tmp_path / "d.csv"
    csv_p.write_text("x", encoding="utf-8")
    m_p = tmp_path / "m.json"
    m_p.write_text("{}", encoding="utf-8")
    s = SimpleNamespace(
        hf_pretrained_model="x",
        data_random_seed=1,
        training_learning_rate=1e-5,
        training_per_device_batch_size=2,
        training_num_epochs=1,
        max_seq_length=128,
        processed_tickets_path=csv_p,
        dataset_split_manifest_path=m_p,
    )
    meta = build_training_metadata(
        s,
        num_labels=3,
        train_samples=10,
        val_samples=2,
        output_dir=tmp_path / "out",
    )
    for key in (
        "created_utc",
        "train_data_fingerprint_sha256",
        "learning_rate",
        "num_train_epochs",
    ):
        assert key in meta


def test_weighted_trainer_compute_loss_not_nan(tmp_path: Path) -> None:
    model = AutoModelForSequenceClassification.from_pretrained(
        "hf-internal-testing/tiny-random-bert",
        num_labels=2,
    )
    args = TrainingArguments(output_dir=str(tmp_path / "tr_out"), use_cpu=True)
    trainer = WeightedTrainer(
        model=model,
        args=args,
        train_dataset=_OneSampleDataset(),
        class_weights=torch.tensor([1.0, 2.0]),
    )
    batch = {
        "input_ids": torch.ones(2, 16, dtype=torch.long),
        "attention_mask": torch.ones(2, 16, dtype=torch.long),
        "labels": torch.tensor([0, 1], dtype=torch.long),
    }
    loss = trainer.compute_loss(model, batch)
    assert not torch.isnan(loss)
    assert loss.ndim == 0


class _OneSampleDataset:
    def __len__(self) -> int:
        return 1

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": torch.ones(8, dtype=torch.long),
            "attention_mask": torch.ones(8, dtype=torch.long),
            "labels": torch.tensor(0, dtype=torch.long),
        }
