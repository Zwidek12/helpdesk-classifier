import pytest
import torch
from transformers import AutoTokenizer

from models.ticket_dataset import TicketClassificationDataset


@pytest.fixture(scope="module")
def tiny_tokenizer() -> AutoTokenizer:
    return AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-bert")


def test_ticket_dataset_returns_tensors_and_length(tiny_tokenizer: AutoTokenizer) -> None:
    ds = TicketClassificationDataset(
        texts=["a", "b c d"],
        labels=[0, 1],
        tokenizer=tiny_tokenizer,
        max_length=32,
    )
    assert len(ds) == 2
    item = ds[0]
    assert item["input_ids"].shape == (32,)
    assert item["attention_mask"].shape == (32,)
    assert item["labels"].shape == ()
    assert item["labels"].dtype == torch.long


def test_ticket_dataset_mismatched_lengths_raises() -> None:
    tok = AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-bert")
    try:
        TicketClassificationDataset(texts=["x"], labels=[0, 1], tokenizer=tok, max_length=8)
    except ValueError:
        pass
    else:
        raise AssertionError("Oczekiwano ValueError")
