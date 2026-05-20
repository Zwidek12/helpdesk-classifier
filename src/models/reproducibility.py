"""Ustalanie ziaren losowych przed treningiem (HF + PyTorch + NumPy)."""

from __future__ import annotations

from transformers import set_seed


def set_training_seed(seed: int) -> None:
    """Ustawia ziarna tak, aby trening był możliwie powtarzalny na tym samym sprzęcie."""
    set_seed(seed)
