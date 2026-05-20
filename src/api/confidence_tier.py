"""Mapowanie wartości confidence na poziomy low / medium / high."""

from __future__ import annotations

from typing import Literal

ConfidenceTier = Literal["low", "medium", "high"]


def resolve_confidence_tier(
    confidence: float,
    low_below: float,
    high_from: float,
) -> ConfidenceTier:
    """Poniżej `low_below` → low; od `high_from` włącznie → high; w przeciwnym razie medium."""
    if confidence < low_below:
        return "low"
    if confidence >= high_from:
        return "high"
    return "medium"
