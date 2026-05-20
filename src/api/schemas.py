"""Schematy Pydantic — kontrakt wejścia/wyjścia POST /predict/."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    """JSON wejściowy: temat + opis zgłoszenia (limity chronią przed nadużyciem i OOM)."""

    temat: str = Field(..., min_length=1, max_length=512, description="Krótki temat zgłoszenia")
    opis: str = Field(
        ...,
        min_length=1,
        max_length=8000,
        description="Treść / opis problemu",
    )
    ticket_id: Optional[str] = Field(
        default=None,
        max_length=128,
        description="Opcjonalny identyfikator zgłoszenia do logów (bez PII w treści)",
    )


class PredictResponse(BaseModel):
    """Odpowiedź: przewidywana kategoria, sugerowany priorytet, pewność modelu."""

    kategoria: str
    priorytet: str
    confidence: float = Field(..., ge=0.0, le=1.0, description="Prawdopodobieństwo przewidywanej klasy (softmax)")
    confidence_tier: Literal["low", "medium", "high"] = Field(
        ...,
        description="Poziom pewności: low / medium / high (progi z konfiguracji API)",
    )
    komunikat_pewnosci: str = Field(
        ...,
        description="Tekstowy opis pewności dla użytkownika końcowego",
    )
