"""Endpoint POST /predict/ — klasyfikacja zgłoszenia."""

from __future__ import annotations

import hashlib
import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request

from api.classifier_service import TicketClassifier
from api.confidence_tier import resolve_confidence_tier
from api.rate_limit import check_predict_rate_limit
from api.schemas import PredictRequest, PredictResponse
from utils.anonymization import anonymize_text
from utils.config import get_settings
from utils.text_cleaning import clean_text

logger = logging.getLogger("helpdesk.api")

router = APIRouter(tags=["Predict"])


def _effective_ticket_id_for_logs(ticket_id: Optional[str]) -> Optional[str]:
    """Ignoruj pusty identyfikator i domyślny placeholder Swaggera („string”)."""
    if ticket_id is None:
        return None
    stripped = ticket_id.strip()
    if not stripped or stripped.lower() == "string":
        return None
    return stripped


def get_classifier(request: Request) -> TicketClassifier:
    clf = getattr(request.app.state, "classifier", None)
    if clf is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Model klasyfikacji niedostępny. Uruchom Fazę 5 (trening) "
                "lub ustaw TRAINED_MODEL_PATH w .env."
            ),
        )
    return clf


@router.post(
    "/predict/",
    response_model=PredictResponse,
    summary="Klasyfikacja zgłoszenia (kategoria + priorytet)",
    responses={
        422: {"description": "Niepoprawne lub zbyt długie pola JSON"},
        429: {"description": "Przekroczony limit żądań na minutę"},
        503: {"description": "Model nie załadowany"},
    },
    dependencies=[Depends(check_predict_rate_limit)],
)
def predict_endpoint(
    body: PredictRequest,
    request: Request,
) -> PredictResponse:
    # Kolejność: najpierw walidacja body (422), potem dostępność modelu (503).
    classifier = get_classifier(request)
    kategoria, priorytet, confidence = classifier.predict_category_and_priority(
        body.temat,
        body.opis,
    )
    settings = get_settings()
    tier = resolve_confidence_tier(
        confidence,
        settings.confidence_tier_low_below,
        settings.confidence_tier_high_from,
    )
    safe_text = anonymize_text(clean_text(f"{body.temat} {body.opis}"))
    tid = _effective_ticket_id_for_logs(body.ticket_id)
    log_ref = tid or hashlib.sha256(safe_text.encode("utf-8")).hexdigest()[:16]
    pct = int(round(confidence * 100))
    komunikat = (
        f"Jestem pewien w ok. {pct}%, że zgłoszenie należy do kategorii „{kategoria}”."
    )
    logger.info(
        "predict ok ref=%s kategoria=%s priorytet=%s conf=%.4f tier=%s",
        log_ref,
        kategoria,
        priorytet,
        confidence,
        tier,
    )
    return PredictResponse(
        kategoria=kategoria,
        priorytet=priorytet,
        confidence=confidence,
        confidence_tier=tier,
        komunikat_pewnosci=komunikat,
    )
