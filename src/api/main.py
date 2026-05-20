import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from api.classifier_service import TicketClassifier
from api.routes_predict import router as predict_router
from utils.config import get_settings
from utils.logging_config import setup_logging

logger = logging.getLogger("helpdesk.api")

API_DESCRIPTION = """
## Helpdesk — klasyfikacja zgłoszeń (NLP)

### Kontrakt JSON

**POST `/predict/` — żądanie (200: OK)**
- `temat` (string, wymagany, 1–512 znaków)
- `opis` (string, wymagany, 1–8000 znaków)
- `ticket_id` (string, opcjonalny, max 128 znaków) — referencja do logów bez PII

**Odpowiedź 200**
- `kategoria` — przewidywana etykieta (np. Dostęp, Sieć)
- `priorytet` — sugerowany priorytet (moda z danych historycznych dla danej kategorii)
- `confidence` — pewność modelu 0.0–1.0 (softmax wybranej klasy)
- `confidence_tier` — `low` / `medium` / `high` (progi: `CONFIDENCE_TIER_LOW_BELOW`, `CONFIDENCE_TIER_HIGH_FROM` w `.env`)
- `komunikat_pewnosci` — tekst dla użytkownika

**Kody błędów**
- `422` — walidacja Pydantic (długość / typ pól)
- `429` — limit żądań na minutę (per IP)
- `503` — brak wytrenowanego modelu w `models/checkpoints/run_*` lub `TRAINED_MODEL_PATH`
- `500` — nieobsłużony wyjątek serwera

**GET `/health`** — `status`, `model_loaded` (czy model jest w pamięci).

Dokumentacja interaktywna: `/docs` (Swagger), `/redoc`.
"""


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    setup_logging(settings.log_file_path, settings.log_level)
    app.state.classifier = None
    try:
        app.state.classifier = TicketClassifier.load_from_settings(settings)
    except FileNotFoundError as e:
        logger.warning("API startuje bez modelu (predict → 503): %s", e)
    except Exception:
        logger.exception("Błąd ładowania modelu — predict zwróci 503")
    logger.info("Aplikacja startuje (model_loaded=%s)", app.state.classifier is not None)
    yield
    logger.info("Aplikacja zatrzymana")


app = FastAPI(
    title="Helpdesk Classifier API",
    description=API_DESCRIPTION,
    version="0.2.0",
    lifespan=lifespan,
)

app.include_router(predict_router)


@app.get("/health", tags=["Health"])
def health(request: Request) -> dict[str, Any]:
    loaded = getattr(request.app.state, "classifier", None) is not None
    return {"status": "ok", "model_loaded": loaded}


@app.exception_handler(Exception)
async def unhandled_exception(_request: Request, _exc: Exception) -> JSONResponse:
    logger.exception("Nieobsłużony wyjątek podczas obsługi żądania")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal Server Error"},
    )
