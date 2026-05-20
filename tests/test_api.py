import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.rate_limit import clear_predict_rate_limits
from utils.config import get_settings


def test_health_returns_ok_and_model_flag() -> None:
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "model_loaded" in data
    assert isinstance(data["model_loaded"], bool)


def test_predict_validation_422_empty_temat() -> None:
    with TestClient(app) as client:
        response = client.post("/predict/", json={"temat": "", "opis": "x"})
    assert response.status_code == 422


def test_predict_validation_422_temat_too_long() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/predict/",
            json={"temat": "x" * 600, "opis": "ok"},
        )
    assert response.status_code == 422


def test_predict_503_when_model_unloaded() -> None:
    with TestClient(app) as client:
        saved = app.state.classifier
        app.state.classifier = None
        try:
            response = client.post(
                "/predict/",
                json={"temat": "Problem", "opis": "Szczegóły zgłoszenia."},
            )
        finally:
            app.state.classifier = saved
    assert response.status_code == 503


class _DummyClassifier:
    def predict_category_and_priority(
        self,
        temat: str,
        opis: str,
    ) -> tuple[str, str, float]:
        return "Sieć", "Wysoki", 0.91


def test_predict_200_with_mock_classifier() -> None:
    with TestClient(app) as client:
        saved = app.state.classifier
        app.state.classifier = _DummyClassifier()
        try:
            clear_predict_rate_limits()
            response = client.post(
                "/predict/",
                json={"temat": "Internet", "opis": "Brak sieci w biurze."},
            )
        finally:
            app.state.classifier = saved
    assert response.status_code == 200
    body = response.json()
    assert body["kategoria"] == "Sieć"
    assert body["priorytet"] == "Wysoki"
    assert body["confidence"] == pytest.approx(0.91)
    assert body["confidence_tier"] == "high"
    assert "91" in body["komunikat_pewnosci"] or "92" in body["komunikat_pewnosci"]


class _DummyClassifierLow:
    def predict_category_and_priority(
        self,
        temat: str,
        opis: str,
    ) -> tuple[str, str, float]:
        return "Dostęp", "Niski", 0.35


class _DummyClassifierMedium:
    def predict_category_and_priority(
        self,
        temat: str,
        opis: str,
    ) -> tuple[str, str, float]:
        return "Oprogramowanie", "Średni", 0.65


def test_predict_confidence_tier_low_and_medium() -> None:
    with TestClient(app) as client:
        saved = app.state.classifier
        clear_predict_rate_limits()
        try:
            app.state.classifier = _DummyClassifierLow()
            r_low = client.post("/predict/", json={"temat": "a", "opis": "b"})
            app.state.classifier = _DummyClassifierMedium()
            r_mid = client.post("/predict/", json={"temat": "a", "opis": "b"})
        finally:
            app.state.classifier = saved
    assert r_low.status_code == 200
    assert r_low.json()["confidence_tier"] == "low"
    assert r_mid.status_code == 200
    assert r_mid.json()["confidence_tier"] == "medium"


def test_predict_rate_limit_429(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_PREDICT_RATE_LIMIT_PER_MINUTE", "2")
    get_settings.cache_clear()
    clear_predict_rate_limits()
    with TestClient(app) as client:
        saved = app.state.classifier
        app.state.classifier = _DummyClassifier()
        try:
            assert client.post("/predict/", json={"temat": "a", "opis": "b"}).status_code == 200
            assert client.post("/predict/", json={"temat": "a", "opis": "c"}).status_code == 200
            r3 = client.post("/predict/", json={"temat": "a", "opis": "d"})
        finally:
            app.state.classifier = saved
    monkeypatch.delenv("API_PREDICT_RATE_LIMIT_PER_MINUTE", raising=False)
    get_settings.cache_clear()
    clear_predict_rate_limits()
    assert r3.status_code == 429
