from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app


def test_health_endpoint() -> None:
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_unknown_state_returns_structured_error() -> None:
    with TestClient(app) as client:
        response = client.get("/api/v1/forecast/Unknown_State?horizon_hours=24")
    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "STATE_NOT_FOUND"


def test_history_invalid_start_returns_structured_error() -> None:
    with TestClient(app) as client:
        response = client.get("/api/v1/history?start=not-a-date")
    assert response.status_code == 422
    payload = response.json()
    assert payload["detail"]["code"] == "HISTORY_UNAVAILABLE"


def test_history_naive_date_range_returns_empty_dataset() -> None:
    with TestClient(app) as client:
        response = client.get("/api/v1/history?states=State_A&start=1900-01-01&end=1900-01-02")
    assert response.status_code == 200
    payload = response.json()
    assert payload["count"] == 0
    assert payload["records"] == []
