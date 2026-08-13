"""Versioned FastAPI routes."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from app.schemas.forecast import ForecastRequest, ForecastResponse

router = APIRouter(prefix="/api/v1", tags=["forecasting"])


def service(request: Request):
    return request.app.state.forecasting_service


@router.get("/states")
def list_states(request: Request) -> dict:
    return {"states": request.app.state.settings.states}


@router.get("/models")
def list_models(request: Request) -> dict:
    return {"models": service(request).models()}


@router.get("/history")
def history(request: Request, states: str | None = None, start: str | None = None, end: str | None = None) -> dict:
    requested_states = [item.strip() for item in states.split(",") if item.strip()] if states else None
    configured = set(request.app.state.settings.states)
    if requested_states and any(item not in configured for item in requested_states):
        raise HTTPException(status_code=404, detail={"code": "STATE_NOT_FOUND", "message": "Unknown configured state"})
    try:
        data = service(request).history(requested_states, start, end).copy()
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=422, detail={"code": "HISTORY_UNAVAILABLE", "message": str(exc)}) from exc
    data["timestamp"] = data["timestamp"].astype(str)
    return {"records": data.to_dict(orient="records"), "count": len(data)}


@router.get("/forecast", response_model=ForecastResponse)
@router.get("/forecast/{state}", response_model=ForecastResponse)
def get_forecast(request: Request, state: str, horizon_hours: int = 24) -> dict:
    return _forecast(request, ForecastRequest(state=state, horizon_hours=horizon_hours))


@router.post("/forecast", response_model=ForecastResponse)
def create_forecast(request: Request, payload: ForecastRequest) -> dict:
    return _forecast(request, payload)


def _forecast(request: Request, payload: ForecastRequest) -> dict:
    if payload.state not in request.app.state.settings.states:
        raise HTTPException(status_code=404, detail={"code": "STATE_NOT_FOUND", "message": "Unknown configured state"})
    try:
        forecast = service(request).forecast(payload.state, payload.horizon_hours)
    except (ValueError, LookupError, FileNotFoundError) as exc:
        raise HTTPException(status_code=422, detail={"code": "FORECAST_UNAVAILABLE", "message": str(exc)}) from exc
    return {
        "state": payload.state,
        "horizon_hours": payload.horizon_hours,
        "model_version": str(forecast["model_version"].iloc[0]),
        "interval_method": "absolute residual quantile from chronological test holdout; empirical, not a formal statistical confidence interval",
        "forecasts": forecast.to_dict(orient="records"),
    }


@router.get("/metrics")
def metrics(request: Request) -> dict:
    try:
        return {"comparison": service(request).comparison()}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail={"code": "METRICS_UNAVAILABLE", "message": str(exc)}) from exc


@router.get("/data-quality")
def data_quality(request: Request) -> dict:
    try:
        return service(request).quality_report()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail={"code": "QUALITY_UNAVAILABLE", "message": str(exc)}) from exc


@router.get("/model-info")
def model_info(request: Request) -> dict:
    return {"models": service(request).models(), "dataset_classification": "DEMO / SYNTHETIC DATA — NOT ACTUAL NTPC OPERATIONAL DATA"}
