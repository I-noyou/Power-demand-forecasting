"""Request and response contracts for forecast endpoints."""
from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field, field_validator


class ForecastRequest(BaseModel):
    state: str = Field(min_length=1, max_length=100)
    horizon_hours: int = Field(default=24, ge=1, le=720)

    @field_validator("state")
    @classmethod
    def normalize_state(cls, value: str) -> str:
        return value.strip()


class ForecastPoint(BaseModel):
    timestamp: datetime
    state: str
    forecast_mw: float
    lower_mw: float
    upper_mw: float
    model_version: str
    forecast_generated_at: datetime


class ForecastResponse(BaseModel):
    state: str
    horizon_hours: int
    model_version: str
    interval_method: str
    forecasts: list[ForecastPoint]
