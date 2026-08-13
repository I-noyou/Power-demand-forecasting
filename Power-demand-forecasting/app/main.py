"""FastAPI entry point."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.services.forecasting import ForecastService

configure_logging()
logger = logging.getLogger(__name__)
settings = get_settings()


@asynccontextmanager
async def lifespan(_: FastAPI):
    logger.info("application_started environment=development")
    yield


app = FastAPI(title=settings.config["project"]["name"], version="0.1.0", lifespan=lifespan)
app.state.settings = settings
app.state.forecasting_service = ForecastService(settings)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:8501"], allow_methods=["GET", "POST"], allow_headers=["*"])
app.include_router(router)


@app.exception_handler(Exception)
async def unexpected_exception(_: Request, exc: Exception) -> JSONResponse:
    logger.exception("unexpected_api_error")
    return JSONResponse(status_code=500, content={"detail": {"code": "INTERNAL_ERROR", "message": "Unexpected server error"}})


@app.get("/health", tags=["system"])
def health() -> dict:
    return {"status": "ok", "service": "power-demand-forecasting", "data_classification": "DEMO / SYNTHETIC DATA — NOT ACTUAL NTPC OPERATIONAL DATA"}
