"""API-facing artifact repository and forecasting facade."""
from __future__ import annotations

import json
from typing import Any

import joblib
import pandas as pd

from app.core.config import Settings
from src.forecasting.service import ModelBundle, recursive_forecast


class ForecastService:
    def __init__(self, settings: Settings):
        self.settings = settings

    def _metadata(self) -> list[dict[str, Any]]:
        directory = self.settings.root_dir / "models" / "metadata"
        return [json.loads(path.read_text(encoding="utf-8")) for path in directory.glob("*.json")]

    def models(self) -> list[dict[str, Any]]:
        return sorted(self._metadata(), key=lambda item: item["training_date"], reverse=True)

    def _metadata_for_state(self, state: str) -> dict[str, Any]:
        candidates = [item for item in self._metadata() if item.get("state") == state]
        if not candidates:
            raise LookupError(f"No trained model is available for state '{state}'")
        return max(candidates, key=lambda item: item["training_date"])

    def forecast(self, state: str, horizon_hours: int) -> pd.DataFrame:
        allowed = self.settings.config["forecast"]["allowed_horizons_hours"]
        if horizon_hours not in allowed:
            raise ValueError(f"Unsupported horizon {horizon_hours}; allowed hours are {allowed}")
        metadata = self._metadata_for_state(state)
        bundle_path = self.settings.root_dir / "models" / "trained" / f"{metadata['model_version']}.joblib"
        if not bundle_path.exists():
            raise FileNotFoundError(f"Model artifact is missing for version {metadata['model_version']}")
        bundle: ModelBundle = joblib.load(bundle_path)
        history_path = self.settings.path("processed_path")
        if not history_path.exists():
            raise FileNotFoundError("Processed data is unavailable; run the training pipeline first")
        history = pd.read_csv(history_path, parse_dates=["timestamp"])
        return recursive_forecast(bundle, history, horizon_hours)

    def quality_report(self) -> dict[str, Any]:
        path = self.settings.root_dir / "artifacts" / "data_quality_report.json"
        if not path.exists():
            raise FileNotFoundError("Data-quality report is unavailable; run training first")
        return json.loads(path.read_text(encoding="utf-8"))

    def comparison(self) -> list[dict[str, Any]]:
        path = self.settings.root_dir / "artifacts" / "model_comparison.csv"
        if not path.exists():
            raise FileNotFoundError("Model comparison report is unavailable; run training first")
        return pd.read_csv(path).to_dict(orient="records")

    def history(
        self, states: list[str] | None = None, start: str | None = None, end: str | None = None
    ) -> pd.DataFrame:
        """Return canonical processed observations for dashboard/API consumers.

        This is deliberately read-only: feature generation and forecasting remain in
        the domain services rather than being duplicated in Streamlit.
        """
        path = self.settings.path("processed_path")
        if not path.exists():
            raise FileNotFoundError("Processed data is unavailable; run training first")
        history = pd.read_csv(path, parse_dates=["timestamp"])

        def _coerce_bound(raw: str, name: str) -> pd.Timestamp:
            try:
                bound = pd.Timestamp(raw)
            except Exception as exc:  # pragma: no cover - parser exceptions vary by pandas version
                raise ValueError(f"Invalid '{name}' datetime: {raw}") from exc
            series_tz = history["timestamp"].dt.tz
            if series_tz is not None and bound.tzinfo is None:
                return bound.tz_localize(series_tz)
            if series_tz is None and bound.tzinfo is not None:
                return bound.tz_localize(None)
            return bound

        if states:
            history = history[history["state"].isin(states)]
        if start:
            start_bound = _coerce_bound(start, "start")
            history = history[history["timestamp"] >= start_bound]
        if end:
            end_bound = _coerce_bound(end, "end")
            history = history[history["timestamp"] <= end_bound]
            if start and start_bound > end_bound:
                raise ValueError("Invalid date range: 'start' must be less than or equal to 'end'")
        return history.sort_values(["state", "timestamp"])
