"""Training and recursive multi-horizon forecast service."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.metrics import calculate_metrics
from src.evaluation.splits import chronological_split, expanding_windows
from src.features.engineering import add_features, feature_columns
from src.models.candidates import FittedModel, build_candidate


@dataclass
class ModelBundle:
    model: FittedModel
    state: str
    features: list[str]
    residual_quantile: float
    model_version: str
    training_end: str
    metrics: dict[str, float]
    importance: dict[str, float]


def recursive_forecast(bundle: ModelBundle, history: pd.DataFrame, horizon_hours: int) -> pd.DataFrame:
    """Forecast recursively, so later horizons never use known future demand."""
    if horizon_hours < 1:
        raise ValueError("Forecast horizon must be at least one hour")
    state_history = history[history["state"] == bundle.state].copy().sort_values("timestamp")
    if state_history.empty:
        raise ValueError(f"No history is available for state '{bundle.state}'")
    records: list[dict[str, Any]] = []
    generated_at = datetime.now(timezone.utc)
    working = state_history[["timestamp", "state", "demand_mw"]].copy()
    for _ in range(horizon_hours):
        next_timestamp = working["timestamp"].iloc[-1] + pd.Timedelta(hours=1)
        candidate = pd.concat(
            [working, pd.DataFrame([{ "timestamp": next_timestamp, "state": bundle.state, "demand_mw": np.nan }])],
            ignore_index=True,
        )
        features = add_features(candidate, drop_na=False).iloc[[-1]]
        if features[bundle.features].isna().any(axis=None):
            raise ValueError("Insufficient historical data for configured lag features")
        prediction = max(0.0, float(bundle.model.predict(features[bundle.features])[0]))
        records.append(
            {
                "timestamp": next_timestamp,
                "state": bundle.state,
                "forecast_mw": prediction,
                "lower_mw": max(0.0, prediction - bundle.residual_quantile),
                "upper_mw": prediction + bundle.residual_quantile,
                "model_version": bundle.model_version,
                "forecast_generated_at": generated_at,
            }
        )
        working.loc[len(working)] = [next_timestamp, bundle.state, prediction]
        # The widest feature is the 30-day (720-hour) trend. Retain a small buffer
        # rather than repeatedly engineering features over an unbounded history.
        if len(working) > 800:
            working = working.iloc[-800:].reset_index(drop=True)
    return pd.DataFrame(records)


def _evaluate_recursive(model: FittedModel, features: list[str], train: pd.DataFrame, test: pd.DataFrame, state: str) -> dict[str, float]:
    version = "evaluation"
    bundle = ModelBundle(model, state, features, 0.0, version, "", {}, {})
    history = train[["timestamp", "state", "demand_mw"]]
    predicted = recursive_forecast(bundle, history, len(test))["forecast_mw"].to_numpy()
    return calculate_metrics(test["demand_mw"].to_numpy(), predicted)


def train_state_models(clean_data: pd.DataFrame, state: str, config: dict[str, Any]) -> tuple[ModelBundle, pd.DataFrame]:
    """Use chronological holdout plus expanding-window validation to select a model."""
    raw_state = clean_data[clean_data["state"] == state].copy().sort_values("timestamp")
    minimum = int(config["data"]["minimum_history_hours"])
    if len(raw_state) < minimum:
        raise ValueError(f"State '{state}' has {len(raw_state)} hours; {minimum} are required")
    featured = add_features(raw_state)
    train, validation, test = chronological_split(
        featured, config["evaluation"]["train_fraction"], config["evaluation"]["validation_fraction"]
    )
    features = feature_columns()
    comparisons: list[dict[str, Any]] = []
    best_model: FittedModel | None = None
    best_metrics: dict[str, float] | None = None
    selection_metric = config["models"]["selection_metric"]
    for name in config["models"]["candidates"]:
        candidate = build_candidate(name, config).fit(train, features)
        metrics = _evaluate_recursive(candidate, features, train, validation, state)
        comparisons.append({"model": name, "split": "validation", **metrics})
        if best_metrics is None or metrics[selection_metric] < best_metrics[selection_metric]:
            best_model, best_metrics = candidate, metrics
    assert best_model is not None and best_metrics is not None
    # Holdout test is untouched during selection. Refit only after its result is recorded.
    test_metrics = _evaluate_recursive(best_model, features, train, test, state)
    comparisons.append({"model": best_model.name, "split": "test", **test_metrics})
    residuals = np.abs(test["demand_mw"].to_numpy() - recursive_forecast(
        ModelBundle(best_model, state, features, 0.0, "evaluation", "", {}, {}),
        train[["timestamp", "state", "demand_mw"]], len(test),
    )["forecast_mw"].to_numpy())
    refit_data = pd.concat([train, validation, test], ignore_index=True)
    final_model = build_candidate(best_model.name, config).fit(refit_data, features)
    bundle = ModelBundle(
        model=final_model,
        state=state,
        features=features,
        residual_quantile=float(np.quantile(residuals, config["forecast"]["interval_coverage"])),
        model_version="",
        training_end=str(raw_state["timestamp"].max()),
        metrics=test_metrics,
        importance=dict(sorted(final_model.importance(features).items(), key=lambda item: item[1], reverse=True)),
    )
    return bundle, pd.DataFrame(comparisons)


def build_expanding_window_summary(frame: pd.DataFrame, config: dict[str, Any]) -> int:
    """Validate that configured walk-forward windows are feasible for the series."""
    windows = expanding_windows(
        frame,
        config["evaluation"]["min_train_hours"],
        config["evaluation"]["validation_horizon_hours"],
        config["evaluation"]["validation_windows"],
    )
    return len(windows)
