"""Robust metrics for electricity-demand forecasting."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def calculate_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    error = actual - predicted
    denominator = np.maximum(np.abs(actual), 1e-6)
    smape_denom = np.maximum(np.abs(actual) + np.abs(predicted), 1e-6)
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "mape": float(np.mean(np.abs(error) / denominator) * 100),
        "smape": float(np.mean(2 * np.abs(error) / smape_denom) * 100),
        "wape": float(np.sum(np.abs(error)) / max(np.sum(np.abs(actual)), 1e-6)),
        "r2": float(r2_score(actual, predicted)) if len(actual) > 1 else float("nan"),
    }
