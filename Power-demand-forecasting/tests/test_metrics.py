from __future__ import annotations

import numpy as np

from src.evaluation.metrics import calculate_metrics


def test_metrics_handle_zero_demand() -> None:
    metrics = calculate_metrics(np.array([0.0, 10.0]), np.array([1.0, 10.0]))
    assert np.isfinite(metrics["mape"])
    assert metrics["mae"] == 0.5
