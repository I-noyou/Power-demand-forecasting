"""Lightweight, interpretable distribution drift checks."""
from __future__ import annotations

import pandas as pd


def mean_shift_report(reference: pd.Series, current: pd.Series, threshold: float = 3.0) -> dict[str, float | bool]:
    baseline_std = float(reference.std(ddof=1))
    zscore = 0.0 if baseline_std == 0 else abs(float(current.mean() - reference.mean()) / baseline_std)
    return {
        "reference_mean": float(reference.mean()),
        "current_mean": float(current.mean()),
        "mean_shift_zscore": zscore,
        "drift_detected": zscore > threshold,
    }
