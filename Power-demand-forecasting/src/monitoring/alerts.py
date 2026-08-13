"""Alert decisions with external delivery intentionally disabled by default."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Alert:
    level: str
    code: str
    message: str


def evaluate_forecast_peak(forecast: pd.DataFrame, threshold_mw: float) -> list[Alert]:
    if forecast.empty or forecast["forecast_mw"].max() <= threshold_mw:
        return []
    peak = float(forecast["forecast_mw"].max())
    return [Alert("warning", "FORECAST_PEAK", f"Forecast peak {peak:.1f} MW exceeds {threshold_mw:.1f} MW")]
