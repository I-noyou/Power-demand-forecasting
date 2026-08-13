"""Feature generation using only information available before each timestamp."""
from __future__ import annotations

import pandas as pd


def feature_columns() -> list[str]:
    calendar = [
        "hour", "minute", "day", "day_of_week", "week_of_year", "month", "quarter", "year",
        "day_of_year", "is_weekend", "is_working_day", "daily_trend", "weekly_trend", "monthly_trend",
    ]
    lags = [f"lag_{lag}" for lag in [1, 2, 3, 6, 12, 24, 48, 72, 168]]
    rolling = [
        "rolling_mean_3", "rolling_mean_6", "rolling_mean_12", "rolling_mean_24", "rolling_mean_48",
        "rolling_std_24", "rolling_min_24", "rolling_max_24", "rolling_mean_168",
    ]
    return calendar + lags + rolling


def add_features(frame: pd.DataFrame, drop_na: bool = True) -> pd.DataFrame:
    """Add calendar, lag, and past-only rolling features per state.

    Weather is deliberately excluded from the model feature set until a forecast-available
    weather source is configured; observed future weather would leak information.
    """
    data = frame.copy().sort_values(["state", "timestamp"])
    timestamp = pd.to_datetime(data["timestamp"])
    data["hour"] = timestamp.dt.hour
    data["minute"] = timestamp.dt.minute
    data["day"] = timestamp.dt.day
    data["day_of_week"] = timestamp.dt.dayofweek
    data["week_of_year"] = timestamp.dt.isocalendar().week.astype(int)
    data["month"] = timestamp.dt.month
    data["quarter"] = timestamp.dt.quarter
    data["year"] = timestamp.dt.year
    data["day_of_year"] = timestamp.dt.dayofyear
    data["is_weekend"] = (data["day_of_week"] >= 5).astype(int)
    data["is_working_day"] = 1 - data["is_weekend"]
    group = data.groupby("state", observed=True)["demand_mw"]
    for lag in [1, 2, 3, 6, 12, 24, 48, 72, 168]:
        data[f"lag_{lag}"] = group.shift(lag)
    for window in [3, 6, 12, 24, 48, 168]:
        data[f"rolling_mean_{window}"] = group.transform(
            lambda series: series.shift(1).rolling(window, min_periods=window).mean()
        )
    data["rolling_std_24"] = group.transform(
        lambda series: series.shift(1).rolling(24, min_periods=24).std()
    )
    data["rolling_min_24"] = group.transform(
        lambda series: series.shift(1).rolling(24, min_periods=24).min()
    )
    data["rolling_max_24"] = group.transform(
        lambda series: series.shift(1).rolling(24, min_periods=24).max()
    )
    data["daily_trend"] = data["lag_1"] - data["lag_24"]
    data["weekly_trend"] = data["lag_1"] - data["lag_168"]
    data["monthly_trend"] = data["lag_1"] - data.groupby("state", observed=True)["lag_1"].shift(24 * 30)
    return data.dropna(subset=feature_columns() if drop_na else []) if drop_na else data
