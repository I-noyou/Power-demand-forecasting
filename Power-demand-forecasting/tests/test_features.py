from __future__ import annotations

import pandas as pd

from src.features.engineering import add_features


def test_lags_do_not_use_current_or_future_demand() -> None:
    data = pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=200, freq="h", tz="Asia/Kolkata"), "state": "State_A", "demand_mw": range(200)})
    featured = add_features(data, drop_na=False)
    row = featured.iloc[168]
    assert row["lag_1"] == row["demand_mw"] - 1
    assert row["lag_24"] == row["demand_mw"] - 24
