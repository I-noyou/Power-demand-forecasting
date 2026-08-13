from __future__ import annotations

import pandas as pd
import pytest

from src.data.quality import DataValidationError, validate_demand_frame


def frame() -> pd.DataFrame:
    return pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=3, freq="h", tz="Asia/Kolkata"), "state": ["State_A"] * 3, "demand_mw": [100, 110, 120]})


def test_negative_demand_is_reported() -> None:
    data = frame()
    data.loc[1, "demand_mw"] = -1
    _, report = validate_demand_frame(data)
    assert report.negative_demand_values == 1


def test_duplicate_timestamp_is_reported() -> None:
    data = pd.concat([frame(), frame().iloc[[0]]], ignore_index=True)
    _, report = validate_demand_frame(data)
    assert report.duplicate_timestamps == 1


def test_empty_data_is_rejected() -> None:
    with pytest.raises(DataValidationError, match="empty"):
        validate_demand_frame(pd.DataFrame(columns=["timestamp", "state", "demand_mw"]))
