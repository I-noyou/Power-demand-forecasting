"""Chronological and expanding-window splits; never randomize time series."""
from __future__ import annotations

import pandas as pd


def chronological_split(
    frame: pd.DataFrame, train_fraction: float, validation_fraction: float
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ordered = frame.sort_values("timestamp").reset_index(drop=True)
    train_end = int(len(ordered) * train_fraction)
    validation_end = train_end + int(len(ordered) * validation_fraction)
    return ordered.iloc[:train_end], ordered.iloc[train_end:validation_end], ordered.iloc[validation_end:]


def expanding_windows(
    frame: pd.DataFrame, initial_train_size: int, horizon: int, windows: int
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    ordered = frame.sort_values("timestamp").reset_index(drop=True)
    result: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    for index in range(windows):
        train_end = initial_train_size + index * horizon
        test_end = train_end + horizon
        if test_end > len(ordered):
            break
        result.append((ordered.iloc[:train_end], ordered.iloc[train_end:test_end]))
    return result
