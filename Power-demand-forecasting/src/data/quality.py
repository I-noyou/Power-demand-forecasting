"""Data-quality checks for hourly electricity demand inputs."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {"timestamp", "state", "demand_mw"}
WEATHER_COLUMNS = {
    "temperature_c",
    "humidity_pct",
    "rainfall_mm",
    "wind_speed_kmh",
    "cloud_cover_pct",
    "apparent_temperature_c",
}


class DataValidationError(ValueError):
    """Raised when input data cannot be safely used."""


@dataclass
class QualityReport:
    row_count: int
    states: list[str]
    missing_timestamps: int = 0
    duplicate_timestamps: int = 0
    invalid_demand_values: int = 0
    negative_demand_values: int = 0
    abnormal_spikes: int = 0
    abnormal_drops: int = 0
    missing_weather_values: int = 0
    missing_state_values: int = 0
    inconsistent_intervals: int = 0
    timezone_inconsistencies: int = 0
    issues: list[str] = field(default_factory=list)

    @property
    def error_count(self) -> int:
        return (
            self.missing_timestamps
            + self.duplicate_timestamps
            + self.invalid_demand_values
            + self.negative_demand_values
            + self.missing_state_values
            + self.timezone_inconsistencies
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {"error_count": self.error_count}


def validate_demand_frame(
    frame: pd.DataFrame, frequency: str = "h", require_timezone: bool = True
) -> tuple[pd.DataFrame, QualityReport]:
    """Validate and normalize a demand frame without inventing observations."""
    missing_columns = REQUIRED_COLUMNS - set(frame.columns)
    if missing_columns:
        raise DataValidationError(f"Missing required columns: {sorted(missing_columns)}")
    if frame.empty:
        raise DataValidationError("Demand dataset is empty")

    data = frame.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    states = sorted(data["state"].dropna().astype(str).unique().tolist())
    report = QualityReport(row_count=len(data), states=states)
    report.missing_state_values = int(data["state"].isna().sum())
    report.timezone_inconsistencies = int(data["timestamp"].isna().sum())
    if require_timezone and getattr(data["timestamp"].dt, "tz", None) is None:
        report.timezone_inconsistencies += len(data)
        report.issues.append("timestamps are timezone-naive; expected timezone-aware values")
    data["demand_mw"] = pd.to_numeric(data["demand_mw"], errors="coerce")
    report.invalid_demand_values = int(data["demand_mw"].isna().sum())
    report.negative_demand_values = int((data["demand_mw"] < 0).sum())
    report.duplicate_timestamps = int(data.duplicated(["state", "timestamp"]).sum())
    report.missing_weather_values = int(
        data[[c for c in WEATHER_COLUMNS if c in data]].isna().sum().sum()
    )

    valid = data.dropna(subset=["timestamp", "state", "demand_mw"]).copy()
    valid = valid[valid["demand_mw"] >= 0].sort_values(["state", "timestamp"])
    for _, group in valid.groupby("state", observed=True):
        expected = pd.date_range(group["timestamp"].min(), group["timestamp"].max(), freq=frequency)
        report.missing_timestamps += max(0, len(expected) - group["timestamp"].nunique())
        diffs = group["timestamp"].drop_duplicates().sort_values().diff().dropna()
        expected_delta = pd.Timedelta(1, unit=frequency)
        report.inconsistent_intervals += int((diffs != expected_delta).sum())
        changes = group["demand_mw"].pct_change().replace([np.inf, -np.inf], np.nan)
        report.abnormal_spikes += int((changes > 0.50).sum())
        report.abnormal_drops += int((changes < -0.50).sum())
    if report.error_count:
        report.issues.append("Input contains validation errors; invalid records were excluded from clean output.")
    return valid, report


def clean_demand_frame(frame: pd.DataFrame, frequency: str = "h") -> pd.DataFrame:
    """Deduplicate and fill only short interior demand gaps (up to three hours)."""
    valid, _ = validate_demand_frame(frame, frequency=frequency)
    valid = valid.drop_duplicates(["state", "timestamp"], keep="last")
    outputs: list[pd.DataFrame] = []
    for state, group in valid.groupby("state", observed=True):
        group = group.set_index("timestamp").sort_index()
        aligned = group.asfreq(frequency)
        aligned["state"] = state
        # Demand is filled only for short internal telemetry gaps; long gaps remain absent.
        aligned["demand_mw"] = aligned["demand_mw"].interpolate(
            method="time", limit=3, limit_area="inside"
        )
        outputs.append(aligned.reset_index().dropna(subset=["demand_mw"]))
    return pd.concat(outputs, ignore_index=True).sort_values(["state", "timestamp"])
