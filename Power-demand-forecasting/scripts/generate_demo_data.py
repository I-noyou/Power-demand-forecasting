"""Generate explicitly labelled synthetic hourly demand data for local demonstration."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.core.config import get_settings


def main() -> None:
    settings = get_settings()
    rng = np.random.default_rng(settings.config["project"]["random_seed"])
    timestamps = pd.date_range("2024-01-01", periods=24 * 90, freq="h", tz=settings.timezone)
    state_profiles = {"State_A": 2600, "State_B": 1850, "State_C": 1350}
    records = []
    for index, state in enumerate(settings.states):
        base = state_profiles.get(state, 1500 + 300 * index)
        hour = timestamps.hour.to_numpy()
        day = timestamps.dayofweek.to_numpy()
        season = np.sin(2 * np.pi * timestamps.dayofyear.to_numpy() / 365)
        temperature = 29 + 7 * season + 4 * np.sin(2 * np.pi * (hour - 14) / 24) + rng.normal(0, 1.2, len(timestamps))
        load = (
            base
            + 280 * np.sin(2 * np.pi * (hour - 9) / 24)
            + 110 * np.where(day < 5, 1, -0.35)
            + 14 * (temperature - 28)
            + 80 * season
            + rng.normal(0, 38, len(timestamps))
        )
        for ts, demand, temp in zip(timestamps, load, temperature, strict=True):
            records.append({
                "timestamp": ts.isoformat(), "state": state, "demand_mw": round(max(50, demand), 2),
                "temperature_c": round(temp, 2), "humidity_pct": round(float(np.clip(70 - temp + rng.normal(0, 3), 20, 98)), 2),
                "rainfall_mm": round(float(max(0, rng.gamma(0.5, 1) - 0.4)), 2),
                "wind_speed_kmh": round(float(max(0, rng.normal(8, 2))), 2), "cloud_cover_pct": round(float(rng.uniform(10, 95)), 2),
                "apparent_temperature_c": round(temp + rng.normal(1, 0.8), 2),
                "data_classification": "DEMO / SYNTHETIC DATA — NOT ACTUAL NTPC OPERATIONAL DATA",
            })
    output = settings.path("raw_path")
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(output, index=False)
    print(f"Wrote {len(records)} synthetic demo records to {output}")


if __name__ == "__main__":
    main()
