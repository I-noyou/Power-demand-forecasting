"""CSV ingestion with a stable canonical schema."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.quality import QualityReport, clean_demand_frame, validate_demand_frame


def ingest_csv(path: Path, frequency: str = "h") -> tuple[pd.DataFrame, QualityReport]:
    """Read, validate, and clean canonical state/timestamp/demand CSV data."""
    if not path.exists():
        raise FileNotFoundError(f"Input dataset was not found: {path}")
    raw = pd.read_csv(path)
    _, report = validate_demand_frame(raw, frequency=frequency)
    return clean_demand_frame(raw, frequency=frequency), report
