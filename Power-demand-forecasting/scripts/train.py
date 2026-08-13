"""Reproducible training entry point for all configured states."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.core.config import get_settings
from app.core.logging import configure_logging
from src.data.ingestion import ingest_csv
from src.forecasting.artifacts import artifact_version, save_artifact
from src.forecasting.service import build_expanding_window_summary, train_state_models


def main() -> None:
    configure_logging()
    logger = logging.getLogger(__name__)
    settings = get_settings()
    clean, quality = ingest_csv(settings.path("raw_path"), settings.config["data"]["frequency"])
    settings.path("processed_path").parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(settings.path("processed_path"), index=False)
    report_path = settings.root_dir / "artifacts" / "data_quality_report.json"
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text(json.dumps(quality.to_dict(), indent=2), encoding="utf-8")
    all_comparisons = []
    for state in settings.states:
        logger.info("training state=%s", state)
        bundle, comparison = train_state_models(clean, state, settings.config)
        bundle.model_version = artifact_version(f"{bundle.model.name}_{state.lower()}")
        metadata = {
            "model_name": bundle.model.name,
            "model_version": bundle.model_version,
            "state": state,
            "training_date": datetime.now(timezone.utc).isoformat(),
            "dataset_version": settings.config["project"]["dataset_version"],
            "feature_version": settings.config["project"]["feature_version"],
            "features": bundle.features,
            "hyperparameters": settings.config["models"],
            "evaluation_metrics": bundle.metrics,
            "training_period": {"end": bundle.training_end},
            "test_period": "chronological holdout; see comparison report",
            "prediction_interval": {
                "method": "absolute residual quantile from chronological test holdout",
                "coverage_target": settings.config["forecast"]["interval_coverage"],
                "half_width_mw": bundle.residual_quantile,
            },
            "feature_importance": bundle.importance,
            "walk_forward_windows_feasible": build_expanding_window_summary(clean[clean["state"] == state], settings.config),
            "data_classification": "DEMO / SYNTHETIC DATA — NOT ACTUAL NTPC OPERATIONAL DATA",
        }
        save_artifact(settings.root_dir, bundle, metadata)
        comparison["state"] = state
        all_comparisons.append(comparison)
    comparisons = pd.concat(all_comparisons, ignore_index=True)
    comparisons.to_csv(settings.root_dir / "artifacts" / "model_comparison.csv", index=False)
    logger.info("training completed states=%s", len(settings.states))


if __name__ == "__main__":
    main()
