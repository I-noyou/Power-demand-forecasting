"""Immutable local model artifacts and metadata registry."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib


def artifact_version(model_name: str) -> str:
    return f"{model_name}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"


def save_artifact(root: Path, model: Any, metadata: dict[str, Any]) -> dict[str, str]:
    version = metadata["model_version"]
    model_dir = root / "models" / "trained"
    metadata_dir = root / "models" / "metadata"
    model_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"{version}.joblib"
    metadata_path = metadata_dir / f"{version}.json"
    if model_path.exists() or metadata_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing model version: {version}")
    joblib.dump(model, model_path)
    metadata_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    return {"model_path": str(model_path), "metadata_path": str(metadata_path)}


def load_metadata(root: Path) -> list[dict[str, Any]]:
    directory = root / "models" / "metadata"
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(directory.glob("*.json"))]
