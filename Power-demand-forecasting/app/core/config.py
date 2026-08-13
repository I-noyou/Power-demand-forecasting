"""Typed project configuration loaded from YAML."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:  # Keep YAML support when PyYAML is installed; JSON is valid YAML and works as a fallback.
    import yaml
except ModuleNotFoundError:  # pragma: no cover - exercised only in minimal environments
    yaml = None


@dataclass(frozen=True)
class Settings:
    root_dir: Path
    config: dict[str, Any]

    @property
    def states(self) -> list[str]:
        return list(self.config["states"])

    @property
    def timezone(self) -> str:
        return str(self.config["project"]["timezone"])

    def path(self, key: str) -> Path:
        return self.root_dir / self.config["data"][key]


def get_settings() -> Settings:
    root_dir = Path(__file__).resolve().parents[2]
    config_name = os.getenv("POWER_FORECAST_CONFIG_PATH", "configs/base.yaml")
    config_path = root_dir / config_name
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) if yaml is not None else json.load(file)
    return Settings(root_dir=root_dir, config=config)
