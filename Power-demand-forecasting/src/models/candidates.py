"""Baseline and sklearn candidate models."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression


class FittedModel(Protocol):
    name: str

    def fit(self, frame: pd.DataFrame, features: list[str]) -> "FittedModel": ...

    def predict(self, features: pd.DataFrame) -> np.ndarray: ...

    def importance(self, feature_names: list[str]) -> dict[str, float]: ...


@dataclass
class BaselineModel:
    name: str
    seasonal_period: int = 168
    moving_average_window: int = 24

    def fit(self, frame: pd.DataFrame, features: list[str]) -> "BaselineModel":
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        if self.name == "naive":
            return features["lag_1"].to_numpy()
        if self.name == "seasonal_naive":
            return features["lag_168"].to_numpy()
        return features[f"rolling_mean_{self.moving_average_window}"].to_numpy()

    def importance(self, feature_names: list[str]) -> dict[str, float]:
        driver = {"naive": "lag_1", "seasonal_naive": "lag_168"}.get(
            self.name, f"rolling_mean_{self.moving_average_window}"
        )
        return {driver: 1.0}


@dataclass
class SklearnModel:
    name: str
    random_seed: int = 42
    estimators: int = 150
    estimator: object | None = None

    def fit(self, frame: pd.DataFrame, features: list[str]) -> "SklearnModel":
        if self.name == "linear_regression":
            self.estimator = LinearRegression()
        elif self.name == "random_forest":
            self.estimator = RandomForestRegressor(
                n_estimators=self.estimators,
                min_samples_leaf=2,
                n_jobs=-1,
                random_state=self.random_seed,
            )
        else:
            raise ValueError(f"Unsupported sklearn model: {self.name}")
        self.estimator.fit(frame[features], frame["demand_mw"])
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        if self.estimator is None:
            raise RuntimeError("Model has not been fitted")
        return self.estimator.predict(features)

    def importance(self, feature_names: list[str]) -> dict[str, float]:
        if self.estimator is None:
            return {}
        if hasattr(self.estimator, "feature_importances_"):
            values = self.estimator.feature_importances_
        else:
            values = np.abs(self.estimator.coef_)
        return {name: float(value) for name, value in zip(feature_names, values, strict=True)}


def build_candidate(name: str, config: dict) -> FittedModel:
    if name in {"naive", "seasonal_naive", "moving_average"}:
        return BaselineModel(
            name=name,
            seasonal_period=config["models"]["seasonal_period"],
            moving_average_window=config["models"]["moving_average_window"],
        )
    return SklearnModel(
        name=name,
        random_seed=config["project"]["random_seed"],
        estimators=config["models"]["random_forest_estimators"],
    )
