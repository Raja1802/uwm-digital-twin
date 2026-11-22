"""UWM v3 Baselines: Data-Driven Machine Learning Models.

Trains JAX Pure MLP and LightGBM models on identical dataset splits to benchmark against PINN.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np


class LightGBMBaseline:
    """LightGBM gradient-boosted decision tree baseline."""

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        min_child_samples: int = 10,
        **kwargs,
    ) -> None:
        self.model = lgb.LGBMRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            min_child_samples=min_child_samples,
            random_state=42,
            verbosity=-1,
            **kwargs,
        )

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> None:
        self.model.fit(x_train, y_train.ravel())

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict(x)[:, None]


class LinearBaseline:
    """Ordinary least-squares linear regression reference baseline."""

    def __init__(self) -> None:
        self.weights: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        x_bias = np.hstack([np.ones((x.shape[0], 1)), x])
        self.weights = np.linalg.pinv(x_bias) @ y

    def predict(self, x: np.ndarray) -> np.ndarray:
        x_bias = np.hstack([np.ones((x.shape[0], 1)), x])
        return x_bias @ self.weights
