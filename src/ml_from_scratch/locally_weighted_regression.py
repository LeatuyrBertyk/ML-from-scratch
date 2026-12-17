"""Locally Weighted Linear Regression (LOESS / LWR) implemented from scratch."""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ml_from_scratch.base import (
    BaseEstimator,
    RegressorMixin,
    add_bias_column,
    validate_features,
    validate_targets,
)


class LocallyWeightedRegression(RegressorMixin, BaseEstimator):
    """Non-parametric Locally Weighted Linear Regression.

    For each query point ``x``, fits a weighted linear model minimizing:

    .. math::
        L(\\theta) = \\sum_{i=1}^{m} w^{(i)} \\left(y^{(i)} - \\theta^\\top x^{(i)}\\right)^2

    where Gaussian weights are defined by squared Euclidean distance:

    .. math::
        w^{(i)} = \\exp\\left(-\\frac{\\|x^{(i)} - x\\|_2^2}{2\\tau^2}\\right).

    Parameters
    ----------
    tau : float, default=1.0
        Bandwidth parameter controlling the neighborhood width.
    method : {"closed_form", "gradient_descent"}, default="closed_form"
        Solver used at each query point.
    ridge : float, default=1e-8
        Small ridge stabilizer added to the weighted normal equation for numerical stability.
    learning_rate : float, default=0.01
        Step size when ``method="gradient_descent"``.
    epochs : int, default=500
        Number of iterations per query point when ``method="gradient_descent"``.
    """

    def __init__(
        self,
        tau: float = 1.0,
        method: Literal["closed_form", "gradient_descent"] = "closed_form",
        ridge: float = 1e-8,
        learning_rate: float = 0.01,
        epochs: int = 500,
    ) -> None:
        if tau <= 0:
            raise ValueError("Bandwidth tau must be positive.")
        if method not in ("closed_form", "gradient_descent"):
            raise ValueError(f"Unsupported method '{method}'.")

        self.tau = tau
        self.method = method
        self.ridge = ridge
        self.learning_rate = learning_rate
        self.epochs = epochs

        self._X_train: NDArray[np.float64] = np.array([], dtype=np.float64)
        self._X_train_b: NDArray[np.float64] = np.array([], dtype=np.float64)
        self._y_train: NDArray[np.float64] = np.array([], dtype=np.float64)

    def fit(self, X: ArrayLike, y: ArrayLike) -> LocallyWeightedRegression:
        """Store training samples (non-parametric lazy learner)."""
        self._X_train = validate_features(X)
        self._X_train_b = add_bias_column(self._X_train)
        self._y_train = np.asarray(validate_targets(y, self._X_train.shape[0]), dtype=np.float64)
        self.is_fitted_ = True
        return self

    def compute_weights(self, x_query: NDArray[np.float64]) -> NDArray[np.float64]:
        """Compute Gaussian kernel weights between all training points and ``x_query``."""
        sq_dists = np.sum((self._X_train - x_query) ** 2, axis=1)
        return np.exp(-sq_dists / (2.0 * self.tau**2))

    def _predict_single(self, x_query: NDArray[np.float64]) -> float:
        weights = self.compute_weights(x_query)
        x_query_b = np.concatenate([[1.0], x_query])

        if self.method == "closed_form":
            WX = self._X_train_b * weights[:, np.newaxis]
            reg = np.eye(self._X_train_b.shape[1], dtype=np.float64) * self.ridge
            theta = np.linalg.pinv(self._X_train_b.T @ WX + reg) @ (WX.T @ self._y_train)
        else:
            theta = np.zeros(self._X_train_b.shape[1], dtype=np.float64)
            w_sum = max(float(np.sum(weights)), 1e-12)
            for _ in range(self.epochs):
                errors = self._X_train_b @ theta - self._y_train
                grad = (2.0 / w_sum) * (self._X_train_b.T @ (weights * errors))
                theta -= self.learning_rate * grad

        return float(x_query_b @ theta)

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Predict targets for each query sample in ``X``."""
        self._check_is_fitted()
        X_query = validate_features(X)
        return np.array([self._predict_single(x) for x in X_query], dtype=np.float64)
