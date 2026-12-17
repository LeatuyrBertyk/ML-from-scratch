"""Base classes and shared validation utilities for ml_from_scratch estimators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ml_from_scratch.metrics import accuracy_score, r2_score


def validate_features(X: ArrayLike) -> NDArray[np.float64]:
    """Convert feature input to a 2D float64 NumPy array."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(-1, 1)
    if X_arr.ndim != 2 or X_arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D feature array, got shape {X_arr.shape}.")
    return X_arr


def validate_targets(y: ArrayLike, n_samples: int) -> NDArray[Any]:
    """Convert target input to a 1D NumPy array and validate its length."""
    y_arr = np.asarray(y).ravel()
    if y_arr.shape[0] != n_samples:
        raise ValueError(
            f"Number of targets ({y_arr.shape[0]}) does not match number of samples ({n_samples})."
        )
    return y_arr


def add_bias_column(X: NDArray[np.float64]) -> NDArray[np.float64]:
    """Prepend a column of ones to a 2D feature matrix."""
    return np.hstack([np.ones((X.shape[0], 1), dtype=np.float64), X])


class BaseEstimator(ABC):
    """Abstract base class for all estimators in ml_from_scratch."""

    is_fitted_: bool = False

    def _check_is_fitted(self) -> None:
        if not self.is_fitted_:
            raise RuntimeError(
                f"{self.__class__.__name__} instance is not fitted yet. "
                "Call 'fit' before calling this method."
            )

    @abstractmethod
    def fit(self, X: ArrayLike, y: ArrayLike) -> BaseEstimator:
        """Fit the estimator to training data."""

    @abstractmethod
    def predict(self, X: ArrayLike) -> NDArray[Any]:
        """Generate predictions for input samples."""


class RegressorMixin:
    """Mixin providing default R^2 scoring for regression estimators."""

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """Return the coefficient of determination (R^2) of the prediction."""
        y_pred = self.predict(X)  # type: ignore[attr-defined]
        return float(r2_score(np.asarray(y, dtype=np.float64).ravel(), y_pred))


class ClassifierMixin:
    """Mixin providing default accuracy scoring for classification estimators."""

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """Return the mean classification accuracy on the given test data and labels."""
        y_pred = self.predict(X)  # type: ignore[attr-defined]
        return float(accuracy_score(np.asarray(y).ravel(), y_pred))
