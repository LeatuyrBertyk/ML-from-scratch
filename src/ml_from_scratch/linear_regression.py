"""Linear Regression implemented from scratch with Normal Equation and Mini-batch GD."""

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
from ml_from_scratch.metrics import mse


class LinearRegression(RegressorMixin, BaseEstimator):
    """Ordinary Least Squares (with optional L2 Ridge regularization).

    Supports both the exact closed-form Normal Equation and iterative
    Mini-batch Gradient Descent.

    Parameters
    ----------
    method : {"normal_equation", "gradient_descent"}, default="normal_equation"
        Optimization solver to use.
    learning_rate : float, default=0.01
        Step size for gradient descent.
    epochs : int, default=1000
        Number of passes over the training set for gradient descent.
    batch_size : int, default=32
        Mini-batch size for gradient descent. Use ``None`` for full-batch GD.
    l2_reg : float, default=0.0
        L2 regularization strength (Ridge penalty on non-bias weights).
    random_state : int | None, default=None
        Seed for reproducible mini-batch shuffling.
    """

    def __init__(
        self,
        method: Literal["normal_equation", "gradient_descent"] = "normal_equation",
        learning_rate: float = 0.01,
        epochs: int = 1000,
        batch_size: int | None = 32,
        l2_reg: float = 0.0,
        random_state: int | None = None,
    ) -> None:
        if method not in ("normal_equation", "gradient_descent"):
            raise ValueError(f"Unsupported method '{method}'.")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if epochs <= 0:
            raise ValueError("epochs must be positive.")
        if l2_reg < 0:
            raise ValueError("l2_reg must be non-negative.")

        self.method = method
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.l2_reg = l2_reg
        self.random_state = random_state

        self.coef_: NDArray[np.float64] = np.array([], dtype=np.float64)
        self.intercept_: float = 0.0
        self.history_: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        X_val: ArrayLike | None = None,
        y_val: ArrayLike | None = None,
    ) -> LinearRegression:
        """Fit linear model parameters to training data."""
        X_arr = validate_features(X)
        y_arr = np.asarray(validate_targets(y, X_arr.shape[0]), dtype=np.float64)
        X_b = add_bias_column(X_arr)
        n_samples, n_params = X_b.shape

        self.history_ = {"train_loss": [], "val_loss": []}

        if self.method == "normal_equation":
            reg_matrix = np.eye(n_params, dtype=np.float64) * self.l2_reg
            reg_matrix[0, 0] = 0.0  # Do not regularize bias
            theta = np.linalg.pinv(X_b.T @ X_b + reg_matrix) @ (X_b.T @ y_arr)
        else:
            theta = self._fit_gradient_descent(X_b, y_arr, X_val, y_val)

        self.intercept_ = float(theta[0])
        self.coef_ = theta[1:].copy()
        self.is_fitted_ = True
        return self

    def _fit_gradient_descent(
        self,
        X_b: NDArray[np.float64],
        y: NDArray[np.float64],
        X_val: ArrayLike | None,
        y_val: ArrayLike | None,
    ) -> NDArray[np.float64]:
        n_samples, n_params = X_b.shape
        batch_size = n_samples if self.batch_size is None else min(self.batch_size, n_samples)
        rng = np.random.default_rng(self.random_state)
        theta = np.zeros(n_params, dtype=np.float64)

        X_val_b = add_bias_column(validate_features(X_val)) if X_val is not None else None
        y_val_arr = (
            np.asarray(validate_targets(y_val, X_val_b.shape[0]), dtype=np.float64)
            if X_val_b is not None and y_val is not None
            else None
        )

        for _ in range(self.epochs):
            indices = rng.permutation(n_samples)
            X_shuf = X_b[indices]
            y_shuf = y[indices]

            for start in range(0, n_samples, batch_size):
                X_batch = X_shuf[start : start + batch_size]
                y_batch = y_shuf[start : start + batch_size]
                error = X_batch @ theta - y_batch

                reg_grad = self.l2_reg * theta
                reg_grad[0] = 0.0
                grad = (2.0 / len(y_batch)) * (X_batch.T @ error) + (2.0 / n_samples) * reg_grad
                theta -= self.learning_rate * grad

            self.history_["train_loss"].append(mse(y, X_b @ theta))
            if X_val_b is not None and y_val_arr is not None:
                self.history_["val_loss"].append(mse(y_val_arr, X_val_b @ theta))

        return theta

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Predict continuous targets for samples in ``X``."""
        self._check_is_fitted()
        X_arr = validate_features(X)
        return X_arr @ self.coef_ + self.intercept_
