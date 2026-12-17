"""Linear Support Vector Machine (Soft-Margin Primal Hinge Loss) from scratch."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ml_from_scratch.base import (
    BaseEstimator,
    ClassifierMixin,
    validate_features,
    validate_targets,
)


class LinearSVM(ClassifierMixin, BaseEstimator):
    """Binary Linear Support Vector Machine trained via mini-batch subgradient descent.

    Minimizes the L2-regularized soft-margin hinge loss objective:

    .. math::
        J(w, b) = \\frac{1}{2}\\|w\\|_2^2 + \\frac{C}{m} \\sum_{i=1}^{m}
        \\max\\left(0, 1 - y^{(i)}\\left(w^\\top x^{(i)} + b\\right)\\right)

    where :math:`y^{(i)} \\in \\{-1, +1\\}`.

    Parameters
    ----------
    C : float, default=1.0
        Regularization parameter controlling the penalty on margin violations.
    learning_rate : float, default=0.01
        Base step size for subgradient descent.
    epochs : int, default=1000
        Number of passes over the training dataset.
    batch_size : int | None, default=32
        Mini-batch size. Use ``None`` for full-batch subgradient descent.
    random_state : int | None, default=None
        Seed for reproducible mini-batch shuffling.
    """

    def __init__(
        self,
        C: float = 1.0,
        learning_rate: float = 0.01,
        epochs: int = 1000,
        batch_size: int | None = 32,
        random_state: int | None = None,
    ) -> None:
        if C <= 0:
            raise ValueError("C must be positive.")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if epochs <= 0:
            raise ValueError("epochs must be positive.")

        self.C = C
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state

        self.coef_: NDArray[np.float64] = np.array([], dtype=np.float64)
        self.intercept_: float = 0.0
        self.classes_: NDArray[np.int64] = np.array([0, 1], dtype=np.int64)
        self.history_: dict[str, list[float]] = {"loss": []}

    def _compute_objective(
        self,
        X: NDArray[np.float64],
        y_signed: NDArray[np.float64],
        w: NDArray[np.float64],
        b: float,
    ) -> float:
        margins = 1.0 - y_signed * (X @ w + b)
        hinge = np.maximum(0.0, margins)
        return float(0.5 * np.dot(w, w) + self.C * np.mean(hinge))

    def fit(self, X: ArrayLike, y: ArrayLike) -> LinearSVM:
        """Fit linear SVM hyperplane parameters ``coef_`` and ``intercept_``."""
        X_arr = validate_features(X)
        y_raw = validate_targets(y, X_arr.shape[0])
        unique_classes = np.unique(y_raw)
        if len(unique_classes) != 2:
            raise ValueError(f"LinearSVM requires exactly 2 classes, got {len(unique_classes)}.")

        self.classes_ = unique_classes
        y_signed = np.where(y_raw == self.classes_[1], 1.0, -1.0)

        n_samples, n_features = X_arr.shape
        batch_size = n_samples if self.batch_size is None else min(self.batch_size, n_samples)
        rng = np.random.default_rng(self.random_state)

        w = np.zeros(n_features, dtype=np.float64)
        b = 0.0
        self.history_ = {"loss": []}

        for epoch in range(self.epochs):
            # Gentle inverse-time decay for smoother convergence near the optimum
            lr = self.learning_rate / (1.0 + 0.001 * epoch)
            indices = rng.permutation(n_samples)
            X_shuf = X_arr[indices]
            y_shuf = y_signed[indices]

            for start in range(0, n_samples, batch_size):
                X_batch = X_shuf[start : start + batch_size]
                y_batch = y_shuf[start : start + batch_size]
                bs = len(y_batch)

                margins = y_batch * (X_batch @ w + b)
                violated = margins < 1.0

                if np.any(violated):
                    grad_w = w - (self.C / bs) * (X_batch[violated].T @ y_batch[violated])
                    grad_b = -(self.C / bs) * float(np.sum(y_batch[violated]))
                else:
                    grad_w = w
                    grad_b = 0.0

                w -= lr * grad_w
                b -= lr * grad_b

            self.history_["loss"].append(self._compute_objective(X_arr, y_signed, w, b))

        self.coef_ = w.copy()
        self.intercept_ = float(b)
        self.is_fitted_ = True
        return self

    def decision_function(self, X: ArrayLike) -> NDArray[np.float64]:
        """Compute signed distance values ``X @ coef_ + intercept_``."""
        self._check_is_fitted()
        X_arr = validate_features(X)
        return X_arr @ self.coef_ + self.intercept_

    def predict(self, X: ArrayLike) -> NDArray[np.int64]:
        """Predict binary class labels."""
        scores = self.decision_function(X)
        idx = (scores >= 0.0).astype(np.int64)
        return self.classes_[idx]
