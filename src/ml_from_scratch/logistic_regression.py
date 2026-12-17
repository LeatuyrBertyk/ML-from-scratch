"""Binary Logistic Regression implemented from scratch with Mini-batch Gradient Descent."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ml_from_scratch.base import (
    BaseEstimator,
    ClassifierMixin,
    add_bias_column,
    validate_features,
    validate_targets,
)
from ml_from_scratch.metrics import accuracy_score


def sigmoid(z: NDArray[np.float64]) -> NDArray[np.float64]:
    """Numerically stable sigmoid activation."""
    z_arr = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z_arr)
    pos = z_arr >= 0
    neg = ~pos
    out[pos] = 1.0 / (1.0 + np.exp(-z_arr[pos]))
    exp_z = np.exp(z_arr[neg])
    out[neg] = exp_z / (1.0 + exp_z)
    return out


def binary_cross_entropy(y_true: NDArray[np.float64], y_prob: NDArray[np.float64]) -> float:
    """Compute mean binary cross-entropy loss."""
    p = np.clip(y_prob, 1e-15, 1.0 - 1e-15)
    return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))


class LogisticRegression(ClassifierMixin, BaseEstimator):
    """Binary Logistic Regression trained with Mini-batch Gradient Descent.

    Parameters
    ----------
    learning_rate : float, default=0.05
        Step size for gradient descent.
    epochs : int, default=1000
        Number of passes over the training dataset.
    batch_size : int | None, default=32
        Mini-batch size. Use ``None`` for full-batch gradient descent.
    l2_reg : float, default=0.0
        L2 regularization strength applied to non-bias weights.
    random_state : int | None, default=None
        Seed for reproducible shuffling.
    """

    def __init__(
        self,
        learning_rate: float = 0.05,
        epochs: int = 1000,
        batch_size: int | None = 32,
        l2_reg: float = 0.0,
        random_state: int | None = None,
    ) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if epochs <= 0:
            raise ValueError("epochs must be positive.")
        if l2_reg < 0:
            raise ValueError("l2_reg must be non-negative.")

        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.l2_reg = l2_reg
        self.random_state = random_state

        self.coef_: NDArray[np.float64] = np.array([], dtype=np.float64)
        self.intercept_: float = 0.0
        self.classes_: NDArray[np.int64] = np.array([0, 1], dtype=np.int64)
        self.history_: dict[str, list[float]] = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
        }

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        X_val: ArrayLike | None = None,
        y_val: ArrayLike | None = None,
    ) -> LogisticRegression:
        """Fit binary logistic regression parameters via mini-batch gradient descent."""
        X_arr = validate_features(X)
        y_raw = validate_targets(y, X_arr.shape[0])
        unique_classes = np.unique(y_raw)
        if len(unique_classes) != 2:
            raise ValueError(
                f"LogisticRegression requires exactly 2 classes, got {len(unique_classes)}."
            )
        self.classes_ = unique_classes
        y_bin = (y_raw == self.classes_[1]).astype(np.float64)

        X_b = add_bias_column(X_arr)
        n_samples, n_params = X_b.shape
        batch_size = n_samples if self.batch_size is None else min(self.batch_size, n_samples)
        rng = np.random.default_rng(self.random_state)
        theta = np.zeros(n_params, dtype=np.float64)

        X_val_b = add_bias_column(validate_features(X_val)) if X_val is not None else None
        y_val_bin = (
            (validate_targets(y_val, X_val_b.shape[0]) == self.classes_[1]).astype(np.float64)
            if X_val_b is not None and y_val is not None
            else None
        )

        self.history_ = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

        for _ in range(self.epochs):
            indices = rng.permutation(n_samples)
            X_shuf = X_b[indices]
            y_shuf = y_bin[indices]

            for start in range(0, n_samples, batch_size):
                X_batch = X_shuf[start : start + batch_size]
                y_batch = y_shuf[start : start + batch_size]
                probs = sigmoid(X_batch @ theta)
                reg_grad = self.l2_reg * theta
                reg_grad[0] = 0.0
                grad = (X_batch.T @ (probs - y_batch)) / len(y_batch) + reg_grad / n_samples
                theta -= self.learning_rate * grad

            train_probs = sigmoid(X_b @ theta)
            self.history_["train_loss"].append(binary_cross_entropy(y_bin, train_probs))
            self.history_["train_acc"].append(
                accuracy_score(y_bin, (train_probs >= 0.5).astype(float))
            )

            if X_val_b is not None and y_val_bin is not None:
                val_probs = sigmoid(X_val_b @ theta)
                self.history_["val_loss"].append(binary_cross_entropy(y_val_bin, val_probs))
                self.history_["val_acc"].append(
                    accuracy_score(y_val_bin, (val_probs >= 0.5).astype(float))
                )

        self.intercept_ = float(theta[0])
        self.coef_ = theta[1:].copy()
        self.is_fitted_ = True
        return self

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return class probability estimates with shape ``(n_samples, 2)``."""
        self._check_is_fitted()
        X_arr = validate_features(X)
        pos_prob = sigmoid(X_arr @ self.coef_ + self.intercept_)
        return np.column_stack([1.0 - pos_prob, pos_prob])

    def predict(self, X: ArrayLike, threshold: float = 0.5) -> NDArray[np.int64]:
        """Predict binary class labels using the specified probability threshold."""
        probs = self.predict_proba(X)[:, 1]
        idx = (probs >= threshold).astype(np.int64)
        return self.classes_[idx]
