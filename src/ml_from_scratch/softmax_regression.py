"""Multinomial Softmax Regression implemented from scratch."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ml_from_scratch.base import (
    BaseEstimator,
    ClassifierMixin,
    validate_features,
    validate_targets,
)
from ml_from_scratch.metrics import accuracy_score


def softmax(logits: NDArray[np.float64]) -> NDArray[np.float64]:
    """Numerically stable row-wise softmax."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)


def categorical_cross_entropy(
    y_indices: NDArray[np.int64], probs: NDArray[np.float64]
) -> float:
    """Compute mean categorical cross-entropy loss from integer class indices."""
    n_samples = len(y_indices)
    chosen = np.clip(probs[np.arange(n_samples), y_indices], 1e-15, 1.0)
    return float(-np.mean(np.log(chosen)))


class SoftmaxRegression(ClassifierMixin, BaseEstimator):
    """Multinomial Logistic (Softmax) Regression trained with Mini-batch Gradient Descent.

    Parameters
    ----------
    learning_rate : float, default=0.1
        Step size for gradient descent.
    epochs : int, default=1000
        Number of passes over the training set.
    batch_size : int | None, default=32
        Mini-batch size. Use ``None`` for full-batch gradient descent.
    l2_reg : float, default=1e-4
        L2 regularization strength applied to weight matrix ``coef_``.
    random_state : int | None, default=None
        Seed for reproducible mini-batch shuffling.
    """

    def __init__(
        self,
        learning_rate: float = 0.1,
        epochs: int = 1000,
        batch_size: int | None = 32,
        l2_reg: float = 1e-4,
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
        self.intercept_: NDArray[np.float64] = np.array([], dtype=np.float64)
        self.classes_: NDArray[np.int64] = np.array([], dtype=np.int64)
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
    ) -> SoftmaxRegression:
        """Fit multinomial softmax regression parameters."""
        X_arr = validate_features(X)
        y_raw = validate_targets(y, X_arr.shape[0])
        self.classes_, y_idx = np.unique(y_raw, return_inverse=True)
        n_samples, n_features = X_arr.shape
        n_classes = len(self.classes_)
        if n_classes < 2:
            raise ValueError(f"SoftmaxRegression requires at least 2 classes, got {n_classes}.")

        class_to_idx = {c: idx for idx, c in enumerate(self.classes_)}
        X_val_arr = validate_features(X_val) if X_val is not None else None
        y_val_idx = (
            np.array(
                [class_to_idx[c] for c in validate_targets(y_val, X_val_arr.shape[0])],
                dtype=np.int64,
            )
            if X_val_arr is not None and y_val is not None
            else None
        )

        # W has shape (n_features, n_classes); b has shape (n_classes,)
        W = np.zeros((n_features, n_classes), dtype=np.float64)
        b = np.zeros(n_classes, dtype=np.float64)

        batch_size = n_samples if self.batch_size is None else min(self.batch_size, n_samples)
        rng = np.random.default_rng(self.random_state)
        self.history_ = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

        for _ in range(self.epochs):
            indices = rng.permutation(n_samples)
            X_shuf = X_arr[indices]
            y_shuf = y_idx[indices]

            for start in range(0, n_samples, batch_size):
                X_batch = X_shuf[start : start + batch_size]
                y_batch = y_shuf[start : start + batch_size]
                bs = len(y_batch)

                probs = softmax(X_batch @ W + b)
                probs_minus_onehot = probs.copy()
                probs_minus_onehot[np.arange(bs), y_batch] -= 1.0

                grad_W = (X_batch.T @ probs_minus_onehot) / bs + self.l2_reg * W
                grad_b = np.mean(probs_minus_onehot, axis=0)

                W -= self.learning_rate * grad_W
                b -= self.learning_rate * grad_b

            train_probs = softmax(X_arr @ W + b)
            self.history_["train_loss"].append(categorical_cross_entropy(y_idx, train_probs))
            self.history_["train_acc"].append(
                accuracy_score(y_idx, np.argmax(train_probs, axis=1))
            )

            if X_val_arr is not None and y_val_idx is not None:
                val_probs = softmax(X_val_arr @ W + b)
                self.history_["val_loss"].append(categorical_cross_entropy(y_val_idx, val_probs))
                self.history_["val_acc"].append(
                    accuracy_score(y_val_idx, np.argmax(val_probs, axis=1))
                )

        # Store coef_ in scikit-learn convention: (n_classes, n_features)
        self.coef_ = W.T.copy()
        self.intercept_ = b.copy()
        self.is_fitted_ = True
        return self

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return class probability estimates with shape ``(n_samples, n_classes)``."""
        self._check_is_fitted()
        X_arr = validate_features(X)
        return softmax(X_arr @ self.coef_.T + self.intercept_)

    def predict(self, X: ArrayLike) -> NDArray[np.int64]:
        """Predict class labels for samples in ``X``."""
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]
