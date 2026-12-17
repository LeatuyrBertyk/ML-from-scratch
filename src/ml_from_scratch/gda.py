"""Gaussian Discriminant Analysis (GDA) implemented from scratch via Maximum Likelihood."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ml_from_scratch.base import (
    BaseEstimator,
    ClassifierMixin,
    validate_features,
    validate_targets,
)
from ml_from_scratch.softmax_regression import softmax


class GaussianDiscriminantAnalysis(ClassifierMixin, BaseEstimator):
    """Binary Gaussian Discriminant Analysis (Linear Discriminant Analysis) with shared covariance.

    Models the joint distribution :math:`p(x, y) = p(x \\mid y) p(y)` where:

    - :math:`y \\sim \\text{Bernoulli}(\\phi)`
    - :math:`x \\mid y = 0 \\sim \\mathcal{N}(\\mu_0, \\Sigma)`
    - :math:`x \\mid y = 1 \\sim \\mathcal{N}(\\mu_1, \\Sigma)`

    Log-posteriors are computed in log-space using ``np.linalg.slogdet`` and
    ``np.linalg.solve`` to prevent numerical underflow in higher dimensions.

    Parameters
    ----------
    reg_covar : float, default=1e-6
        Non-negative regularization added to the diagonal of the shared covariance
        matrix :math:`\\Sigma` to guarantee positive-definiteness.
    """

    def __init__(self, reg_covar: float = 1e-6) -> None:
        if reg_covar < 0:
            raise ValueError("reg_covar must be non-negative.")
        self.reg_covar = reg_covar

        self.phi_: float = 0.0
        self.mu0_: NDArray[np.float64] = np.array([], dtype=np.float64)
        self.mu1_: NDArray[np.float64] = np.array([], dtype=np.float64)
        self.sigma_: NDArray[np.float64] = np.array([], dtype=np.float64)
        self.coef_: NDArray[np.float64] = np.array([], dtype=np.float64)
        self.intercept_: float = 0.0
        self.classes_: NDArray[np.int64] = np.array([0, 1], dtype=np.int64)

    def fit(self, X: ArrayLike, y: ArrayLike) -> GaussianDiscriminantAnalysis:
        """Estimate GDA parameters (phi, mu0, mu1, sigma) via Maximum Likelihood."""
        X_arr = validate_features(X)
        y_raw = validate_targets(y, X_arr.shape[0])
        unique_classes = np.unique(y_raw)
        if len(unique_classes) != 2:
            raise ValueError(f"GDA requires exactly 2 classes, got {len(unique_classes)}.")

        self.classes_ = unique_classes
        y_bin = (y_raw == self.classes_[1]).astype(np.int64)

        X0 = X_arr[y_bin == 0]
        X1 = X_arr[y_bin == 1]
        n_samples, n_features = X_arr.shape

        self.phi_ = float(len(X1) / n_samples)
        self.mu0_ = np.mean(X0, axis=0)
        self.mu1_ = np.mean(X1, axis=0)

        diff0 = X0 - self.mu0_
        diff1 = X1 - self.mu1_
        sigma = (diff0.T @ diff0 + diff1.T @ diff1) / n_samples
        sigma += np.eye(n_features, dtype=np.float64) * self.reg_covar
        self.sigma_ = sigma

        # Equivalent linear decision boundary: w^T x + b = log(P(y=1|x) / P(y=0|x))
        inv_sigma_mu1 = np.linalg.solve(self.sigma_, self.mu1_)
        inv_sigma_mu0 = np.linalg.solve(self.sigma_, self.mu0_)
        self.coef_ = inv_sigma_mu1 - inv_sigma_mu0
        self.intercept_ = float(
            0.5 * (self.mu0_ @ inv_sigma_mu0 - self.mu1_ @ inv_sigma_mu1)
            + np.log(self.phi_ / (1.0 - self.phi_))
        )
        self.is_fitted_ = True
        return self

    def _log_joint(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        n_features = X.shape[1]
        _, logdet = np.linalg.slogdet(self.sigma_)
        const = -0.5 * (n_features * np.log(2.0 * np.pi) + logdet)

        diff0 = X - self.mu0_
        diff1 = X - self.mu1_

        # Vectorized Mahalanobis squared distances: diag(diff @ Sigma^{-1} @ diff.T)
        mahal0 = np.sum(diff0 * np.linalg.solve(self.sigma_, diff0.T).T, axis=1)
        mahal1 = np.sum(diff1 * np.linalg.solve(self.sigma_, diff1.T).T, axis=1)

        log_p0 = const - 0.5 * mahal0 + np.log(1.0 - self.phi_)
        log_p1 = const - 0.5 * mahal1 + np.log(self.phi_)
        return np.column_stack([log_p0, log_p1])

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return posterior class probabilities ``P(y | x)`` with shape ``(n_samples, 2)``."""
        self._check_is_fitted()
        X_arr = validate_features(X)
        return softmax(self._log_joint(X_arr))

    def predict(self, X: ArrayLike) -> NDArray[np.int64]:
        """Predict binary class labels using the MAP decision rule."""
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]
