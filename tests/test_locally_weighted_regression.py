"""Unit tests for LocallyWeightedRegression (LOESS / LWR)."""

import numpy as np
import pytest

from ml_from_scratch import LocallyWeightedRegression


def test_lwr_fits_nonlinear_sine_curve() -> None:
    rng = np.random.default_rng(42)
    X = np.linspace(-3.0, 3.0, 120).reshape(-1, 1)
    y_true = np.sin(X.ravel())
    y_noisy = y_true + rng.normal(scale=0.08, size=len(X))

    model = LocallyWeightedRegression(tau=0.35, method="closed_form").fit(X, y_noisy)
    y_pred = model.predict(X)
    assert model.score(X, y_true) > 0.98
    assert np.mean((y_pred - y_true) ** 2) < 0.01


def test_lwr_euclidean_distance_weight_symmetry() -> None:
    """Ensure weights use squared Euclidean norm ||xi - x||^2, not (sum(xi - x))^2."""
    X = np.array([[1.0, -1.0], [0.0, 0.0]])
    y = np.array([10.0, 0.0])
    model = LocallyWeightedRegression(tau=1.0).fit(X, y)

    weights = model.compute_weights(np.array([0.0, 0.0]))
    # For [1, -1] vs [0, 0]: ||diff||^2 = 2 => exp(-2 / 2) = exp(-1)
    np.testing.assert_allclose(weights[0], np.exp(-1.0), atol=1e-12)
    np.testing.assert_allclose(weights[1], 1.0, atol=1e-12)


def test_lwr_gradient_descent_matches_closed_form() -> None:
    X = np.linspace(-2.0, 2.0, 40).reshape(-1, 1)
    y = X.ravel() ** 2

    cf = LocallyWeightedRegression(tau=0.6, method="closed_form").fit(X, y)
    gd = LocallyWeightedRegression(
        tau=0.6, method="gradient_descent", learning_rate=0.1, epochs=600
    ).fit(X, y)

    X_test = np.array([[-1.0], [0.0], [1.2]])
    np.testing.assert_allclose(gd.predict(X_test), cf.predict(X_test), atol=1e-2)


def test_lwr_invalid_tau_raises() -> None:
    with pytest.raises(ValueError, match="positive"):
        LocallyWeightedRegression(tau=0.0)
