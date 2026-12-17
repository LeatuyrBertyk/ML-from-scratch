"""Unit tests for LinearRegression (Normal Equation & Mini-batch GD)."""

import numpy as np
import pytest
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression as SklearnLinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ml_from_scratch import LinearRegression


def test_normal_equation_matches_sklearn() -> None:
    X, y = load_diabetes(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scratch = LinearRegression(method="normal_equation").fit(X_train, y_train)
    sk = SklearnLinearRegression().fit(X_train, y_train)

    np.testing.assert_allclose(scratch.coef_, sk.coef_, atol=1e-6)
    np.testing.assert_allclose(scratch.intercept_, sk.intercept_, atol=1e-6)
    np.testing.assert_allclose(scratch.predict(X_test), sk.predict(X_test), atol=1e-6)


def test_gradient_descent_converges_to_normal_equation() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4))
    true_w = np.array([2.5, -1.3, 0.7, 4.1])
    y = X @ true_w + 3.0 + rng.normal(scale=0.1, size=300)

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=0)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    gd = LinearRegression(
        method="gradient_descent",
        learning_rate=0.05,
        epochs=500,
        batch_size=32,
        random_state=42,
    ).fit(X_train_s, y_train, X_val=X_val_s, y_val=y_val)
    ne = LinearRegression(method="normal_equation").fit(X_train_s, y_train)

    np.testing.assert_allclose(gd.coef_, ne.coef_, atol=1e-2)
    np.testing.assert_allclose(gd.intercept_, ne.intercept_, atol=1e-2)
    assert len(gd.history_["train_loss"]) == 500
    assert len(gd.history_["val_loss"]) == 500
    assert gd.history_["train_loss"][-1] < gd.history_["train_loss"][0]
    assert gd.score(X_val_s, y_val) > 0.99


def test_predict_before_fit_raises() -> None:
    model = LinearRegression()
    with pytest.raises(RuntimeError, match="not fitted"):
        model.predict(np.zeros((3, 2)))
