"""Unit tests for SoftmaxRegression."""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ml_from_scratch import SoftmaxRegression


def test_softmax_regression_on_iris() -> None:
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    scratch = SoftmaxRegression(
        learning_rate=0.2, epochs=500, batch_size=16, l2_reg=1e-3, random_state=42
    ).fit(X_train_s, y_train, X_val=X_test_s, y_val=y_test)
    sk = SklearnLogisticRegression(max_iter=1000).fit(X_train_s, y_train)

    assert scratch.coef_.shape == (3, 4)
    assert scratch.intercept_.shape == (3,)
    assert scratch.score(X_test_s, y_test) >= 0.90
    assert abs(scratch.score(X_test_s, y_test) - sk.score(X_test_s, y_test)) <= 0.06

    probs = scratch.predict_proba(X_test_s)
    assert probs.shape == (len(X_test_s), 3)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-12)
    assert scratch.history_["train_loss"][-1] < scratch.history_["train_loss"][0]
