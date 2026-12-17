"""Unit tests for LogisticRegression."""

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ml_from_scratch import LogisticRegression


def test_logistic_regression_matches_sklearn_accuracy() -> None:
    X, y = make_classification(
        n_samples=400,
        n_features=6,
        n_informative=4,
        n_redundant=1,
        random_state=42,
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    scratch = LogisticRegression(
        learning_rate=0.1, epochs=400, batch_size=32, l2_reg=1.0, random_state=42
    ).fit(X_train_s, y_train, X_val=X_test_s, y_val=y_test)
    sk = SklearnLogisticRegression(C=1.0).fit(X_train_s, y_train)

    assert abs(scratch.score(X_test_s, y_test) - sk.score(X_test_s, y_test)) <= 0.03
    probs = scratch.predict_proba(X_test_s)
    assert probs.shape == (len(X_test_s), 2)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-12)
    assert scratch.history_["train_loss"][-1] < scratch.history_["train_loss"][0]


def test_logistic_regression_rejects_multiclass() -> None:
    X = np.eye(6)
    y = np.array([0, 1, 2, 0, 1, 2])
    with pytest.raises(ValueError, match="exactly 2 classes"):
        LogisticRegression().fit(X, y)
