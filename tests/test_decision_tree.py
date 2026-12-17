"""Unit tests for DecisionTreeClassifier (CART)."""

import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier as SklearnDecisionTree

from ml_from_scratch import DecisionTreeClassifier


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
def test_decision_tree_matches_sklearn_on_iris(criterion: str) -> None:
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    scratch = DecisionTreeClassifier(criterion=criterion, max_depth=4).fit(X_train, y_train)
    sk = SklearnDecisionTree(
        criterion=criterion, max_depth=4, random_state=42
    ).fit(X_train, y_train)

    assert scratch.score(X_test, y_test) >= 0.88
    assert abs(scratch.score(X_test, y_test) - sk.score(X_test, y_test)) <= 0.08
    np.testing.assert_allclose(scratch.feature_importances_.sum(), 1.0, atol=1e-12)
    probs = scratch.predict_proba(X_test)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-12)
