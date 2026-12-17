"""Unit tests for GaussianDiscriminantAnalysis (GDA)."""

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import train_test_split

from ml_from_scratch import GaussianDiscriminantAnalysis


def test_gda_matches_sklearn_lda_on_gaussian_data() -> None:
    rng = np.random.default_rng(7)
    cov = np.array([[1.2, 0.5], [0.5, 0.9]])
    X0 = rng.multivariate_normal([-1.5, -1.0], cov, size=200)
    X1 = rng.multivariate_normal([1.5, 1.2], cov, size=200)
    X = np.vstack([X0, X1])
    y = np.array([0] * 200 + [1] * 200)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    gda = GaussianDiscriminantAnalysis().fit(X_train, y_train)
    lda = LinearDiscriminantAnalysis().fit(X_train, y_train)

    np.testing.assert_array_equal(gda.predict(X_test), lda.predict(X_test))
    probs = gda.predict_proba(X_test)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(probs, lda.predict_proba(X_test), atol=1e-2)
    assert gda.score(X_test, y_test) >= 0.90
