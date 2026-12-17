"""Unit tests for evaluation metrics."""

import numpy as np
from sklearn import metrics as sk_metrics

from ml_from_scratch import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mae,
    mse,
    precision_score,
    r2_score,
    recall_score,
    rmse,
)


def test_regression_metrics_match_sklearn() -> None:
    y_true = np.array([3.0, -0.5, 2.0, 7.0])
    y_pred = np.array([2.5, 0.0, 2.0, 8.0])

    np.testing.assert_allclose(mse(y_true, y_pred), sk_metrics.mean_squared_error(y_true, y_pred))
    np.testing.assert_allclose(
        rmse(y_true, y_pred), np.sqrt(sk_metrics.mean_squared_error(y_true, y_pred))
    )
    np.testing.assert_allclose(mae(y_true, y_pred), sk_metrics.mean_absolute_error(y_true, y_pred))
    np.testing.assert_allclose(r2_score(y_true, y_pred), sk_metrics.r2_score(y_true, y_pred))


def test_classification_metrics_match_sklearn() -> None:
    y_true = np.array([0, 1, 1, 0, 1, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 0, 1, 1, 1, 1])

    np.testing.assert_allclose(
        accuracy_score(y_true, y_pred), sk_metrics.accuracy_score(y_true, y_pred)
    )
    np.testing.assert_allclose(
        precision_score(y_true, y_pred), sk_metrics.precision_score(y_true, y_pred)
    )
    np.testing.assert_allclose(
        recall_score(y_true, y_pred), sk_metrics.recall_score(y_true, y_pred)
    )
    np.testing.assert_allclose(f1_score(y_true, y_pred), sk_metrics.f1_score(y_true, y_pred))
    np.testing.assert_array_equal(
        confusion_matrix(y_true, y_pred), sk_metrics.confusion_matrix(y_true, y_pred)
    )
