"""Evaluation metrics for regression and classification tasks."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def mse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Compute Mean Squared Error (MSE)."""
    y_t = np.asarray(y_true, dtype=np.float64).ravel()
    y_p = np.asarray(y_pred, dtype=np.float64).ravel()
    return float(np.mean((y_t - y_p) ** 2))


def rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Compute Root Mean Squared Error (RMSE)."""
    return float(np.sqrt(mse(y_true, y_pred)))


def mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Compute Mean Absolute Error (MAE)."""
    y_t = np.asarray(y_true, dtype=np.float64).ravel()
    y_p = np.asarray(y_pred, dtype=np.float64).ravel()
    return float(np.mean(np.abs(y_t - y_p)))


def r2_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Compute coefficient of determination (R^2)."""
    y_t = np.asarray(y_true, dtype=np.float64).ravel()
    y_p = np.asarray(y_pred, dtype=np.float64).ravel()
    ss_res = float(np.sum((y_t - y_p) ** 2))
    ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2))
    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else 0.0
    return 1.0 - ss_res / ss_tot


def accuracy_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Compute classification accuracy."""
    y_t = np.asarray(y_true).ravel()
    y_p = np.asarray(y_pred).ravel()
    return float(np.mean(y_t == y_p))


def confusion_matrix(y_true: ArrayLike, y_pred: ArrayLike) -> NDArray[np.int64]:
    """Compute confusion matrix where entry (i, j) is count of true class i predicted as j."""
    y_t = np.asarray(y_true).ravel()
    y_p = np.asarray(y_pred).ravel()
    classes = np.unique(np.concatenate([y_t, y_p]))
    n_classes = len(classes)
    class_to_idx = {c: idx for idx, c in enumerate(classes)}
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_t, y_p):
        cm[class_to_idx[t], class_to_idx[p]] += 1
    return cm


def precision_score(y_true: ArrayLike, y_pred: ArrayLike, pos_label: int = 1) -> float:
    """Compute binary precision for ``pos_label``."""
    y_t = np.asarray(y_true).ravel()
    y_p = np.asarray(y_pred).ravel()
    tp = int(np.sum((y_t == pos_label) & (y_p == pos_label)))
    fp = int(np.sum((y_t != pos_label) & (y_p == pos_label)))
    return float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0


def recall_score(y_true: ArrayLike, y_pred: ArrayLike, pos_label: int = 1) -> float:
    """Compute binary recall for ``pos_label``."""
    y_t = np.asarray(y_true).ravel()
    y_p = np.asarray(y_pred).ravel()
    tp = int(np.sum((y_t == pos_label) & (y_p == pos_label)))
    fn = int(np.sum((y_t == pos_label) & (y_p != pos_label)))
    return float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0


def f1_score(y_true: ArrayLike, y_pred: ArrayLike, pos_label: int = 1) -> float:
    """Compute binary F1 score for ``pos_label``."""
    prec = precision_score(y_true, y_pred, pos_label=pos_label)
    rec = recall_score(y_true, y_pred, pos_label=pos_label)
    return float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
