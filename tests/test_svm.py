"""Unit tests for LinearSVM."""

import numpy as np
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ml_from_scratch import LinearSVM


def test_linear_svm_separates_blobs() -> None:
    X, y = make_blobs(n_samples=300, centers=2, cluster_std=1.0, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    svm = LinearSVM(C=5.0, learning_rate=0.05, epochs=400, batch_size=32, random_state=42).fit(
        X_train_s, y_train
    )

    assert svm.score(X_test_s, y_test) >= 0.98
    assert svm.history_["loss"][-1] < svm.history_["loss"][0]
    assert svm.decision_function(X_test_s).shape == (len(X_test_s),)
