"""CART Decision Tree Classifier implemented from scratch (Gini & Entropy)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ml_from_scratch.base import (
    BaseEstimator,
    ClassifierMixin,
    validate_features,
    validate_targets,
)


@dataclass
class _TreeNode:
    """Internal or leaf node of a binary CART decision tree."""

    feature_idx: int | None = None
    threshold: float | None = None
    left: _TreeNode | None = None
    right: _TreeNode | None = None
    class_probs: NDArray[np.float64] | None = None

    @property
    def is_leaf(self) -> bool:
        return self.feature_idx is None


class DecisionTreeClassifier(ClassifierMixin, BaseEstimator):
    """Binary CART Decision Tree Classifier supporting Gini impurity and Entropy.

    Parameters
    ----------
    criterion : {"gini", "entropy"}, default="gini"
        Function used to measure the quality of a split.
    max_depth : int | None, default=None
        Maximum depth of the tree. If ``None``, nodes are expanded until leaves
        are pure or contain fewer than ``min_samples_split`` samples.
    min_samples_split : int, default=2
        Minimum number of samples required to split an internal node.
    min_samples_leaf : int, default=1
        Minimum number of samples required to be at a leaf node.
    """

    def __init__(
        self,
        criterion: Literal["gini", "entropy"] = "gini",
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
    ) -> None:
        if criterion not in ("gini", "entropy"):
            raise ValueError(f"Unsupported criterion '{criterion}'.")
        if max_depth is not None and max_depth < 1:
            raise ValueError("max_depth must be at least 1 or None.")
        if min_samples_split < 2:
            raise ValueError("min_samples_split must be at least 2.")
        if min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be at least 1.")

        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

        self.classes_: NDArray[np.int64] = np.array([], dtype=np.int64)
        self.n_classes_: int = 0
        self.n_features_: int = 0
        self.feature_importances_: NDArray[np.float64] = np.array([], dtype=np.float64)
        self._root: _TreeNode | None = None

    def _impurity(self, counts: NDArray[np.int64], total: int) -> float:
        if total == 0:
            return 0.0
        probs = counts / total
        if self.criterion == "gini":
            return float(1.0 - np.sum(probs**2))
        nonzero = probs[probs > 0]
        return float(-np.sum(nonzero * np.log2(nonzero)))

    def _best_split(
        self, X: NDArray[np.float64], y: NDArray[np.int64]
    ) -> tuple[int | None, float | None, float]:
        n_samples, n_features = X.shape
        parent_counts = np.bincount(y, minlength=self.n_classes_)
        parent_impurity = self._impurity(parent_counts, n_samples)

        best_gain = 0.0
        best_feature: int | None = None
        best_threshold: float | None = None

        for feat_idx in range(n_features):
            col = X[:, feat_idx]
            order = np.argsort(col)
            sorted_vals = col[order]
            sorted_y = y[order]

            left_counts = np.zeros(self.n_classes_, dtype=np.int64)
            right_counts = parent_counts.copy()

            for i in range(n_samples - 1):
                cls = sorted_y[i]
                left_counts[cls] += 1
                right_counts[cls] -= 1

                left_n = i + 1
                right_n = n_samples - left_n

                if left_n < self.min_samples_leaf or right_n < self.min_samples_leaf:
                    continue
                if sorted_vals[i] == sorted_vals[i + 1]:
                    continue

                left_imp = self._impurity(left_counts, left_n)
                right_imp = self._impurity(right_counts, right_n)
                weighted_imp = (left_n * left_imp + right_n * right_imp) / n_samples
                gain = parent_impurity - weighted_imp

                if gain > best_gain:
                    best_gain = gain
                    best_feature = feat_idx
                    best_threshold = float(0.5 * (sorted_vals[i] + sorted_vals[i + 1]))

        return best_feature, best_threshold, best_gain

    def _build_tree(
        self, X: NDArray[np.float64], y: NDArray[np.int64], depth: int, total_samples: int
    ) -> _TreeNode:
        n_samples = len(y)
        counts = np.bincount(y, minlength=self.n_classes_)
        class_probs = counts / n_samples

        # Stopping criteria
        if (
            n_samples < self.min_samples_split
            or np.count_nonzero(counts) == 1
            or (self.max_depth is not None and depth >= self.max_depth)
        ):
            return _TreeNode(class_probs=class_probs)

        feat_idx, threshold, gain = self._best_split(X, y)
        if feat_idx is None or threshold is None or gain <= 0.0:
            return _TreeNode(class_probs=class_probs)

        # Accumulate weighted impurity decrease for feature importances
        self._raw_importances[feat_idx] += (n_samples / total_samples) * gain

        left_mask = X[:, feat_idx] <= threshold
        right_mask = ~left_mask

        left_node = self._build_tree(X[left_mask], y[left_mask], depth + 1, total_samples)
        right_node = self._build_tree(X[right_mask], y[right_mask], depth + 1, total_samples)
        return _TreeNode(
            feature_idx=feat_idx,
            threshold=threshold,
            left=left_node,
            right=right_node,
            class_probs=class_probs,
        )

    def fit(self, X: ArrayLike, y: ArrayLike) -> DecisionTreeClassifier:
        """Build the CART decision tree from training data."""
        X_arr = validate_features(X)
        y_raw = validate_targets(y, X_arr.shape[0])
        self.classes_, y_idx = np.unique(y_raw, return_inverse=True)
        self.n_classes_ = len(self.classes_)
        self.n_features_ = X_arr.shape[1]

        self._raw_importances = np.zeros(self.n_features_, dtype=np.float64)
        self._root = self._build_tree(X_arr, y_idx, depth=0, total_samples=len(y_idx))

        total_imp = float(np.sum(self._raw_importances))
        if total_imp > 0.0:
            self.feature_importances_ = self._raw_importances / total_imp
        else:
            self.feature_importances_ = np.zeros(self.n_features_, dtype=np.float64)

        self.is_fitted_ = True
        return self

    def _predict_row_proba(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        node = self._root
        assert node is not None
        while not node.is_leaf:
            assert node.feature_idx is not None and node.threshold is not None
            if x[node.feature_idx] <= node.threshold:
                assert node.left is not None
                node = node.left
            else:
                assert node.right is not None
                node = node.right
        assert node.class_probs is not None
        return node.class_probs

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return class probability estimates for each sample in ``X``."""
        self._check_is_fitted()
        X_arr = validate_features(X)
        return np.array([self._predict_row_proba(x) for x in X_arr], dtype=np.float64)

    def predict(self, X: ArrayLike) -> NDArray[np.int64]:
        """Predict class labels for samples in ``X``."""
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]
