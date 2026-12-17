"""Clean, vectorized NumPy implementations of core classical Machine Learning algorithms."""

from ml_from_scratch.decision_tree import DecisionTreeClassifier
from ml_from_scratch.gda import GaussianDiscriminantAnalysis
from ml_from_scratch.linear_regression import LinearRegression
from ml_from_scratch.locally_weighted_regression import LocallyWeightedRegression
from ml_from_scratch.logistic_regression import LogisticRegression
from ml_from_scratch.metrics import (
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
from ml_from_scratch.softmax_regression import SoftmaxRegression
from ml_from_scratch.svm import LinearSVM

__all__ = [
    "DecisionTreeClassifier",
    "GaussianDiscriminantAnalysis",
    "LinearRegression",
    "LinearSVM",
    "LocallyWeightedRegression",
    "LogisticRegression",
    "SoftmaxRegression",
    "accuracy_score",
    "confusion_matrix",
    "f1_score",
    "mae",
    "mse",
    "precision_score",
    "r2_score",
    "recall_score",
    "rmse",
]

__version__ = "0.1.0"
