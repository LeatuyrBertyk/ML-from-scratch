"""Reproducible benchmark suite for ml_from_scratch vs. scikit-learn & boosting libraries.

Runs stratified 5-fold cross-validation and holdout evaluation on the Titanic dataset,
prints a Markdown summary table, and generates publication-ready figures in assets/figures/.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier as SklearnDecisionTree
from xgboost import XGBClassifier

from ml_from_scratch import (
    DecisionTreeClassifier,
    GaussianDiscriminantAnalysis,
    LinearRegression,
    LinearSVM,
    LocallyWeightedRegression,
    LogisticRegression,
    accuracy_score,
    f1_score,
    r2_score,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = REPO_ROOT / "data" / "titanic_modified_dataset.csv"
FIGURES_DIR = REPO_ROOT / "assets" / "figures"


def evaluate_model(
    factory: Callable[[], Any],
    X: np.ndarray,
    y: np.ndarray,
    scale: bool,
    feature_names: list[str] | None = None,
) -> dict[str, float]:
    """Evaluate a classifier on 5-fold stratified CV and a 75/25 holdout split."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores: list[float] = []

    for train_idx, val_idx in cv.split(X, y):
        X_tr, X_va = X[train_idx], X[val_idx]
        y_tr, y_va = y[train_idx], y[val_idx]

        if scale:
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_tr)
            X_va = scaler.transform(X_va)

        if feature_names is not None:
            X_tr_in: Any = pd.DataFrame(X_tr, columns=feature_names)
            X_va_in: Any = pd.DataFrame(X_va, columns=feature_names)
        else:
            X_tr_in, X_va_in = X_tr, X_va

        clf = factory()
        clf.fit(X_tr_in, y_tr)
        cv_scores.append(accuracy_score(y_va, clf.predict(X_va_in)))

    # Holdout split timing & metrics
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    if scale:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    if feature_names is not None:
        X_train_in: Any = pd.DataFrame(X_train, columns=feature_names)
        X_test_in: Any = pd.DataFrame(X_test, columns=feature_names)
    else:
        X_train_in, X_test_in = X_train, X_test

    t0 = time.perf_counter()
    clf = factory()
    clf.fit(X_train_in, y_train)
    fit_ms = (time.perf_counter() - t0) * 1000.0
    y_pred = clf.predict(X_test_in)

    return {
        "cv_mean": float(np.mean(cv_scores)),
        "cv_std": float(np.std(cv_scores)),
        "test_acc": accuracy_score(y_test, y_pred),
        "test_f1": f1_score(y_test, y_pred),
        "fit_ms": fit_ms,
    }


def generate_titanic_benchmark_plot(results_df: pd.DataFrame, out_path: Path) -> None:
    """Save horizontal bar chart comparing 5-fold CV accuracy across models."""
    sns.set_theme(style="whitegrid", context="notebook")
    df_plot = results_df.sort_values("cv_mean", ascending=True).reset_index()

    colors = [
        "#2563EB" if src == "From Scratch" else "#64748B" for src in df_plot["Implementation"]
    ]

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    y_pos = np.arange(len(df_plot))
    ax.barh(
        y_pos,
        df_plot["cv_mean"] * 100.0,
        xerr=df_plot["cv_std"] * 100.0,
        color=colors,
        alpha=0.92,
        height=0.65,
        capsize=3.5,
        error_kw={"elinewidth": 1.2, "ecolor": "#1E293B"},
    )

    for idx, row in df_plot.iterrows():
        ax.text(
            row["cv_mean"] * 100.0 + row["cv_std"] * 100.0 + 0.4,
            idx,
            f"{row['cv_mean'] * 100:.2f}% ± {row['cv_std'] * 100:.2f}%",
            va="center",
            fontsize=9.5,
            color="#0F172A",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_plot["Model"], fontsize=10)
    ax.set_xlim(70.0, 90.5)
    ax.set_xlabel("5-Fold Stratified Cross-Validation Accuracy (%)", fontsize=10.5)
    ax.set_title(
        "Titanic Survival Benchmark: From-Scratch NumPy vs. Library Baselines",
        fontsize=12.5,
        fontweight="bold",
        pad=32,
    )

    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor="#2563EB", label="From Scratch (ml_from_scratch)"),
        Patch(facecolor="#64748B", label="Library Baseline (scikit-learn / XGBoost / LightGBM)"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=False,
        fontsize=9.5,
    )

    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def generate_lwr_plot(out_path: Path) -> None:
    """Save 3-panel Locally Weighted Regression bandwidth comparison plot."""
    sns.set_theme(style="whitegrid", context="notebook")
    rng = np.random.default_rng(42)
    X_train = np.linspace(-3.5, 3.5, 140).reshape(-1, 1)
    y_train = np.sin(1.4 * X_train.ravel()) + 0.25 * X_train.ravel() + rng.normal(
        scale=0.28, size=len(X_train)
    )
    X_grid = np.linspace(-3.5, 3.5, 240).reshape(-1, 1)
    y_true = np.sin(1.4 * X_grid.ravel()) + 0.25 * X_grid.ravel()
    y_ols = LinearRegression(method="normal_equation").fit(X_train, y_train).predict(X_grid)

    specs = [
        (0.06, "Under-smoothed (High Variance)"),
        (0.30, "Optimal Bandwidth"),
        (2.00, "Over-smoothed (High Bias)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), sharey=True)
    for ax, (tau, subtitle) in zip(axes, specs):
        lwr = LocallyWeightedRegression(tau=tau, method="closed_form").fit(X_train, y_train)
        y_pred = lwr.predict(X_grid)
        score = r2_score(y_true, y_pred)

        ax.scatter(X_train, y_train, s=18, alpha=0.45, color="#64748B", label="Noisy data")
        ax.plot(X_grid, y_true, "k--", linewidth=1.4, label="Ground truth")
        ax.plot(X_grid, y_pred, color="#2563EB", linewidth=2.3, label=f"LWR ($\\tau={tau}$)")
        ax.plot(X_grid, y_ols, color="#F97316", linewidth=1.3, alpha=0.75, label="Global OLS")
        ax.set_title(f"{subtitle}\n$\\tau={tau}$ | $R^2={score:.3f}$", fontsize=10.5)
        ax.set_xlabel("x")
        ax.legend(loc="upper left", fontsize=8)

    axes[0].set_ylabel("y")
    plt.suptitle(
        "Locally Weighted Regression (LOESS): Bias–Variance Tradeoff",
        fontsize=12.5,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH, index_col="PassengerId")
    feature_names = list(df.drop(columns=["Survived"]).columns)
    X = df.drop(columns=["Survived"]).to_numpy(dtype=np.float64)
    y = df["Survived"].to_numpy(dtype=np.int64)

    model_specs: list[tuple[str, str, bool, bool, Callable[[], Any]]] = [
        (
            "Logistic Regression (Scratch)",
            "From Scratch",
            True,
            False,
            lambda: LogisticRegression(
                learning_rate=0.05, epochs=400, batch_size=32, l2_reg=1.0, random_state=42
            ),
        ),
        (
            "Logistic Regression (Sklearn)",
            "Library",
            True,
            False,
            lambda: SklearnLogisticRegression(C=1.0, max_iter=1000, random_state=42),
        ),
        (
            "GDA (Scratch, MLE)",
            "From Scratch",
            True,
            False,
            lambda: GaussianDiscriminantAnalysis(),
        ),
        (
            "LDA (Sklearn)",
            "Library",
            True,
            False,
            lambda: LinearDiscriminantAnalysis(),
        ),
        (
            "Linear SVM (Scratch)",
            "From Scratch",
            True,
            False,
            lambda: LinearSVM(
                C=2.0, learning_rate=0.02, epochs=500, batch_size=32, random_state=42
            ),
        ),
        (
            "SVC RBF (Sklearn)",
            "Library",
            True,
            False,
            lambda: SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42),
        ),
        (
            "Decision Tree CART (Scratch)",
            "From Scratch",
            False,
            False,
            lambda: DecisionTreeClassifier(criterion="gini", max_depth=5, min_samples_leaf=3),
        ),
        (
            "Decision Tree (Sklearn)",
            "Library",
            False,
            False,
            lambda: SklearnDecisionTree(
                criterion="gini", max_depth=5, min_samples_leaf=3, random_state=42
            ),
        ),
        (
            "Random Forest (Sklearn)",
            "Library",
            False,
            False,
            lambda: RandomForestClassifier(
                n_estimators=300, max_depth=6, min_samples_leaf=2, random_state=42
            ),
        ),
        (
            "XGBoost",
            "Library",
            False,
            False,
            lambda: XGBClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.85,
                colsample_bytree=0.85,
                eval_metric="logloss",
                random_state=42,
            ),
        ),
        (
            "LightGBM",
            "Library",
            False,
            True,
            lambda: lgb.LGBMClassifier(
                n_estimators=150,
                learning_rate=0.05,
                max_depth=4,
                num_leaves=15,
                min_child_samples=15,
                verbose=-1,
                random_state=42,
            ),
        ),
    ]

    records = []
    for name, impl, scale, use_df, factory in model_specs:
        metrics = evaluate_model(
            factory, X, y, scale=scale, feature_names=feature_names if use_df else None
        )
        records.append({"Model": name, "Implementation": impl, **metrics})

    results_df = (
        pd.DataFrame(records).set_index("Model").sort_values("cv_mean", ascending=False)
    )

    print("\n=== Titanic Survival Benchmark Results ===\n")
    print("| Model | Type | 5-Fold CV Acc | Holdout Test Acc | Holdout F1 | Fit Time (ms) |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: |")
    for model_name, row in results_df.iterrows():
        print(
            f"| {model_name} | {row['Implementation']} | "
            f"{row['cv_mean'] * 100:.2f}% ± {row['cv_std'] * 100:.2f}% | "
            f"{row['test_acc'] * 100:.2f}% | {row['test_f1']:.4f} | {row['fit_ms']:.1f} |"
        )

    titanic_fig = FIGURES_DIR / "titanic_model_benchmark.png"
    lwr_fig = FIGURES_DIR / "lwr_bandwidth_comparison.png"
    generate_titanic_benchmark_plot(results_df, titanic_fig)
    generate_lwr_plot(lwr_fig)
    print(f"\nSaved figures:\n - {titanic_fig}\n - {lwr_fig}")


if __name__ == "__main__":
    main()
