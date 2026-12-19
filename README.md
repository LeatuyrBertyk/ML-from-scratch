# Classical Machine Learning from Scratch

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-vectorized-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![scikit-learn](https://img.shields.io/badge/benchmarked%20vs-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Clean, vectorized **NumPy** implementations of supervised Machine Learning algorithms built from first principles-paired with `scikit-learn` Python library, unit tests, interactive Jupyter notebooks, and reproducible benchmarks.

---

## Highlights

- Vectorized package from scratch (`ml_from_scratch`): Every core model exposes a consistent `.fit()` / `.predict()` / `.score()` interface with type hints, input validation, and numerically stable math (log-sum-exp softmax, `slogdet`/`solve` GDA, pseudo-inverse Normal Equation, squared Euclidean LOESS kernels).
- Verified against `scikit-learn`: Automated `pytest` suite validates learned parameters, probability calibration, and predictive parity against `scikit-learn` baselines.
- Offline reproducible: All notebooks and benchmarks run cleanly offline with bundled data (`data/`) and built-in `sklearn.datasets`, no API keys or external downloads required.
- End-to-End diagnostics: Visualizes learning curves, bias-variance trade-offs, 2D decision boundaries, ROC curves, confusion matrices, and feature importances.

---

## Implemented algorithms and Notebooks

| # | Algorithm | Family | Solver / Criterion | Source module | Interactive notebook |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | **Linear Regression** | Parametric regression | Mini-batch GD & Normal equation (+ $L_2$) | [`linear_regression.py`](src/ml_from_scratch/linear_regression.py) | [`01_linear_regression.ipynb`](notebooks/01_linear_regression.ipynb) |
| 2 | **Locally Weighted Regression (LOESS)** | Non-parametric regression | Weighted Normal Equation & Weighted GD | [`locally_weighted_regression.py`](src/ml_from_scratch/locally_weighted_regression.py) | [`02_locally_weighted_regression.ipynb`](notebooks/02_locally_weighted_regression.ipynb) |
| 3 | **Logistic Regression** | Discriminative classification | Mini-batch GD (BCE + $L_2$) | [`logistic_regression.py`](src/ml_from_scratch/logistic_regression.py) | [`03_logistic_regression.ipynb`](notebooks/03_logistic_regression.ipynb) |
| 4 | **Softmax Regression** | Multi-class classification | Mini-batch GD (Cross-Entropy + $L_2$) | [`softmax_regression.py`](src/ml_from_scratch/softmax_regression.py) | [`04_softmax_regression.ipynb`](notebooks/04_softmax_regression.ipynb) |
| 5 | **Gaussian Discriminant Analysis (GDA)** | Generative classification | Vectorized MLE (log-space posterior) | [`gda.py`](src/ml_from_scratch/gda.py) | [`05_gaussian_discriminant_analysis.ipynb`](notebooks/05_gaussian_discriminant_analysis.ipynb) |
| 6 | **Support Vector Machine (SVM)** | Margin-based classification | Primal Hinge loss subgradient & Kernels | [`svm.py`](src/ml_from_scratch/svm.py) | [`06_support_vector_machine.ipynb`](notebooks/06_support_vector_machine.ipynb) |
| 7 | **Decision Tree (CART) & Ensembles** | Tree-based classification | Gini impurity & Shannon Entropy | [`decision_tree.py`](src/ml_from_scratch/decision_tree.py) | [`07_tree_based_ensembles.ipynb`](notebooks/07_tree_based_ensembles.ipynb) |

---

## Benchmarks

### Titanic survival classification (5-Fold stratified CV vs. 75/25 holdout)

All models are evaluated via `python scripts/run_benchmarks.py` with scaling fitted strictly inside each cross-validation fold for linear/kernel/GDA models and unscaled features for tree-based models.

| Model | Implementation | 5-Fold CV accuracy | Holdout test accuracy | Holdout F1 | Fit time (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **XGBoost** | Library | **84.06% ± 1.33%** | 80.27% | 0.7179 | 103.4 |
| **Random Forest** | Library | 83.50% ± 1.06% | 80.72% | 0.7226 | 531.1 |
| **LightGBM** | Library | 82.71% ± 1.70% | 79.82% | 0.7097 | 28.4 |
| **SVC (RBF Kernel)** | Library | 82.49% ± 0.85% | 81.61% | 0.7355 | 16.3 |
| **Decision Tree (Sklearn)** | Library | 82.49% ± 1.05% | 82.96% | 0.7738 | 3.3 |
| **Decision Tree CART (Scratch)** | **From Scratch** | **82.49% ± 1.05%** | **82.51%** | **0.7692** | 86.9 |
| **Logistic Regression (Scratch)** | **From Scratch** | **79.69% ± 1.43%** | **77.13%** | **0.6946** | 321.4 |
| **GDA (Scratch, MLE)** | **From Scratch** | **79.46% ± 1.20%** | **78.48%** | **0.7108** | 0.5 |
| **LDA (Sklearn)** | Library | 79.46% ± 1.20% | 78.48% | 0.7108 | 2.5 |
| **Logistic Regression (Sklearn)** | Library | 79.35% ± 0.96% | 77.13% | 0.6946 | 4.5 |
| **Linear SVM (Scratch)** | **From Scratch** | **79.01% ± 1.23%** | **76.23%** | **0.6901** | 510.1 |

![Titanic survival model benchmark](assets/figures/titanic_model_benchmark.png)

### Locally weighted regression: Bias-Variance tradeoff

![Locally weighted regression bandwidth comparison](assets/figures/lwr_bandwidth_comparison.png)

---

## Project Structure

```text
Learning-ML/
├── .github/workflows/ci.yml              # GitHub Actions CI (ruff + pytest on Python 3.10-3.12)
├── assets/figures/                       # Benchmark and plots
├── data/
│   ├── README.md                         # Dataset schema
│   └── titanic_modified_dataset.csv      # Titanic dataset
├── notebooks/
│   ├── 01_linear_regression.ipynb
│   ├── 02_locally_weighted_regression.ipynb
│   ├── 03_logistic_regression.ipynb
│   ├── 04_softmax_regression.ipynb
│   ├── 05_gaussian_discriminant_analysis.ipynb
│   ├── 06_support_vector_machine.ipynb
│   └── 07_tree_based_ensembles.ipynb
├── scripts/
│   └── run_benchmarks.py                 # Reproducible CV benchmark and figure generator
├── src/ml_from_scratch/
│   ├── __init__.py
│   ├── base.py                           # BaseEstimator, mixins, and input validation
│   ├── metrics.py                        # MSE, RMSE, MAE, R^2, Accuracy, Precision, Recall, F1, CM
│   ├── linear_regression.py
│   ├── locally_weighted_regression.py
│   ├── logistic_regression.py
│   ├── softmax_regression.py
│   ├── gda.py
│   ├── svm.py
│   └── decision_tree.py
├── tests/                                # Unit tests with scikit-learn
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Quickstart

### 1. Installation

```bash
git clone https://github.com/LeatuyrBertyk/ML-from-scratch.git
cd ML-from-scratch

# Create and activate a virtual environment (optional but recommended)
python -m venv .venv
source .venv/bin/activate

# Install in editable mode with notebook & dev extras
pip install -e ".[notebooks,dev]"
```

### 2. Python API example

```python
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ml_from_scratch import SoftmaxRegression, accuracy_score

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

clf = SoftmaxRegression(learning_rate=0.2, epochs=500, l2_reg=1e-3, random_state=42)
clf.fit(X_train, y_train)

print(f"Test accuracy: {accuracy_score(y_test, clf.predict(X_test)):.4f}")
```

### 3. Run unit tests and Benchmarks

```bash
# Run unit test suite
pytest

# Reproduce Titanic benchmarks & regenerate README figures
python scripts/run_benchmarks.py

# Explore interactive notebooks
jupyter lab notebooks/
```

---

## License

This project is licensed under the [MIT License](LICENSE).
