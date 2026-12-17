# Datasets

This directory stores local datasets used across notebooks and benchmark scripts so that all experiments are self-contained and reproducible offline.

## `titanic_modified_dataset.csv`

Preprocessed Titanic passenger survival dataset (891 rows, 8 input features, 1 binary target) used to evaluate and benchmark binary classification algorithms (Logistic Regression, Gaussian Discriminant Analysis, Support Vector Machines, and Tree-based Ensembles).

| Column | Type | Description |
| :--- | :--- | :--- |
| `PassengerId` | `int` | Unique passenger identifier (index column) |
| `Pclass` | `int` | Ticket class (`1` = 1st, `2` = 2nd, `3` = 3rd) |
| `Sex` | `int` | Encoded gender (`0` = male, `1` = female) |
| `Age` | `float` | Passenger age in years (missing values imputed) |
| `SibSp` | `int` | Number of siblings / spouses aboard |
| `Parch` | `int` | Number of parents / children aboard |
| `Fare` | `float` | Passenger fare |
| `Embarked` | `int` | Encoded port of embarkation (`0` = S, `1` = C, `2` = Q) |
| `Title` | `int` | Encoded honorific title extracted from passenger name |
| `Survived` | `int` | Target variable (`0` = did not survive, `1` = survived) |

## Built-in Scikit-Learn datasets

The following standard benchmark datasets are loaded directly via `sklearn.datasets` (no external download or API key required):

- **Diabetes regression** (`sklearn.datasets.load_diabetes`): 442 samples, 10 standardized physiological features; used in `01_linear_regression.ipynb`.
- **Iris multi-class classification** (`sklearn.datasets.load_iris`): 150 samples, 4 morphological features, 3 classes; used in `04_softmax_regression.ipynb`.
