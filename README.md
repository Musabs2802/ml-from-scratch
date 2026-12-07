# ML From Scratch

Classic machine learning models implemented **from scratch with only NumPy and maths**, then trained, tested and
evaluated on **real datasets** stored in [`data/`](data/).

The goal is learning by reading: every model is short, commented code with a scikit-learn-style API, plus a README that
explains the intuition, assumptions, equations and a **worked example by hand**. Every implementation is checked
against scikit-learn in the test suite, but scikit-learn is never imported by the models themselves.

```python
from mlfromscratch import RandomForestClassifier
from mlfromscratch.datasets import load_breast_cancer
from mlfromscratch.model_selection import train_test_split

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = RandomForestClassifier(n_estimators=200, oob_score=True, random_state=0).fit(X_train, y_train)
print(model.score(X_test, y_test), model.oob_score_)    # 0.965  0.958
```

## Models

| # | Model | Folder (code, demo, theory) | Demo dataset | Headline test result |
|---|-------|-----------------------------|--------------|----------------------|
| 1 | Linear Regression | [`linear_regression/`](mlfromscratch/linear_regression/) | Auto MPG | R² 0.778 (RMSE 3.74 mpg) |
| 2 | Logistic Regression | [`logistic_regression/`](mlfromscratch/logistic_regression/) | Breast Cancer, Iris | accuracy 0.974 / 1.000 |
| 3 | Decision Tree Regressor | [`decision_tree_regressor/`](mlfromscratch/decision_tree_regressor/) | Wine Quality (red) | R² 0.256 (depth 4) |
| 4 | Decision Tree Classifier | [`decision_tree_classifier/`](mlfromscratch/decision_tree_classifier/) | Iris, Breast Cancer | accuracy 0.911 / 0.939 |
| 5 | Random Forest Regressor | [`random_forest_regressor/`](mlfromscratch/random_forest_regressor/) | Wine Quality (red) | R² 0.495 (OOB 0.484) |
| 6 | Random Forest Classifier | [`random_forest_classifier/`](mlfromscratch/random_forest_classifier/) | Breast Cancer, Wine | accuracy 0.965 / 0.944 |
| 7 | Naive Bayes (Gaussian and Multinomial) | [`naive_bayes/`](mlfromscratch/naive_bayes/) | Wine, SMS Spam | accuracy 0.981 / 0.981 |
| 8 | KNN Regressor | [`knn_regressor/`](mlfromscratch/knn_regressor/) | Auto MPG | R² 0.803 (RMSE 3.53 mpg) |
| 9 | KNN Classifier | [`knn_classifier/`](mlfromscratch/knn_classifier/) | Wine, Breast Cancer | accuracy 0.944 / 0.965 |
| 10 | PCA | [`pca/`](mlfromscratch/pca/) | Breast Cancer, Wine | 10 of 30 components keep 95% of the variance |

Each model folder contains:

- **`model.py`**: the implementation
- **`demo.py`**: trains, tunes (with cross-validation) and evaluates the model on real data
- **`README.md`**: the theory, covering intuition, the model equation, assumptions, cost function and derivation,
  the algorithm step by step, a worked numerical example, usage, hyperparameters, results and pros/cons

All results come from the demos with fixed random seeds, so rerunning them reproduces the numbers.

## Quick start

```bash
git clone <this-repo-url> ml-from-scratch
cd ml-from-scratch

python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate

pip install -e .                 # only dependency: numpy
python run_demos.py              # run every demo (about 30 s)
python run_demos.py pca          # or just one; `python run_demos.py --list` for the names
python -m mlfromscratch.knn_classifier.demo    # each demo also runs on its own
```

Without installing, you can also run everything from the repository root after `pip install -r requirements.txt`.

## Using the models

Every estimator follows the same conventions:

| Method / attribute | Meaning |
|--------------------|---------|
| `fit(X, y)` | learn from data; returns `self`, so calls can be chained |
| `predict(X)` | predictions |
| `predict_proba(X)` | class probabilities (classifiers), columns ordered like `classes_` |
| `score(X, y)` | R² for regressors, accuracy for classifiers |
| `transform(X)` / `fit_transform(X)` | for PCA and the scalers |
| `get_params()` / `set_params(...)` | hyperparameters |
| attributes ending in `_` | learned values, e.g. `coef_`, `feature_importances_`, `explained_variance_ratio_` |

Supporting utilities, also written with NumPy only:

| Module | Contents |
|--------|----------|
| [`metrics.py`](mlfromscratch/metrics.py) | MSE, RMSE, MAE, R², accuracy, precision, recall, F1, confusion matrix, log loss, classification report |
| [`model_selection.py`](mlfromscratch/model_selection.py) | `train_test_split` (with `stratify`), `KFold`, `cross_val_score` |
| [`preprocessing.py`](mlfromscratch/preprocessing.py) | `StandardScaler`, `MinMaxScaler`, `LabelEncoder`, `OneHotEncoder` |
| [`feature_extraction.py`](mlfromscratch/feature_extraction.py) | `CountVectorizer` (bag of words) |
| [`datasets.py`](mlfromscratch/datasets.py) | `load_auto_mpg`, `load_wine_quality`, `load_breast_cancer`, `load_iris`, `load_wine`, `load_sms_spam` |

Example: a full pipeline with scaling, dimensionality reduction and a classifier:

```python
from mlfromscratch import PCA, KNNClassifier
from mlfromscratch.datasets import load_wine
from mlfromscratch.model_selection import train_test_split
from mlfromscratch.preprocessing import StandardScaler

X, y = load_wine(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

scaler = StandardScaler().fit(X_tr)                 # fit preprocessing on training data only
pca = PCA(n_components=2).fit(scaler.transform(X_tr))
knn = KNNClassifier(5).fit(pca.transform(scaler.transform(X_tr)), y_tr)
print(knn.score(pca.transform(scaler.transform(X_te)), y_te))   # 0.944
```

## Repository structure

```
ml-from-scratch/
├── data/                       real datasets (CSV) + download_data.py + README (sources, licence)
├── mlfromscratch/
│   ├── base.py                 BaseEstimator, mixins, input validation
│   ├── metrics.py  model_selection.py  preprocessing.py  feature_extraction.py  datasets.py
│   ├── _tree.py                shared CART engine (both trees, both forests)
│   ├── _forest.py              shared bagging / out-of-bag engine
│   ├── _neighbors.py           shared distance + nearest-neighbour search
│   ├── linear_regression/      model.py  demo.py  README.md
│   ├── logistic_regression/    ...
│   ├── decision_tree_regressor/
│   ├── decision_tree_classifier/
│   ├── random_forest_regressor/
│   ├── random_forest_classifier/
│   ├── naive_bayes/
│   ├── knn_regressor/
│   ├── knn_classifier/
│   └── pca/
├── tests/                      pytest suite (unit tests + scikit-learn parity tests)
├── run_demos.py                run all / selected demos
└── pyproject.toml  requirements.txt  requirements-dev.txt
```

## Datasets

Six public datasets from the UCI Machine Learning Repository (CC BY 4.0), already cleaned and committed:
Auto MPG, Wine Quality (red), Breast Cancer Wisconsin (Diagnostic), Iris, Wine and the SMS Spam Collection.
See [`data/README.md`](data/README.md) for sources, cleaning steps and citations. Rebuild them from the original sources
with `python data/download_data.py`.

## Tests

```bash
pip install -e ".[dev]"            # adds pytest
pytest                              # 49 tests; scikit-learn parity tests are skipped
pip install scikit-learn && pytest  # all 72 tests, including the parity checks
```

The parity tests check, for example, that linear regression and ridge match scikit-learn to $10^{-10}$, that
depth-limited trees give identical predictions, that Naive Bayes and KNN probabilities match exactly, and that PCA
components match up to sign. Random forests use different random number streams, so for them the tests check that
accuracy is comparable.

## Design choices

- **Readability over speed.** Plain NumPy, vectorised where it keeps the code clear: cumulative-sum split search in
  trees, matrix-multiplication distances in KNN, log-sum-exp in Naive Bayes. Random forests grow trees in Python, so
  they take seconds rather than milliseconds.
- **Numerical care.** Stable sigmoid and softmax, `lstsq` and SVD instead of explicit inverses, clipping inside logs,
  and centred sums of squares.
- **No data leakage in demos.** Scalers, vectorisers and PCA are always fitted on the training split only, and
  hyperparameters are chosen by cross-validation on the training split.

## References

- Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning*, 2nd ed., Springer, 2009.
- James, Witten, Hastie & Tibshirani, *An Introduction to Statistical Learning*, Springer.
- Bishop, *Pattern Recognition and Machine Learning*, Springer, 2006.

Model-specific references are listed at the end of each model's README.
