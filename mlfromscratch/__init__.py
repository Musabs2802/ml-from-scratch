"""ML From Scratch: classic machine learning models built with NumPy and maths only."""

from .linear_regression import LinearRegression
from .logistic_regression import LogisticRegression
from .decision_tree_regressor import DecisionTreeRegressor
from .decision_tree_classifier import DecisionTreeClassifier
from .random_forest_regressor import RandomForestRegressor
from .random_forest_classifier import RandomForestClassifier
from .naive_bayes import GaussianNB, MultinomialNB
from .knn_regressor import KNNRegressor
from .knn_classifier import KNNClassifier
from .pca import PCA

__version__ = "0.1.0"

__all__ = [
    "LinearRegression",
    "LogisticRegression",
    "DecisionTreeRegressor",
    "DecisionTreeClassifier",
    "RandomForestRegressor",
    "RandomForestClassifier",
    "GaussianNB",
    "MultinomialNB",
    "KNNRegressor",
    "KNNClassifier",
    "PCA",
]
