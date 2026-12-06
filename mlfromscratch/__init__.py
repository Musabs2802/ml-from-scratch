"""ML From Scratch: classic machine learning models built with NumPy and maths only."""

from .linear_regression import LinearRegression
from .logistic_regression import LogisticRegression
from .decision_tree_regressor import DecisionTreeRegressor

__version__ = "0.1.0"

__all__ = [
    "LinearRegression",
    "LogisticRegression",
    "DecisionTreeRegressor",
]
