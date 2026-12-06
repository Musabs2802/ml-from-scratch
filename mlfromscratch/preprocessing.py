"""Feature scaling and label/categorical encoding."""

from __future__ import annotations

import numpy as np

from .base import BaseEstimator, TransformerMixin, check_array, check_is_fitted


class StandardScaler(BaseEstimator, TransformerMixin):
    r"""Standardise features to zero mean and unit variance: z = (x - mu) / sigma.

    Many models (gradient descent, KNN, PCA, regularised models) behave much better when
    every feature is on the same scale. Fit on the training set only, then apply the same
    ``mean_`` and ``scale_`` to the test set, so no test information leaks into training.
    """

    def __init__(self, with_mean: bool = True, with_std: bool = True):
        self.with_mean = with_mean
        self.with_std = with_std

    def fit(self, X, y=None):
        X = check_array(X)
        self.mean_ = X.mean(axis=0) if self.with_mean else np.zeros(X.shape[1])
        std = X.std(axis=0) if self.with_std else np.ones(X.shape[1])
        # A constant feature has std 0; leave it unscaled instead of dividing by zero.
        self.scale_ = np.where(std == 0, 1.0, std)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "mean_")
        return (check_array(X) - self.mean_) / self.scale_

    def inverse_transform(self, Z):
        check_is_fitted(self, "mean_")
        return check_array(Z) * self.scale_ + self.mean_


class MinMaxScaler(BaseEstimator, TransformerMixin):
    """Rescale every feature to the range [0, 1]: x' = (x - min) / (max - min)."""

    def fit(self, X, y=None):
        X = check_array(X)
        self.data_min_ = X.min(axis=0)
        data_range = X.max(axis=0) - self.data_min_
        self.data_range_ = np.where(data_range == 0, 1.0, data_range)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "data_min_")
        return (check_array(X) - self.data_min_) / self.data_range_

    def inverse_transform(self, Z):
        check_is_fitted(self, "data_min_")
        return check_array(Z) * self.data_range_ + self.data_min_


class LabelEncoder(BaseEstimator):
    """Map arbitrary class labels (e.g. ``'spam'``, ``'ham'``) to integers 0..K-1."""

    def fit(self, y):
        self.classes_ = np.unique(np.asarray(y))
        return self

    def transform(self, y):
        check_is_fitted(self, "classes_")
        y = np.asarray(y)
        unknown = ~np.isin(y, self.classes_)
        if unknown.any():
            raise ValueError(f"Unseen labels: {np.unique(y[unknown]).tolist()}")
        return np.searchsorted(self.classes_, y)

    def fit_transform(self, y):
        return self.fit(y).transform(y)

    def inverse_transform(self, codes):
        check_is_fitted(self, "classes_")
        return self.classes_[np.asarray(codes, dtype=int)]


class OneHotEncoder(BaseEstimator, TransformerMixin):
    """Turn each categorical column into one 0/1 column per category.

    With ``drop_first=True`` the first category of every column is dropped. Use this
    for linear regression with an intercept, otherwise the dummy columns always sum to
    1 and are perfectly collinear with the intercept (the "dummy-variable trap").
    """

    def __init__(self, drop_first: bool = False):
        self.drop_first = drop_first

    def fit(self, X, y=None):
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        self.categories_ = [np.unique(X[:, j]) for j in range(X.shape[1])]
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "categories_")
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        blocks = []
        for j, cats in enumerate(self.categories_):
            block = (X[:, j][:, None] == cats[None, :]).astype(float)
            blocks.append(block[:, 1:] if self.drop_first else block)
        return np.hstack(blocks)

    def get_feature_names(self, input_features=None) -> list[str]:
        check_is_fitted(self, "categories_")
        if input_features is None:
            input_features = [f"x{j}" for j in range(self.n_features_in_)]
        names = []
        for name, cats in zip(input_features, self.categories_):
            kept = cats[1:] if self.drop_first else cats
            names.extend(f"{name}_{c}" for c in kept)
        return names


def add_intercept(X) -> np.ndarray:
    """Prepend a column of ones so the intercept can be treated as weight w_0."""
    X = check_array(X)
    return np.hstack([np.ones((X.shape[0], 1)), X])
