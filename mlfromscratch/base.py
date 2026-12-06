"""Base classes and input-validation helpers shared by every model.

The API mirrors scikit-learn so the models feel familiar:

* ``fit(X, y)`` learns parameters and returns ``self`` (so calls can be chained)
* ``predict(X)`` returns predictions
* ``score(X, y)`` returns R^2 for regressors and accuracy for classifiers
* learned attributes end with an underscore, e.g. ``coef_``, ``classes_``
"""

from __future__ import annotations

import inspect

import numpy as np


class NotFittedError(RuntimeError):
    """Raised when ``predict``/``transform`` is called before ``fit``."""


class BaseEstimator:
    """Gives every model ``get_params``, ``set_params`` and a readable ``repr``."""

    @classmethod
    def _param_names(cls) -> list[str]:
        signature = inspect.signature(cls.__init__)
        return [
            name for name, p in signature.parameters.items()
            if name != "self" and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
        ]

    def get_params(self) -> dict:
        """Return the constructor (hyper)parameters as a dict."""
        return {name: getattr(self, name) for name in self._param_names()}

    def set_params(self, **params) -> "BaseEstimator":
        """Set hyperparameters, e.g. ``model.set_params(max_depth=3)``."""
        valid = set(self._param_names())
        for key, value in params.items():
            if key not in valid:
                raise ValueError(f"Invalid parameter {key!r} for {type(self).__name__}.")
            setattr(self, key, value)
        return self

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.get_params().items())
        return f"{type(self).__name__}({args})"


class RegressorMixin:
    """Adds ``score`` = coefficient of determination R^2."""

    _estimator_type = "regressor"

    def score(self, X, y) -> float:
        from .metrics import r2_score

        return r2_score(y, self.predict(X))


class ClassifierMixin:
    """Adds ``score`` = accuracy."""

    _estimator_type = "classifier"

    def score(self, X, y) -> float:
        from .metrics import accuracy_score

        return accuracy_score(y, self.predict(X))


class TransformerMixin:
    """Adds ``fit_transform``."""

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)


# ----------------------------------------------------------------------------------------
# Validation helpers
# ----------------------------------------------------------------------------------------

def check_array(X, *, dtype=float, ensure_2d: bool = True) -> np.ndarray:
    """Convert ``X`` to a NumPy array and check it is finite and (optionally) 2-D."""
    X = np.asarray(X, dtype=dtype)
    if ensure_2d:
        if X.ndim == 1:
            raise ValueError(
                "Expected a 2-D array of shape (n_samples, n_features), got a 1-D array. "
                "Reshape with X.reshape(-1, 1) for a single feature or X.reshape(1, -1) "
                "for a single sample."
            )
        if X.ndim != 2:
            raise ValueError(f"Expected a 2-D array, got {X.ndim} dimensions.")
    if X.shape[0] == 0:
        raise ValueError("Found an array with 0 samples.")
    if np.issubdtype(X.dtype, np.floating) and not np.all(np.isfinite(X)):
        raise ValueError("Input contains NaN or infinity.")
    return X


def check_X_y(X, y, *, y_numeric: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Validate a feature matrix and a target vector with matching lengths."""
    X = check_array(X)
    y = np.asarray(y)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y.ravel()
    if y.ndim != 1:
        raise ValueError(f"y must be 1-D, got shape {y.shape}.")
    if len(y) != len(X):
        raise ValueError(f"X has {len(X)} samples but y has {len(y)}.")
    if y_numeric:
        y = y.astype(float)
        if not np.all(np.isfinite(y)):
            raise ValueError("y contains NaN or infinity.")
    return X, y


def check_is_fitted(model, attribute: str) -> None:
    """Raise ``NotFittedError`` if ``model`` has no ``attribute`` yet."""
    if not hasattr(model, attribute):
        raise NotFittedError(
            f"This {type(model).__name__} instance is not fitted yet. "
            "Call 'fit' with appropriate arguments first."
        )


def check_n_features(model, X: np.ndarray) -> None:
    """Make sure ``X`` has as many columns as the data the model was fitted on."""
    if X.shape[1] != model.n_features_in_:
        raise ValueError(
            f"X has {X.shape[1]} features, but {type(model).__name__} was fitted "
            f"with {model.n_features_in_} features."
        )


def check_random_state(seed) -> np.random.Generator:
    """Turn ``None``, an int or a Generator into a ``np.random.Generator``."""
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)
