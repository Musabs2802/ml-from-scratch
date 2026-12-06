"""Shared engine for random forests: bootstrap aggregation (bagging) of randomised CART trees."""

from __future__ import annotations

import numpy as np

from .base import (BaseEstimator, check_array, check_is_fitted, check_n_features,
                   check_random_state, check_X_y)


class BaseForest(BaseEstimator):
    """Train ``n_estimators`` decision trees, each on a bootstrap sample with random feature subsets.

    Subclasses provide ``_make_tree``, ``_encode_targets``, ``_tree_output`` (one tree's
    prediction in a form that can be averaged), ``_finalise_oob`` and the public ``predict``.
    """

    def __init__(self, n_estimators: int = 100, max_depth=None, min_samples_split: int = 2,
                 min_samples_leaf: int = 1, max_features="sqrt", bootstrap: bool = True,
                 max_samples=None, oob_score: bool = False, random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.max_samples = max_samples
        self.oob_score = oob_score
        self.random_state = random_state

    # ---- hooks -----------------------------------------------------------------------
    def _make_tree(self, seed):
        raise NotImplementedError

    def _encode_targets(self, y):
        return y

    def _tree_output(self, tree, X) -> np.ndarray:
        raise NotImplementedError

    def _finalise_oob(self, oob_sum, oob_count, y):
        raise NotImplementedError

    # ---- fitting ---------------------------------------------------------------------
    def _tree_params(self) -> dict:
        return dict(max_depth=self.max_depth, min_samples_split=self.min_samples_split,
                    min_samples_leaf=self.min_samples_leaf, max_features=self.max_features)

    def _n_bootstrap(self, n: int) -> int:
        if self.max_samples is None:
            return n
        if isinstance(self.max_samples, float):
            return max(1, int(round(self.max_samples * n)))
        return int(self.max_samples)

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        if self.n_estimators < 1:
            raise ValueError("n_estimators must be >= 1.")
        if self.oob_score and not self.bootstrap:
            raise ValueError("oob_score requires bootstrap=True.")
        y_enc = self._encode_targets(y)
        n = X.shape[0]
        self.n_features_in_ = X.shape[1]
        rng = check_random_state(self.random_state)
        m = self._n_bootstrap(n)

        self.estimators_ = []
        oob_sum = oob_count = None
        for _ in range(self.n_estimators):
            if self.bootstrap:
                idx = rng.integers(0, n, size=m)        # sample n rows WITH replacement
            else:
                idx = np.arange(n)
            tree = self._make_tree(seed=int(rng.integers(0, 2**31 - 1)))
            tree.fit(X[idx], y_enc[idx])
            self.estimators_.append(tree)

            if self.oob_score:
                oob = np.ones(n, dtype=bool)
                oob[idx] = False                         # ~36.8% of rows are never drawn
                if oob.any():
                    out = self._tree_output(tree, X[oob])
                    if oob_sum is None:
                        oob_sum = np.zeros((n,) + out.shape[1:])
                        oob_count = np.zeros(n)
                    oob_sum[oob] += out
                    oob_count[oob] += 1

        self.feature_importances_ = np.mean([t.feature_importances_ for t in self.estimators_], axis=0)
        if self.oob_score:
            if oob_sum is None or not (oob_count > 0).any():
                raise ValueError("No out-of-bag samples; increase n_estimators.")
            self._finalise_oob(oob_sum, oob_count, y)
        return self

    def _averaged_output(self, X) -> np.ndarray:
        check_is_fitted(self, "estimators_")
        X = check_array(X)
        check_n_features(self, X)
        total = self._tree_output(self.estimators_[0], X)
        for tree in self.estimators_[1:]:
            total = total + self._tree_output(tree, X)
        return total / len(self.estimators_)
