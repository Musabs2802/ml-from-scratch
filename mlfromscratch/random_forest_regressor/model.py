"""Random Forest Regressor from scratch: bagging + random feature subsets + averaging."""

from __future__ import annotations

import numpy as np

from .._forest import BaseForest
from ..base import RegressorMixin
from ..decision_tree_regressor import DecisionTreeRegressor
from ..metrics import r2_score


class RandomForestRegressor(RegressorMixin, BaseForest):
    """An average of many decorrelated regression trees.

    Each tree is grown (usually to full depth) on a bootstrap sample of the training set,
    and at every split it only considers a random subset of ``max_features`` features.
    The forest predicts the **mean** of the trees' predictions.

    Parameters
    ----------
    n_estimators : int
        Number of trees.
    max_features : None, int, float, "sqrt" or "log2"
        Features tried at each split. Default ``1/3`` follows Breiman's p/3 rule for regression.
    bootstrap : bool
        Train each tree on a bootstrap sample (sampling with replacement). If False, every tree
        sees the full data and only the feature sub-sampling makes the trees differ.
    max_samples : None, int or float
        Bootstrap sample size (default n).
    oob_score : bool
        Estimate the generalisation R^2 from out-of-bag samples (no separate validation set needed).
    max_depth, min_samples_split, min_samples_leaf : tree controls, see DecisionTreeRegressor.
    random_state : int or None

    Attributes
    ----------
    estimators_ : list of DecisionTreeRegressor
    feature_importances_ : ndarray of shape (n_features,)
        Mean variance-reduction importance over all trees.
    oob_score_ : float
        Out-of-bag R^2 (if ``oob_score=True``).
    oob_prediction_ : ndarray of shape (n_samples,)
    """

    def __init__(self, n_estimators: int = 100, max_depth=None, min_samples_split: int = 2,
                 min_samples_leaf: int = 1, max_features=1 / 3, bootstrap: bool = True,
                 max_samples=None, oob_score: bool = False, random_state=None):
        super().__init__(n_estimators=n_estimators, max_depth=max_depth,
                         min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf,
                         max_features=max_features, bootstrap=bootstrap, max_samples=max_samples,
                         oob_score=oob_score, random_state=random_state)

    def _encode_targets(self, y):
        return y.astype(float)

    def _make_tree(self, seed):
        return DecisionTreeRegressor(random_state=seed, **self._tree_params())

    def _tree_output(self, tree, X):
        return tree.predict(X)

    def _finalise_oob(self, oob_sum, oob_count, y):
        seen = oob_count > 0
        self.oob_prediction_ = np.full(len(y), np.nan)
        self.oob_prediction_[seen] = oob_sum[seen] / oob_count[seen]
        self.oob_score_ = r2_score(y[seen].astype(float), self.oob_prediction_[seen])

    def predict(self, X) -> np.ndarray:
        """Average of the individual trees' predictions."""
        return self._averaged_output(X)
