"""Random Forest Classifier from scratch: bagging + random feature subsets + soft voting."""

from __future__ import annotations

import numpy as np

from .._forest import BaseForest
from ..base import ClassifierMixin
from ..decision_tree_classifier import DecisionTreeClassifier


class RandomForestClassifier(ClassifierMixin, BaseForest):
    """An ensemble of decorrelated classification trees that vote.

    Each tree is grown to full depth on a bootstrap sample and considers ``max_features``
    random features at each split. The forest **averages the trees' class probabilities**
    (soft voting) and predicts the class with the highest average probability.

    Parameters
    ----------
    n_estimators : int
        Number of trees.
    criterion : {"gini", "entropy"}
        Split criterion of each tree.
    max_features : None, int, float, "sqrt" or "log2"
        Features tried at each split. Default ``"sqrt"`` (the usual choice for classification).
    bootstrap, max_samples, oob_score, max_depth, min_samples_split, min_samples_leaf, random_state :
        See :class:`mlfromscratch.random_forest_regressor.RandomForestRegressor`.

    Attributes
    ----------
    classes_ : ndarray of shape (K,)
    estimators_ : list of DecisionTreeClassifier
    feature_importances_ : ndarray of shape (n_features,)
    oob_score_ : float
        Out-of-bag accuracy (if ``oob_score=True``).
    oob_decision_function_ : ndarray of shape (n_samples, K)
        Out-of-bag class probabilities.
    """

    def __init__(self, n_estimators: int = 100, criterion: str = "gini", max_depth=None,
                 min_samples_split: int = 2, min_samples_leaf: int = 1, max_features="sqrt",
                 bootstrap: bool = True, max_samples=None, oob_score: bool = False, random_state=None):
        super().__init__(n_estimators=n_estimators, max_depth=max_depth,
                         min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf,
                         max_features=max_features, bootstrap=bootstrap, max_samples=max_samples,
                         oob_score=oob_score, random_state=random_state)
        self.criterion = criterion

    def _encode_targets(self, y):
        # Trees are trained on integer codes 0..K-1 so their outputs can be aligned.
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        return y_idx

    def _make_tree(self, seed):
        return DecisionTreeClassifier(criterion=self.criterion, random_state=seed, **self._tree_params())

    def _tree_output(self, tree, X):
        """One tree's probabilities placed in the forest's K columns.

        A bootstrap sample can miss a class entirely; that tree then has fewer columns,
        so its columns are scattered into the right positions (missing classes get 0).
        """
        proba = np.zeros((X.shape[0], len(self.classes_)))
        proba[:, tree.classes_] = tree.predict_proba(X)
        return proba

    def _finalise_oob(self, oob_sum, oob_count, y):
        seen = oob_count > 0
        self.oob_decision_function_ = np.full(oob_sum.shape, np.nan)
        self.oob_decision_function_[seen] = oob_sum[seen] / oob_count[seen, None]
        pred = self.classes_[np.argmax(self.oob_decision_function_[seen], axis=1)]
        self.oob_score_ = float(np.mean(pred == y[seen]))

    def predict_proba(self, X) -> np.ndarray:
        """Average of the trees' class probabilities (soft voting); columns follow ``classes_``."""
        return self._averaged_output(X)

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
