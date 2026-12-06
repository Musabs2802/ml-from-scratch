"""Decision Tree Classifier from scratch (CART with Gini impurity or entropy)."""

from __future__ import annotations

import numpy as np

from .._tree import BaseDecisionTree
from ..base import ClassifierMixin


class DecisionTreeClassifier(ClassifierMixin, BaseDecisionTree):
    """Classification tree: recursively split the data to make each leaf as "pure" as possible.

    Each leaf stores the **class proportions** of its training samples. ``predict``
    returns the majority class and ``predict_proba`` the proportions.

    Parameters
    ----------
    criterion : {"gini", "entropy"}
        Impurity measure. Gini = 1 - sum_k p_k^2, entropy = -sum_k p_k log2 p_k.
    max_depth, min_samples_split, min_samples_leaf, max_features,
    min_impurity_decrease, random_state :
        See :class:`mlfromscratch._tree.BaseDecisionTree`.

    Attributes
    ----------
    classes_ : ndarray of shape (K,)
    tree_ : Node
    feature_importances_ : ndarray of shape (n_features,)
    """

    def __init__(self, criterion: str = "gini", max_depth=None, min_samples_split: int = 2,
                 min_samples_leaf: int = 1, max_features=None, min_impurity_decrease: float = 0.0,
                 random_state=None):
        super().__init__(max_depth=max_depth, min_samples_split=min_samples_split,
                         min_samples_leaf=min_samples_leaf, max_features=max_features,
                         min_impurity_decrease=min_impurity_decrease, random_state=random_state)
        self.criterion = criterion

    # ---- impurity measures -----------------------------------------------------------
    def _impurity_from_proportions(self, p: np.ndarray) -> np.ndarray:
        """Impurity for class-proportion vectors along the last axis."""
        if self.criterion == "gini":
            return 1.0 - np.sum(p * p, axis=-1)
        if self.criterion == "entropy":
            with np.errstate(divide="ignore", invalid="ignore"):
                terms = np.where(p > 0, p * np.log2(p), 0.0)   # 0 * log 0 is defined as 0
            return -np.sum(terms, axis=-1)
        raise ValueError(f"criterion must be 'gini' or 'entropy', got {self.criterion!r}.")

    def _encode_targets(self, y):
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self.n_classes_ = len(self.classes_)
        return y_idx

    def _node_value(self, y):
        return np.bincount(y, minlength=self.n_classes_) / len(y)

    def _node_impurity(self, y) -> float:
        return float(self._impurity_from_proportions(self._node_value(y)))

    def _children_impurity(self, ys) -> np.ndarray:
        """Weighted impurity of both children for every split position, using cumulative class counts."""
        n = len(ys)
        onehot = np.zeros((n, self.n_classes_))
        onehot[np.arange(n), ys] = 1.0
        left_counts = np.cumsum(onehot, axis=0)[:-1]          # (n-1, K): counts in the left child
        right_counts = left_counts[-1] + onehot[-1] - left_counts
        n_left = np.arange(1, n)[:, None]
        n_right = n - n_left
        imp_l = self._impurity_from_proportions(left_counts / n_left)
        imp_r = self._impurity_from_proportions(right_counts / n_right)
        return (n_left[:, 0] * imp_l + n_right[:, 0] * imp_r) / n

    # ---- prediction ------------------------------------------------------------------
    def predict_proba(self, X) -> np.ndarray:
        """Class proportions of the leaf each sample falls into; columns follow ``classes_``."""
        return self._predict_values(X)

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def _format_value(self, value) -> str:
        k = int(np.argmax(value))
        dist = ", ".join(f"{p:.2f}" for p in value)
        return f"class: {self.classes_[k]}  (proba [{dist}])"
