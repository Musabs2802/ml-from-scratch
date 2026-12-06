"""Decision Tree Regressor from scratch (CART with squared-error / variance reduction)."""

from __future__ import annotations

import numpy as np

from .._tree import BaseDecisionTree
from ..base import RegressorMixin


class DecisionTreeRegressor(RegressorMixin, BaseDecisionTree):
    """Regression tree: recursively split the data to minimise the squared error in each leaf.

    Each leaf predicts the **mean** target of the training samples that reach it.
    The split criterion is the weighted variance (MSE) of the two children::

        I(node) = (1/n) * sum_i (y_i - mean(y))^2
        children = (n_L * I(L) + n_R * I(R)) / n

    See :class:`mlfromscratch._tree.BaseDecisionTree` for the parameters
    (``max_depth``, ``min_samples_split``, ``min_samples_leaf``, ``max_features``,
    ``min_impurity_decrease``, ``random_state``).

    Attributes
    ----------
    tree_ : Node
        Root of the fitted tree.
    feature_importances_ : ndarray of shape (n_features,)
        Total (normalised) variance reduction contributed by each feature.
    """

    def _encode_targets(self, y):
        return y.astype(float)

    def _node_value(self, y):
        return float(np.mean(y))

    def _node_impurity(self, y) -> float:
        return float(np.var(y))

    def _children_impurity(self, ys) -> np.ndarray:
        """Weighted MSE of the children for every split position, in O(n) using cumulative sums.

        SSE(S) = sum(y^2) - (sum y)^2 / |S|   ->   children = (SSE_L + SSE_R) / n
        """
        n = len(ys)
        ys = ys - ys.mean()                          # centring improves numerical accuracy
        csum, csq = np.cumsum(ys), np.cumsum(ys * ys)
        n_left = np.arange(1, n)
        sum_l, sq_l = csum[:-1], csq[:-1]
        sum_r, sq_r = csum[-1] - sum_l, csq[-1] - sq_l
        sse_l = sq_l - sum_l ** 2 / n_left
        sse_r = sq_r - sum_r ** 2 / (n - n_left)
        return (sse_l + sse_r) / n

    def predict(self, X) -> np.ndarray:
        return self._predict_values(X).ravel()

    def _format_value(self, value) -> str:
        return f"value: {value:.3f}"
