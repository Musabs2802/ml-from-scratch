"""K-Nearest Neighbours Classifier from scratch."""

from __future__ import annotations

import numpy as np

from .._neighbors import BaseKNN
from ..base import ClassifierMixin


class KNNClassifier(ClassifierMixin, BaseKNN):
    """Predict the class that wins the (weighted) vote among the k nearest training samples.

        score_c(x) = sum_{i in N_k(x)} w_i * [y_i == c]
        P(y = c | x) = score_c(x) / sum_c' score_c'(x)
        y_hat(x) = argmax_c score_c(x)

    with w_i = 1 (``weights="uniform"``, majority vote) or w_i = 1 / d(x, x_i).
    Ties are broken in favour of the class that comes first in ``classes_``.

    Parameters
    ----------
    n_neighbors, weights, metric, p, batch_size :
        See :class:`mlfromscratch._neighbors.BaseKNN`. Standardise features first.

    Attributes
    ----------
    classes_ : ndarray of shape (K,)
    """

    def fit(self, X, y):
        y = self._fit(X, y)
        self.classes_, self._y_idx = np.unique(y, return_inverse=True)
        return self

    def predict_proba(self, X) -> np.ndarray:
        """Share of the (weighted) vote received by each class; columns follow ``classes_``."""
        dist, idx = self.kneighbors(X)
        w = self._neighbor_weights(dist)
        votes = np.zeros((len(dist), len(self.classes_)))
        neighbor_classes = self._y_idx[idx]                      # (n_queries, k)
        for c in range(len(self.classes_)):
            votes[:, c] = np.sum(w * (neighbor_classes == c), axis=1)
        return votes / votes.sum(axis=1, keepdims=True)

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
