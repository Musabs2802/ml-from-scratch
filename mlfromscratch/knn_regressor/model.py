"""K-Nearest Neighbours Regressor from scratch."""

from __future__ import annotations

import numpy as np

from .._neighbors import BaseKNN
from ..base import RegressorMixin


class KNNRegressor(RegressorMixin, BaseKNN):
    """Predict the (weighted) average target of the k nearest training samples.

        y_hat(x) = sum_{i in N_k(x)} w_i * y_i / sum_{i in N_k(x)} w_i

    with w_i = 1 (``weights="uniform"``) or w_i = 1 / d(x, x_i) (``weights="distance"``).

    Parameters
    ----------
    n_neighbors, weights, metric, p, batch_size :
        See :class:`mlfromscratch._neighbors.BaseKNN`.

    Notes
    -----
    Distances are dominated by features with large numeric ranges, so **standardise the
    features** (e.g. with ``StandardScaler``) before using KNN.
    """

    def fit(self, X, y):
        self._y = self._fit(X, y).astype(float)
        return self

    def predict(self, X) -> np.ndarray:
        dist, idx = self.kneighbors(X)
        w = self._neighbor_weights(dist)
        return np.sum(w * self._y[idx], axis=1) / np.sum(w, axis=1)
