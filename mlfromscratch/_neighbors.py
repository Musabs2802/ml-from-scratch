"""Shared engine for k-nearest-neighbour models: distances and neighbour search."""

from __future__ import annotations

import numpy as np

from .base import BaseEstimator, check_array, check_is_fitted, check_n_features, check_X_y


def pairwise_distances(A, B, metric: str = "euclidean", p: float = 2.0) -> np.ndarray:
    """Distance between every row of ``A`` (m, d) and every row of ``B`` (n, d) -> (m, n).

    * euclidean: sqrt(sum (a - b)^2), computed as sqrt(|a|^2 + |b|^2 - 2 a.b) (fast, via matmul)
    * manhattan: sum |a - b|
    * minkowski: (sum |a - b|^p)^(1/p)  (p=1 manhattan, p=2 euclidean)
    """
    A, B = np.asarray(A, dtype=float), np.asarray(B, dtype=float)
    if metric == "euclidean" or (metric == "minkowski" and p == 2):
        sq = (A * A).sum(axis=1)[:, None] + (B * B).sum(axis=1)[None, :] - 2.0 * A @ B.T
        return np.sqrt(np.maximum(sq, 0.0))          # clip tiny negatives from rounding
    if metric == "manhattan" or (metric == "minkowski" and p == 1):
        return np.abs(A[:, None, :] - B[None, :, :]).sum(axis=2)
    if metric == "minkowski":
        if p <= 0:
            raise ValueError("p must be > 0.")
        return (np.abs(A[:, None, :] - B[None, :, :]) ** p).sum(axis=2) ** (1.0 / p)
    raise ValueError(f"Unknown metric {metric!r}; use 'euclidean', 'manhattan' or 'minkowski'.")


class BaseKNN(BaseEstimator):
    """Stores the training data ("lazy learning") and finds the k nearest training points.

    Parameters
    ----------
    n_neighbors : int
        Number of neighbours k.
    weights : {"uniform", "distance"}
        ``"uniform"``: every neighbour counts equally. ``"distance"``: weight 1/d, so closer
        neighbours count more (an exact match at d = 0 takes all the weight).
    metric : {"euclidean", "manhattan", "minkowski"}
    p : float
        Power for the Minkowski metric.
    batch_size : int
        Number of query rows processed at once (bounds memory use of the distance matrix).
    """

    def __init__(self, n_neighbors: int = 5, weights: str = "uniform", metric: str = "euclidean",
                 p: float = 2.0, batch_size: int = 512):
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.metric = metric
        self.p = p
        self.batch_size = batch_size

    def _fit(self, X, y):
        X, y = check_X_y(X, y)
        if self.n_neighbors < 1:
            raise ValueError("n_neighbors must be >= 1.")
        if self.n_neighbors > len(X):
            raise ValueError(f"n_neighbors={self.n_neighbors} > number of training samples ({len(X)}).")
        if self.weights not in ("uniform", "distance"):
            raise ValueError("weights must be 'uniform' or 'distance'.")
        self._X = X                       # "training" = memorising the data
        self.n_features_in_ = X.shape[1]
        return y

    def kneighbors(self, X, n_neighbors: int | None = None):
        """Return (distances, indices) of the k nearest training points, sorted by distance."""
        check_is_fitted(self, "_X")
        X = check_array(X)
        check_n_features(self, X)
        k = n_neighbors or self.n_neighbors
        dists, idxs = [], []
        for start in range(0, len(X), self.batch_size):
            D = pairwise_distances(X[start:start + self.batch_size], self._X, self.metric, self.p)
            # argpartition finds the k smallest in O(n) without sorting everything ...
            part = np.argpartition(D, k - 1, axis=1)[:, :k]
            part_d = np.take_along_axis(D, part, axis=1)
            # ... then only those k are sorted (stable sort -> ties keep lower index first).
            order = np.argsort(part_d, axis=1, kind="stable")
            idxs.append(np.take_along_axis(part, order, axis=1))
            dists.append(np.take_along_axis(part_d, order, axis=1))
        return np.vstack(dists), np.vstack(idxs)

    def _neighbor_weights(self, dist: np.ndarray) -> np.ndarray:
        if self.weights == "uniform":
            return np.ones_like(dist)
        with np.errstate(divide="ignore"):
            w = 1.0 / dist
        exact = np.isinf(w)
        rows = exact.any(axis=1)
        # If a query coincides with training point(s), only those exact matches vote.
        w[rows] = exact[rows].astype(float)
        return w
