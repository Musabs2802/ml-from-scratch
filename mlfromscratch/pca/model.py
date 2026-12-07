"""Principal Component Analysis (PCA) from scratch: eigendecomposition or SVD."""

from __future__ import annotations

import numpy as np

from ..base import BaseEstimator, TransformerMixin, check_array, check_is_fitted, check_n_features


class PCA(TransformerMixin, BaseEstimator):
    r"""Project data onto the orthogonal directions of maximum variance.

    1. Centre the data:                        X_c = X - mean
    2. Find the principal axes:                eigenvectors of  C = X_c^T X_c / (n - 1)
       (equivalently the right singular vectors V of  X_c = U S V^T)
    3. Keep the first k axes and project:      Z = X_c @ V_k

    Parameters
    ----------
    n_components : None, int or float in (0, 1)
        ``None`` keeps all components; an int keeps that many; a float keeps the
        smallest number of components whose cumulative explained variance >= that fraction.
    solver : {"svd", "eigen"}
        ``"svd"`` factorises X_c directly (numerically more stable, the default).
        ``"eigen"`` diagonalises the covariance matrix (the textbook derivation).
    whiten : bool
        Divide each component score by its standard deviation so every output has unit variance.

    Attributes
    ----------
    components_ : ndarray of shape (k, n_features)
        Principal axes (unit vectors, rows), sorted by explained variance.
    explained_variance_ : ndarray of shape (k,)
        Variance of the data along each axis = eigenvalues of the covariance matrix.
    explained_variance_ratio_ : ndarray of shape (k,)
        Share of the total variance captured by each component.
    singular_values_ : ndarray of shape (k,)
    mean_ : ndarray of shape (n_features,)
    n_components_ : int
    """

    def __init__(self, n_components=None, solver: str = "svd", whiten: bool = False):
        self.n_components = n_components
        self.solver = solver
        self.whiten = whiten

    def fit(self, X, y=None):
        X = check_array(X)
        n, d = X.shape
        if n < 2:
            raise ValueError("PCA needs at least 2 samples.")
        self.n_features_in_ = d
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_

        if self.solver == "svd":
            # X_c = U S V^T  ->  C = V (S^2 / (n-1)) V^T, so eigenvalues = S^2 / (n-1)
            _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
            eigenvalues, components = S ** 2 / (n - 1), Vt
        elif self.solver == "eigen":
            C = Xc.T @ Xc / (n - 1)                      # covariance matrix (d x d)
            eigenvalues, eigenvectors = np.linalg.eigh(C)  # symmetric -> real, ascending order
            order = np.argsort(eigenvalues)[::-1]
            eigenvalues = np.clip(eigenvalues[order], 0.0, None)
            components = eigenvectors[:, order].T
        else:
            raise ValueError(f"solver must be 'svd' or 'eigen', got {self.solver!r}.")

        # Eigenvectors are only defined up to sign; make the largest |loading| of each
        # component positive so results are reproducible across solvers and platforms.
        max_abs = np.argmax(np.abs(components), axis=1)
        signs = np.sign(components[np.arange(len(components)), max_abs])
        components = components * signs[:, None]

        total_var = eigenvalues.sum()
        ratio = eigenvalues / total_var if total_var > 0 else np.zeros_like(eigenvalues)
        k = self._resolve_n_components(ratio, min(n, d))

        self.n_components_ = k
        self.components_ = components[:k]
        self.explained_variance_ = eigenvalues[:k]
        self.explained_variance_ratio_ = ratio[:k]
        self.singular_values_ = np.sqrt(eigenvalues[:k] * (n - 1))
        self.noise_variance_ = float(eigenvalues[k:].mean()) if k < len(eigenvalues) else 0.0
        return self

    def _resolve_n_components(self, ratio, max_k):
        nc = self.n_components
        if nc is None:
            return max_k
        if isinstance(nc, float):
            if not 0 < nc < 1:
                raise ValueError("A float n_components must be in (0, 1).")
            # smallest k with cumulative ratio >= nc (small tolerance for rounding)
            return int(np.searchsorted(np.cumsum(ratio), nc - 1e-12) + 1)
        nc = int(nc)
        if not 1 <= nc <= max_k:
            raise ValueError(f"n_components must be between 1 and {max_k}, got {nc}.")
        return nc

    def transform(self, X):
        """Coordinates of X in the principal-component basis: Z = (X - mean) @ V_k."""
        check_is_fitted(self, "components_")
        X = check_array(X)
        check_n_features(self, X)
        Z = (X - self.mean_) @ self.components_.T
        if self.whiten:
            Z = Z / np.sqrt(self.explained_variance_)
        return Z

    def inverse_transform(self, Z):
        """Map component scores back to the original space: X_hat = Z @ V_k^T + mean."""
        check_is_fitted(self, "components_")
        Z = check_array(Z)
        if self.whiten:
            Z = Z * np.sqrt(self.explained_variance_)
        return Z @ self.components_ + self.mean_

    def reconstruction_error(self, X) -> float:
        """Mean squared error between X and its reconstruction from k components."""
        X = check_array(X)
        return float(np.mean((X - self.inverse_transform(self.transform(X))) ** 2))
