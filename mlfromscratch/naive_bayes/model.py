"""Naive Bayes classifiers from scratch: Gaussian (continuous features) and Multinomial (counts)."""

from __future__ import annotations

import numpy as np

from ..base import (BaseEstimator, ClassifierMixin, check_array, check_is_fitted,
                    check_n_features, check_X_y)


def logsumexp(A, axis=1):
    """log(sum(exp(A))) computed without overflow: m + log(sum(exp(A - m)))."""
    m = np.max(A, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(A - m), axis=axis, keepdims=True))).squeeze(axis)


class _BaseNB(ClassifierMixin, BaseEstimator):
    """Shared prediction logic. Subclasses implement ``_joint_log_likelihood``:

        log P(y = k) + log P(x | y = k)    for every class k   -> shape (n_samples, K)
    """

    def _joint_log_likelihood(self, X) -> np.ndarray:
        raise NotImplementedError

    def _check_fit_priors(self, y):
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self.class_count_ = np.bincount(y_idx).astype(float)
        if self.priors is not None:
            priors = np.asarray(self.priors, dtype=float)
            if len(priors) != len(self.classes_) or not np.isclose(priors.sum(), 1.0):
                raise ValueError("priors must have one entry per class and sum to 1.")
            self.class_prior_ = priors
        else:
            self.class_prior_ = self.class_count_ / self.class_count_.sum()
        return y_idx

    def predict_log_proba(self, X) -> np.ndarray:
        """log P(y = k | x), normalised with log-sum-exp (Bayes' rule denominator)."""
        jll = self._joint_log_likelihood(X)
        return jll - logsumexp(jll, axis=1)[:, None]

    def predict_proba(self, X) -> np.ndarray:
        return np.exp(self.predict_log_proba(X))

    def predict(self, X) -> np.ndarray:
        # The evidence P(x) is the same for every class, so the arg-max of the joint is enough.
        return self.classes_[np.argmax(self._joint_log_likelihood(X), axis=1)]


class GaussianNB(_BaseNB):
    r"""Naive Bayes with a Gaussian likelihood for each (class, feature) pair.

        P(x_j | y = k) = N(x_j; mu_kj, sigma2_kj)

    Parameters
    ----------
    var_smoothing : float
        Fraction of the largest feature variance added to every variance, which keeps
        the model stable when a feature is (nearly) constant within a class.
    priors : array-like of shape (K,) or None
        Fixed class priors. If None they are estimated from class frequencies.

    Attributes
    ----------
    classes_, class_prior_, class_count_
    theta_ : ndarray of shape (K, n_features)
        Per-class feature means.
    var_ : ndarray of shape (K, n_features)
        Per-class feature variances (after smoothing).
    """

    def __init__(self, var_smoothing: float = 1e-9, priors=None):
        self.var_smoothing = var_smoothing
        self.priors = priors

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        y_idx = self._check_fit_priors(y)
        self.n_features_in_ = X.shape[1]
        K = len(self.classes_)
        self.theta_ = np.zeros((K, X.shape[1]))
        self.var_ = np.zeros((K, X.shape[1]))
        for k in range(K):
            Xk = X[y_idx == k]
            self.theta_[k] = Xk.mean(axis=0)
            self.var_[k] = Xk.var(axis=0)          # maximum-likelihood (biased) variance
        self.epsilon_ = self.var_smoothing * np.var(X, axis=0).max()
        self.var_ += self.epsilon_
        return self

    def _joint_log_likelihood(self, X):
        check_is_fitted(self, "theta_")
        X = check_array(X)
        check_n_features(self, X)
        # log N(x; mu, s2) = -0.5 * log(2*pi*s2) - (x - mu)^2 / (2*s2), summed over features
        log_norm = -0.5 * np.sum(np.log(2.0 * np.pi * self.var_), axis=1)              # (K,)
        sq = ((X[:, None, :] - self.theta_[None, :, :]) ** 2 / self.var_[None, :, :]).sum(axis=2)
        return np.log(self.class_prior_) + log_norm - 0.5 * sq


class MultinomialNB(_BaseNB):
    r"""Naive Bayes for count features such as word counts (bag of words).

        P(x | y = k) ∝ prod_j theta_kj ^ x_j,   theta_kj = (N_kj + alpha) / (N_k + alpha * d)

    Parameters
    ----------
    alpha : float
        Additive (Laplace/Lidstone) smoothing. ``alpha=1`` is Laplace smoothing; it stops a
        word never seen in a class from making that class impossible (log 0).
    fit_prior : bool
        Learn class priors from the data; if False use a uniform prior.
    priors : array-like or None
        Fixed class priors (overrides ``fit_prior``).

    Attributes
    ----------
    classes_, class_prior_, class_count_
    feature_count_ : ndarray of shape (K, n_features)
        Total count of each feature (word) in each class, N_kj.
    feature_log_prob_ : ndarray of shape (K, n_features)
        log theta_kj.
    """

    def __init__(self, alpha: float = 1.0, fit_prior: bool = True, priors=None):
        self.alpha = alpha
        self.fit_prior = fit_prior
        self.priors = priors

    def fit(self, X, y):
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError("X must be a 2-D count matrix.")
        if np.any(X < 0):
            raise ValueError("MultinomialNB needs non-negative counts.")
        _, y = check_X_y(np.zeros((len(X), 1)), y)        # validate y length/shape only
        y_idx = self._check_fit_priors(y)
        if self.priors is None and not self.fit_prior:
            self.class_prior_ = np.full(len(self.classes_), 1.0 / len(self.classes_))
        self.n_features_in_ = X.shape[1]
        K = len(self.classes_)
        self.feature_count_ = np.zeros((K, X.shape[1]))
        for k in range(K):
            # sum in float64 without first copying the whole (possibly large int) matrix
            self.feature_count_[k] = X[y_idx == k].sum(axis=0, dtype=np.float64)
        smoothed = self.feature_count_ + self.alpha
        self.feature_log_prob_ = np.log(smoothed) - np.log(smoothed.sum(axis=1, keepdims=True))
        return self

    def _joint_log_likelihood(self, X):
        check_is_fitted(self, "feature_log_prob_")
        X = np.asarray(X)
        check_n_features(self, X)
        # log P(y=k) + sum_j x_j * log theta_kj  (the multinomial coefficient is the same
        # for every class, so it is dropped)
        return X @ self.feature_log_prob_.T + np.log(self.class_prior_)
