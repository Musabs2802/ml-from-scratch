"""Logistic Regression from scratch: sigmoid (binary) and softmax (multiclass) via gradient descent."""

from __future__ import annotations

import numpy as np

from ..base import (BaseEstimator, ClassifierMixin, check_array, check_is_fitted,
                    check_n_features, check_X_y)


def sigmoid(z):
    """Numerically stable logistic function 1 / (1 + exp(-z))."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])            # for z < 0 use exp(z) / (1 + exp(z)) to avoid overflow
    out[~pos] = ez / (1.0 + ez)
    return out


def softmax(Z):
    """Row-wise softmax. Subtracting the row max keeps exp() from overflowing."""
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


class LogisticRegression(BaseEstimator, ClassifierMixin):
    r"""Logistic regression trained with batch gradient descent.

    * **Binary** targets use the sigmoid:  P(y=1 | x) = sigma(w^T x + b)
    * **Multiclass** targets (K > 2) use softmax regression (multinomial logistic):
      P(y=k | x) = exp(w_k^T x + b_k) / sum_j exp(w_j^T x + b_j)

    Cost minimised = average cross-entropy + (alpha / 2) * ||W||^2.

    Parameters
    ----------
    learning_rate : float
        Gradient-descent step size. Standardise the features first.
    n_iters : int
        Maximum number of iterations.
    alpha : float
        L2 regularisation strength (the intercept is not penalised).
    fit_intercept : bool
        Learn the bias term(s).
    tol : float
        Stop when the norm of the gradient drops below ``tol``.
    threshold : float
        Probability cut-off for the positive class in binary problems.

    Attributes
    ----------
    classes_ : ndarray of shape (K,)
        Class labels. In binary problems ``classes_[1]`` is the "positive" class.
    coef_ : ndarray of shape (n_features,) for binary, (K, n_features) for multiclass
    intercept_ : float for binary, ndarray of shape (K,) for multiclass
    loss_history_ : list of float
        Cost after every iteration.
    """

    def __init__(self, learning_rate: float = 0.1, n_iters: int = 1000, alpha: float = 0.0,
                 fit_intercept: bool = True, tol: float = 1e-6, threshold: float = 0.5):
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.tol = tol
        self.threshold = threshold

    # ------------------------------------------------------------------------------
    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        if len(self.classes_) < 2:
            raise ValueError("Need at least two classes to fit a classifier.")
        self.n_features_in_ = X.shape[1]
        if len(self.classes_) == 2:
            self._fit_binary(X, y_idx.astype(float))
        else:
            self._fit_softmax(X, y_idx)
        return self

    def _fit_binary(self, X, y):
        """Gradient of the mean binary cross-entropy:
        dJ/dw = (1/n) X^T (p - y) + alpha * w,   dJ/db = mean(p - y)."""
        n, d = X.shape
        w, b = np.zeros(d), 0.0
        self.loss_history_ = []
        eps = 1e-15
        for i in range(self.n_iters):
            p = sigmoid(X @ w + b)
            p_clip = np.clip(p, eps, 1 - eps)
            loss = -np.mean(y * np.log(p_clip) + (1 - y) * np.log(1 - p_clip)) + 0.5 * self.alpha * w @ w
            self.loss_history_.append(float(loss))

            error = p - y
            grad_w = X.T @ error / n + self.alpha * w
            grad_b = error.mean() if self.fit_intercept else 0.0
            if np.sqrt(grad_w @ grad_w + grad_b ** 2) < self.tol:
                break
            w -= self.learning_rate * grad_w
            b -= self.learning_rate * grad_b
        self.coef_, self.intercept_, self.n_iter_ = w, float(b), i + 1

    def _fit_softmax(self, X, y_idx):
        """Gradient of the mean categorical cross-entropy with one-hot targets Y:
        dJ/dW = (1/n) X^T (P - Y) + alpha * W,   dJ/db = column means of (P - Y)."""
        n, d = X.shape
        K = len(self.classes_)
        Y = np.eye(K)[y_idx]                 # one-hot encoding, shape (n, K)
        W, b = np.zeros((d, K)), np.zeros(K)
        self.loss_history_ = []
        for i in range(self.n_iters):
            P = softmax(X @ W + b)
            loss = -np.mean(np.log(np.clip(P[np.arange(n), y_idx], 1e-15, None))) \
                + 0.5 * self.alpha * np.sum(W * W)
            self.loss_history_.append(float(loss))

            error = P - Y
            grad_W = X.T @ error / n + self.alpha * W
            grad_b = error.mean(axis=0) if self.fit_intercept else np.zeros(K)
            if np.sqrt(np.sum(grad_W ** 2) + grad_b @ grad_b) < self.tol:
                break
            W -= self.learning_rate * grad_W
            b -= self.learning_rate * grad_b
        # Store as (K, d) like scikit-learn: one row of weights per class.
        self.coef_, self.intercept_, self.n_iter_ = W.T, b, i + 1

    # ------------------------------------------------------------------------------
    def decision_function(self, X) -> np.ndarray:
        """Raw linear scores (log-odds for binary problems)."""
        check_is_fitted(self, "coef_")
        X = check_array(X)
        check_n_features(self, X)
        if self.coef_.ndim == 1:
            return X @ self.coef_ + self.intercept_
        return X @ self.coef_.T + self.intercept_

    def predict_proba(self, X) -> np.ndarray:
        """Class probabilities, shape (n_samples, K), columns ordered like ``classes_``."""
        scores = self.decision_function(X)
        if scores.ndim == 1:
            p1 = sigmoid(scores)
            return np.column_stack([1 - p1, p1])
        return softmax(scores)

    def predict(self, X) -> np.ndarray:
        proba = self.predict_proba(X)
        if len(self.classes_) == 2:
            return self.classes_[(proba[:, 1] >= self.threshold).astype(int)]
        return self.classes_[np.argmax(proba, axis=1)]
