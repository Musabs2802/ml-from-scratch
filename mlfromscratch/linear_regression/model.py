"""Linear Regression from scratch: closed-form normal equation and batch gradient descent."""

from __future__ import annotations

import numpy as np

from ..base import (BaseEstimator, RegressorMixin, check_array, check_is_fitted,
                    check_n_features, check_X_y)


class LinearRegression(BaseEstimator, RegressorMixin):
    r"""Ordinary least squares linear regression, with optional L2 (ridge) penalty.

    Model:  y_hat = X @ w + b

    Cost minimised (alpha = 0 gives plain least squares)::

        J(w, b) = 1/(2n) * [ sum_i (y_i - y_hat_i)^2  +  alpha * ||w||^2 ]

    Parameters
    ----------
    method : {"normal", "gd"}
        ``"normal"`` solves the normal equation exactly (best for up to a few
        thousand features). ``"gd"`` uses batch gradient descent; standardise the
        features first so a single learning rate suits every weight.
    fit_intercept : bool
        Learn the bias ``b``. If False the line is forced through the origin.
    alpha : float
        L2 regularisation strength (ridge regression). The intercept is never penalised.
    learning_rate : float
        Step size for gradient descent (``method="gd"`` only).
    n_iters : int
        Maximum number of gradient-descent iterations.
    tol : float
        Stop gradient descent early once the norm of the gradient drops below ``tol``.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
        The learned weights ``w``.
    intercept_ : float
        The learned bias ``b``.
    loss_history_ : list of float
        Cost ``J`` after every gradient-descent iteration (``method="gd"`` only).
    n_iter_ : int
        Number of gradient-descent iterations actually run.
    """

    def __init__(self, method: str = "normal", fit_intercept: bool = True, alpha: float = 0.0,
                 learning_rate: float = 0.01, n_iters: int = 1000, tol: float = 1e-6):
        self.method = method
        self.fit_intercept = fit_intercept
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.tol = tol

    # ------------------------------------------------------------------------------
    def fit(self, X, y):
        X, y = check_X_y(X, y, y_numeric=True)
        if self.alpha < 0:
            raise ValueError("alpha must be >= 0.")
        self.n_features_in_ = X.shape[1]

        if self.method == "normal":
            self._fit_normal_equation(X, y)
        elif self.method == "gd":
            self._fit_gradient_descent(X, y)
        else:
            raise ValueError(f"method must be 'normal' or 'gd', got {self.method!r}.")
        return self

    def _fit_normal_equation(self, X, y):
        """Solve (X^T X + alpha*I) w = X^T y on centred data.

        Centring X and y removes the intercept from the system: the optimal bias is then
        simply b = mean(y) - mean(X) @ w. This also keeps the intercept unpenalised.
        """
        if self.fit_intercept:
            x_mean, y_mean = X.mean(axis=0), y.mean()
        else:
            x_mean, y_mean = np.zeros(X.shape[1]), 0.0
        Xc, yc = X - x_mean, y - y_mean

        if self.alpha == 0:
            # lstsq computes w = pinv(X) @ y through an SVD. It gives the same result as
            # inv(X^T X) @ X^T y but stays stable when features are (nearly) collinear.
            w, *_ = np.linalg.lstsq(Xc, yc, rcond=None)
        else:
            A = Xc.T @ Xc + self.alpha * np.eye(X.shape[1])
            w = np.linalg.solve(A, Xc.T @ yc)

        self.coef_ = w
        self.intercept_ = float(y_mean - x_mean @ w)

    def _fit_gradient_descent(self, X, y):
        """Minimise J(w, b) by repeatedly stepping against its gradient.

        dJ/dw = (1/n) * (X^T (y_hat - y) + alpha * w)
        dJ/db = (1/n) * sum(y_hat - y)
        """
        n, p = X.shape
        w, b = np.zeros(p), 0.0
        self.loss_history_ = []
        for i in range(self.n_iters):
            error = X @ w + b - y                     # y_hat - y
            cost = (error @ error + self.alpha * w @ w) / (2 * n)
            self.loss_history_.append(float(cost))
            if not np.isfinite(cost):
                raise FloatingPointError(
                    "Gradient descent diverged. Lower learning_rate or standardise X."
                )

            grad_w = (X.T @ error + self.alpha * w) / n
            grad_b = error.mean() if self.fit_intercept else 0.0
            # At the minimum the gradient is zero: stop once it is (numerically) tiny.
            if np.sqrt(grad_w @ grad_w + grad_b ** 2) < self.tol:
                break
            w -= self.learning_rate * grad_w
            b -= self.learning_rate * grad_b

        self.coef_, self.intercept_, self.n_iter_ = w, float(b), i + 1

    # ------------------------------------------------------------------------------
    def predict(self, X) -> np.ndarray:
        check_is_fitted(self, "coef_")
        X = check_array(X)
        check_n_features(self, X)
        return X @ self.coef_ + self.intercept_
