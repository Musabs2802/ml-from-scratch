import numpy as np
import pytest

from mlfromscratch.linear_regression import LinearRegression


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    y = 4.0 + X @ np.array([2.0, -1.0, 0.5]) + rng.normal(scale=0.1, size=200)
    return X, y


def test_recovers_true_coefficients(data):
    X, y = data
    model = LinearRegression().fit(X, y)
    np.testing.assert_allclose(model.coef_, [2.0, -1.0, 0.5], atol=0.03)
    assert model.intercept_ == pytest.approx(4.0, abs=0.03)
    assert model.score(X, y) > 0.99


def test_gradient_descent_matches_normal_equation(data):
    X, y = data
    exact = LinearRegression(method="normal", alpha=2.0).fit(X, y)
    gd = LinearRegression(method="gd", alpha=2.0, learning_rate=0.1, n_iters=10000, tol=1e-10).fit(X, y)
    np.testing.assert_allclose(gd.coef_, exact.coef_, atol=1e-6)
    assert gd.intercept_ == pytest.approx(exact.intercept_, abs=1e-6)
    assert gd.loss_history_[0] > gd.loss_history_[-1]


def test_no_intercept_passes_through_origin(data):
    X, y = data
    model = LinearRegression(fit_intercept=False).fit(X, y)
    assert model.intercept_ == 0.0
    np.testing.assert_allclose(model.predict(np.zeros((1, 3))), 0.0)


def test_matches_sklearn(data):
    lm = pytest.importorskip("sklearn.linear_model")
    X, y = data
    for alpha in (0.0, 5.0):
        ours = LinearRegression(alpha=alpha).fit(X, y)
        ref = lm.Ridge(alpha=alpha).fit(X, y) if alpha else lm.LinearRegression().fit(X, y)
        np.testing.assert_allclose(ours.coef_, ref.coef_, atol=1e-10)
        assert ours.intercept_ == pytest.approx(ref.intercept_, abs=1e-10)


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        LinearRegression().predict([[1.0]])
