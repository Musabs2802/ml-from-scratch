import numpy as np
import pytest

from mlfromscratch.decision_tree_regressor import DecisionTreeRegressor
from mlfromscratch.random_forest_regressor import RandomForestRegressor


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, size=(400, 5))
    y = X[:, 0] ** 2 + np.sin(2 * X[:, 1]) + 0.5 * X[:, 2] + rng.normal(scale=0.3, size=400)
    return X[:300], y[:300], X[300:], y[300:]


def test_reproducible_with_random_state(data):
    X, y, X_te, _ = data
    a = RandomForestRegressor(n_estimators=10, random_state=3).fit(X, y).predict(X_te)
    b = RandomForestRegressor(n_estimators=10, random_state=3).fit(X, y).predict(X_te)
    np.testing.assert_array_equal(a, b)


def test_without_randomness_equals_single_tree(data):
    X, y, X_te, _ = data
    forest = RandomForestRegressor(n_estimators=3, bootstrap=False, max_features=None).fit(X, y)
    tree = DecisionTreeRegressor().fit(X, y)
    np.testing.assert_allclose(forest.predict(X_te), tree.predict(X_te))


def test_forest_beats_single_tree_and_oob_is_sensible(data):
    X, y, X_te, y_te = data
    tree_r2 = DecisionTreeRegressor(random_state=0).fit(X, y).score(X_te, y_te)
    # With only 5 features, the default max_features=1/3 leaves 1 feature per split (too weak).
    forest = RandomForestRegressor(n_estimators=60, max_features=0.6, oob_score=True, random_state=0).fit(X, y)
    test_r2 = forest.score(X_te, y_te)
    assert test_r2 > tree_r2 + 0.05
    assert abs(forest.oob_score_ - test_r2) < 0.15
    assert forest.feature_importances_.sum() == pytest.approx(1.0)
    assert set(np.argsort(-forest.feature_importances_)[:3]) == {0, 1, 2}


def test_comparable_to_sklearn(data):
    ens = pytest.importorskip("sklearn.ensemble")
    X, y, X_te, y_te = data
    ours = RandomForestRegressor(n_estimators=60, max_features=1 / 3, random_state=0).fit(X, y)
    ref = ens.RandomForestRegressor(n_estimators=60, max_features=1 / 3, random_state=0).fit(X, y)
    # Different random number streams, so compare quality rather than exact predictions.
    assert ours.score(X_te, y_te) == pytest.approx(ref.score(X_te, y_te), abs=0.05)
