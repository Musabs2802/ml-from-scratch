import numpy as np
import pytest

from mlfromscratch.decision_tree_regressor import DecisionTreeRegressor


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = rng.uniform(-3, 3, size=(300, 4))
    y = np.sin(X[:, 0]) * 2 + (X[:, 1] > 0) + rng.normal(scale=0.1, size=300)
    return X, y


def test_step_function_is_learned_exactly():
    X = np.arange(10, dtype=float).reshape(-1, 1)
    y = np.where(X.ravel() < 5, 1.0, 3.0)
    tree = DecisionTreeRegressor().fit(X, y)
    assert tree.get_n_leaves() == 2
    assert tree.tree_.threshold == pytest.approx(4.5)
    np.testing.assert_allclose(tree.predict([[2.0], [7.0]]), [1.0, 3.0])


def test_unlimited_tree_memorises_training_data(data):
    X, y = data
    assert DecisionTreeRegressor().fit(X, y).score(X, y) == pytest.approx(1.0)


def test_hyperparameters_are_respected(data):
    X, y = data
    tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=10).fit(X, y)
    assert tree.get_depth() <= 3
    assert tree.get_n_leaves() <= 8

    def min_leaf(node):
        return node.n_samples if node.is_leaf else min(min_leaf(node.left), min_leaf(node.right))

    assert min_leaf(tree.tree_) >= 10
    assert tree.feature_importances_.sum() == pytest.approx(1.0)
    assert np.argmax(tree.feature_importances_) in (0, 1)   # the informative features


@pytest.mark.parametrize("params", [dict(max_depth=3), dict(max_depth=6, min_samples_leaf=5), dict(min_samples_leaf=20)])
def test_matches_sklearn(data, params):
    # (Fully grown trees can differ in tiny leaves where several features tie and
    # scikit-learn breaks ties by a random feature permutation, so avoid that case.)
    sk_tree = pytest.importorskip("sklearn.tree")
    X, y = data
    ours = DecisionTreeRegressor(**params).fit(X, y)
    ref = sk_tree.DecisionTreeRegressor(random_state=0, **params).fit(X, y)
    X_new = np.random.default_rng(1).uniform(-3, 3, size=(200, 4))
    np.testing.assert_allclose(ours.predict(X_new), ref.predict(X_new), atol=1e-10)
