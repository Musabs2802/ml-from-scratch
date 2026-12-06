import numpy as np
import pytest

from mlfromscratch.decision_tree_classifier import DecisionTreeClassifier


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4))
    y = np.where(X[:, 0] + X[:, 1] ** 2 > 1, "yes", "no")
    y[X[:, 2] > 1.5] = "maybe"
    return X, y


def test_gini_and_entropy_values():
    tree = DecisionTreeClassifier(criterion="gini")
    assert tree._impurity_from_proportions(np.array([0.5, 0.5])) == pytest.approx(0.5)
    assert tree._impurity_from_proportions(np.array([1.0, 0.0])) == pytest.approx(0.0)
    tree.criterion = "entropy"
    assert tree._impurity_from_proportions(np.array([0.5, 0.5])) == pytest.approx(1.0)
    assert tree._impurity_from_proportions(np.array([0.25] * 4)) == pytest.approx(2.0)


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
def test_fits_training_data_and_probabilities(data, criterion):
    X, y = data
    tree = DecisionTreeClassifier(criterion=criterion).fit(X, y)
    assert tree.score(X, y) == pytest.approx(1.0)
    proba = tree.predict_proba(X)
    assert proba.shape == (300, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert set(tree.predict(X)) <= set(tree.classes_)


def test_max_features_subsampling_is_reproducible(data):
    X, y = data
    a = DecisionTreeClassifier(max_features="sqrt", random_state=7).fit(X, y).predict(X)
    b = DecisionTreeClassifier(max_features="sqrt", random_state=7).fit(X, y).predict(X)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
@pytest.mark.parametrize("params", [dict(max_depth=2), dict(max_depth=4, min_samples_leaf=5)])
def test_matches_sklearn(data, criterion, params):
    sk_tree = pytest.importorskip("sklearn.tree")
    X, y = data
    ours = DecisionTreeClassifier(criterion=criterion, **params).fit(X, y)
    ref = sk_tree.DecisionTreeClassifier(criterion=criterion, random_state=0, **params).fit(X, y)
    X_new = np.random.default_rng(1).normal(size=(200, 4))
    np.testing.assert_allclose(ours.predict_proba(X_new), ref.predict_proba(X_new), atol=1e-12)
