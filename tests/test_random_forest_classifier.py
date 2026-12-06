import numpy as np
import pytest

from mlfromscratch.decision_tree_classifier import DecisionTreeClassifier
from mlfromscratch.random_forest_classifier import RandomForestClassifier


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 8))
    score = X[:, 0] + X[:, 1] * X[:, 2] + 0.5 * X[:, 3]
    y = np.where(score > 0.5, "high", np.where(score < -0.5, "low", "mid"))
    return X[:350], y[:350], X[350:], y[350:]


def test_probabilities_and_reproducibility(data):
    X, y, X_te, _ = data
    a = RandomForestClassifier(n_estimators=15, random_state=1).fit(X, y)
    b = RandomForestClassifier(n_estimators=15, random_state=1).fit(X, y)
    np.testing.assert_array_equal(a.predict_proba(X_te), b.predict_proba(X_te))
    proba = a.predict_proba(X_te)
    assert proba.shape == (150, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert a.classes_.tolist() == ["high", "low", "mid"]


def test_rare_class_missing_from_some_bootstraps():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3))
    y = np.zeros(60, dtype=int)
    y[X[:, 0] > 0] = 1
    y[0] = 2                      # a class with a single sample: absent from ~37% of bootstraps
    forest = RandomForestClassifier(n_estimators=20, random_state=0).fit(X, y)
    assert any(len(t.classes_) < 3 for t in forest.estimators_)
    proba = forest.predict_proba(X)
    assert proba.shape == (60, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


def test_forest_beats_single_tree(data):
    X, y, X_te, y_te = data
    tree_acc = DecisionTreeClassifier(random_state=0).fit(X, y).score(X_te, y_te)
    forest = RandomForestClassifier(n_estimators=100, oob_score=True, random_state=0).fit(X, y)
    acc = forest.score(X_te, y_te)
    assert acc > tree_acc
    assert abs(forest.oob_score_ - acc) < 0.1
    assert forest.oob_decision_function_.shape == (350, 3)


def test_comparable_to_sklearn(data):
    ens = pytest.importorskip("sklearn.ensemble")
    X, y, X_te, y_te = data
    ours = RandomForestClassifier(n_estimators=100, random_state=0).fit(X, y).score(X_te, y_te)
    ref = ens.RandomForestClassifier(n_estimators=100, random_state=0).fit(X, y).score(X_te, y_te)
    assert ours == pytest.approx(ref, abs=0.05)
