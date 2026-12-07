import numpy as np
import pytest

from mlfromscratch.knn_classifier import KNNClassifier


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 240)
    X = rng.normal(size=(240, 4)) + y[:, None] * 1.5
    return X[:180], y[:180], X[180:], y[180:]


def test_majority_vote_by_hand():
    X = np.array([[0.0], [1.0], [2.0], [10.0], [11.0]])
    y = np.array(["a", "a", "b", "b", "b"])
    model = KNNClassifier(3).fit(X, y)
    np.testing.assert_allclose(model.predict_proba([[0.4]]), [[2 / 3, 1 / 3]])
    assert model.predict([[0.4]])[0] == "a"
    assert model.predict([[10.5]])[0] == "b"


def test_distance_weighting_can_overturn_majority():
    X = np.array([[0.0], [3.0], [3.1]])
    y = np.array([1, 0, 0])
    assert KNNClassifier(3).fit(X, y).predict([[0.1]])[0] == 0                       # 2 votes vs 1
    assert KNNClassifier(3, weights="distance").fit(X, y).predict([[0.1]])[0] == 1   # 1/0.1 >> 1/2.9 + 1/3.0


def test_ties_go_to_first_class():
    X = np.array([[-1.0], [1.0]])
    model = KNNClassifier(2).fit(X, np.array(["x", "y"]))
    assert model.predict([[0.0]])[0] == "x"


def test_accuracy_and_probabilities(data):
    X, y, X_te, y_te = data
    model = KNNClassifier(7).fit(X, y)
    np.testing.assert_allclose(model.predict_proba(X_te).sum(axis=1), 1.0)
    assert model.score(X_te, y_te) > 0.8


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_matches_sklearn(data, weights):
    nb = pytest.importorskip("sklearn.neighbors")
    X, y, X_te, _ = data
    ours = KNNClassifier(9, weights=weights).fit(X, y)
    ref = nb.KNeighborsClassifier(9, weights=weights).fit(X, y)
    np.testing.assert_allclose(ours.predict_proba(X_te), ref.predict_proba(X_te))
    np.testing.assert_array_equal(ours.predict(X_te), ref.predict(X_te))
