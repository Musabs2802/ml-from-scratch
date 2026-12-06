import numpy as np
import pytest

from mlfromscratch._neighbors import pairwise_distances
from mlfromscratch.knn_regressor import KNNRegressor


def test_pairwise_distances_by_hand():
    A, B = np.array([[0.0, 0.0]]), np.array([[3.0, 4.0], [1.0, 1.0]])
    np.testing.assert_allclose(pairwise_distances(A, B), [[5.0, np.sqrt(2)]])
    np.testing.assert_allclose(pairwise_distances(A, B, "manhattan"), [[7.0, 2.0]])
    np.testing.assert_allclose(pairwise_distances(A, B, "minkowski", p=3), [[(27 + 64) ** (1 / 3), 2 ** (1 / 3)]])


def test_toy_prediction_by_hand():
    X = np.array([[1.0], [2.0], [3.0], [10.0]])
    y = np.array([1.0, 2.0, 3.0, 10.0])
    assert KNNRegressor(2).fit(X, y).predict([[2.4]])[0] == pytest.approx(2.5)          # (2 + 3) / 2
    w = np.array([1 / 0.4, 1 / 0.6])
    expected = (w @ [2.0, 3.0]) / w.sum()
    assert KNNRegressor(2, weights="distance").fit(X, y).predict([[2.4]])[0] == pytest.approx(expected)
    # an exact match takes all the weight
    assert KNNRegressor(3, weights="distance").fit(X, y).predict([[3.0]])[0] == pytest.approx(3.0)


def test_k1_reproduces_training_targets():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(50, 3)), rng.normal(size=50)
    np.testing.assert_allclose(KNNRegressor(1).fit(X, y).predict(X), y)


def test_batching_does_not_change_results():
    rng = np.random.default_rng(0)
    X, y, Q = rng.normal(size=(100, 4)), rng.normal(size=100), rng.normal(size=(37, 4))
    a = KNNRegressor(7, batch_size=5).fit(X, y).predict(Q)
    b = KNNRegressor(7, batch_size=1000).fit(X, y).predict(Q)
    np.testing.assert_allclose(a, b)


@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("metric", ["euclidean", "manhattan"])
def test_matches_sklearn(weights, metric):
    nb = pytest.importorskip("sklearn.neighbors")
    rng = np.random.default_rng(1)
    X, y, Q = rng.normal(size=(200, 5)), rng.normal(size=200), rng.normal(size=(50, 5))
    ours = KNNRegressor(6, weights=weights, metric=metric).fit(X, y).predict(Q)
    ref = nb.KNeighborsRegressor(6, weights=weights, metric=metric).fit(X, y).predict(Q)
    np.testing.assert_allclose(ours, ref)
