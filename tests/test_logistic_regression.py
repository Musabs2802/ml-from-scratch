import numpy as np
import pytest

from mlfromscratch.logistic_regression import LogisticRegression, sigmoid, softmax


def make_blobs(n_classes, seed=0, n=300):
    rng = np.random.default_rng(seed)
    angles = 2 * np.pi * np.arange(n_classes) / n_classes   # well-separated centres on a circle
    centers = 4 * np.column_stack([np.cos(angles), np.sin(angles)])
    y = rng.integers(0, n_classes, n)
    X = centers[y] + rng.normal(size=(n, 2))
    return X, y


def test_sigmoid_and_softmax_are_stable():
    z = np.array([-1000.0, 0.0, 1000.0])
    np.testing.assert_allclose(sigmoid(z), [0.0, 0.5, 1.0])
    P = softmax(np.array([[1000.0, 1000.0, -1000.0]]))
    np.testing.assert_allclose(P, [[0.5, 0.5, 0.0]])


def test_binary_with_string_labels():
    X, y = make_blobs(2)
    labels = np.array(["neg", "pos"])[y]
    model = LogisticRegression(n_iters=2000).fit(X, labels)
    assert model.classes_.tolist() == ["neg", "pos"]
    assert model.score(X, labels) > 0.95
    proba = model.predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert model.loss_history_[-1] < model.loss_history_[0]


def test_multiclass_softmax():
    X, y = make_blobs(4, seed=3)
    model = LogisticRegression(n_iters=3000).fit(X, y)
    assert model.coef_.shape == (4, 2)
    assert model.predict_proba(X).shape == (300, 4)
    assert model.score(X, y) > 0.85


@pytest.mark.parametrize("n_classes", [2, 3])
def test_matches_sklearn(n_classes):
    lm = pytest.importorskip("sklearn.linear_model")
    X, y = make_blobs(n_classes, seed=1)
    alpha = 0.1
    ours = LogisticRegression(alpha=alpha, learning_rate=0.5, n_iters=50000, tol=1e-9).fit(X, y)
    # Our cost: mean(CE) + alpha/2 ||w||^2   <=>   sklearn: C * sum(CE) + 1/2 ||w||^2 with C = 1/(n alpha)
    ref = lm.LogisticRegression(C=1 / (len(y) * alpha), tol=1e-10, max_iter=10000).fit(X, y)
    np.testing.assert_allclose(ours.predict_proba(X), ref.predict_proba(X), atol=1e-4)
