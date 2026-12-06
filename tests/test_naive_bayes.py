import numpy as np
import pytest

from mlfromscratch.feature_extraction import CountVectorizer
from mlfromscratch.naive_bayes import GaussianNB, MultinomialNB


@pytest.fixture
def gaussian_data():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 300)
    X = rng.normal(loc=y[:, None] * [1.0, -2.0, 0.5], scale=[1.0, 1.5, 0.7], size=(300, 3))
    return X, y


@pytest.fixture
def count_data():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 200)
    rates = np.where(y[:, None] == 1, [3, 1, 0.2, 2, 0.5], [0.5, 1, 2, 0.2, 3])
    return rng.poisson(rates), y


def test_gaussian_learns_class_statistics(gaussian_data):
    X, y = gaussian_data
    model = GaussianNB().fit(X, y)
    np.testing.assert_allclose(model.theta_[1], X[y == 1].mean(axis=0))
    np.testing.assert_allclose(model.class_prior_.sum(), 1.0)
    np.testing.assert_allclose(model.predict_proba(X).sum(axis=1), 1.0)
    assert model.score(X, y) > 0.75


def test_toy_spam_example_by_hand():
    docs = ["free money", "free prize free", "meeting tomorrow", "money for lunch tomorrow"]
    y = ["spam", "spam", "ham", "ham"]
    vec = CountVectorizer()
    model = MultinomialNB(alpha=1.0).fit(vec.fit_transform(docs), y)
    p_spam = model.predict_proba(vec.transform(["free lunch"]))[0, 1]
    # (0.5 * 4/12 * 1/12) / (0.5 * 4/12 * 1/12 + 0.5 * 1/13 * 2/13)
    expected = (4 / 12 * 1 / 12) / (4 / 12 * 1 / 12 + 1 / 13 * 2 / 13)
    assert p_spam == pytest.approx(expected)


def test_alpha_zero_gives_impossible_classes():
    X = np.array([[2, 0], [0, 2]])
    with np.errstate(divide="ignore"):
        model = MultinomialNB(alpha=0.0).fit(X, [0, 1])
    assert np.isneginf(model.feature_log_prob_[0, 1])   # word 1 never seen in class 0


def test_gaussian_matches_sklearn(gaussian_data):
    nb = pytest.importorskip("sklearn.naive_bayes")
    X, y = gaussian_data
    ours, ref = GaussianNB().fit(X, y), nb.GaussianNB().fit(X, y)
    np.testing.assert_allclose(ours.var_, ref.var_)
    np.testing.assert_allclose(ours.predict_proba(X), ref.predict_proba(X), atol=1e-10)


@pytest.mark.parametrize("alpha", [0.1, 1.0])
def test_multinomial_matches_sklearn(count_data, alpha):
    nb = pytest.importorskip("sklearn.naive_bayes")
    X, y = count_data
    ours, ref = MultinomialNB(alpha=alpha).fit(X, y), nb.MultinomialNB(alpha=alpha).fit(X, y)
    np.testing.assert_allclose(ours.feature_log_prob_, ref.feature_log_prob_)
    np.testing.assert_allclose(ours.predict_proba(X), ref.predict_proba(X), atol=1e-10)
