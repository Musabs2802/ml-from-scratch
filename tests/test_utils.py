import numpy as np
import pytest

from mlfromscratch import datasets, metrics
from mlfromscratch.feature_extraction import CountVectorizer
from mlfromscratch.model_selection import KFold, train_test_split
from mlfromscratch.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler


def test_regression_metrics_by_hand():
    y, p = np.array([3.0, -0.5, 2.0, 7.0]), np.array([2.5, 0.0, 2.0, 8.0])
    assert metrics.mean_squared_error(y, p) == pytest.approx(0.375)
    assert metrics.mean_absolute_error(y, p) == pytest.approx(0.5)
    assert metrics.r2_score(y, p) == pytest.approx(0.948608, abs=1e-6)


def test_classification_metrics_by_hand():
    y = np.array([1, 0, 1, 1, 0, 1])
    p = np.array([1, 0, 0, 1, 1, 1])  # TP=3, FP=1, FN=1, TN=1
    assert metrics.accuracy_score(y, p) == pytest.approx(4 / 6)
    assert metrics.precision_score(y, p) == pytest.approx(3 / 4)
    assert metrics.recall_score(y, p) == pytest.approx(3 / 4)
    assert metrics.f1_score(y, p) == pytest.approx(3 / 4)
    assert metrics.confusion_matrix(y, p).tolist() == [[1, 1], [1, 3]]


def test_metrics_match_sklearn():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 200)
    p = np.where(rng.random(200) < 0.7, y, rng.integers(0, 3, 200))
    for avg in ("macro", "weighted", "micro"):
        assert metrics.precision_score(y, p, average=avg) == pytest.approx(sk.precision_score(y, p, average=avg))
        assert metrics.recall_score(y, p, average=avg) == pytest.approx(sk.recall_score(y, p, average=avg))
        assert metrics.f1_score(y, p, average=avg) == pytest.approx(sk.f1_score(y, p, average=avg))
    proba = rng.dirichlet(np.ones(3), 200)
    assert metrics.log_loss(y, proba) == pytest.approx(sk.log_loss(y, proba))


def test_train_test_split_shapes_and_stratify():
    X, y = np.arange(100).reshape(50, 2), np.array([0] * 40 + [1] * 10)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
    assert X_tr.shape == (40, 2) and X_te.shape == (10, 2)
    assert np.bincount(y_te).tolist() == [8, 2]
    # train and test are disjoint and together cover all samples
    assert sorted(np.concatenate([X_tr[:, 0], X_te[:, 0]]).tolist()) == X[:, 0].tolist()


def test_kfold_covers_every_sample_once():
    seen = np.concatenate([val for _, val in KFold(4, random_state=1).split(np.zeros(10))])
    assert sorted(seen.tolist()) == list(range(10))


def test_standard_scaler_round_trip():
    X = np.random.default_rng(0).normal(5, 3, size=(30, 4))
    scaler = StandardScaler().fit(X)
    Z = scaler.transform(X)
    np.testing.assert_allclose(Z.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(Z.std(axis=0), 1, atol=1e-12)
    np.testing.assert_allclose(scaler.inverse_transform(Z), X)


def test_encoders():
    enc = LabelEncoder().fit(["spam", "ham", "spam"])
    assert enc.transform(["ham", "spam"]).tolist() == [0, 1]
    onehot = OneHotEncoder(drop_first=True).fit([[1], [2], [3], [1]])
    assert onehot.transform([[1], [3]]).tolist() == [[0, 0], [0, 1]]


def test_count_vectorizer():
    vec = CountVectorizer().fit(["free prize now", "call me now now"])
    assert vec.get_feature_names_out().tolist() == ["call", "free", "me", "now", "prize"]
    assert vec.transform(["now now free unknown"]).tolist() == [[0, 1, 0, 2, 0]]


@pytest.mark.parametrize(
    "loader, shape",
    [
        (datasets.load_iris, (150, 4)),
        (datasets.load_wine, (178, 13)),
        (datasets.load_breast_cancer, (569, 30)),
        (datasets.load_auto_mpg, (392, 7)),
        (datasets.load_wine_quality, (1599, 11)),
    ],
)
def test_dataset_loaders(loader, shape):
    data = loader()
    assert data.X.shape == shape
    assert len(data.y) == shape[0]
    assert len(data.feature_names) == shape[1]


def test_sms_loader():
    texts, y = datasets.load_sms_spam(return_X_y=True)
    assert len(texts) == len(y) == 5574
    assert set(y.tolist()) == {"ham", "spam"}
