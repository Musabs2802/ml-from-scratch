import numpy as np
import pytest

from mlfromscratch.pca import PCA


@pytest.fixture
def X():
    rng = np.random.default_rng(0)
    latent = rng.normal(size=(200, 2))
    mixing = np.array([[3.0, 1.0, 0.5, 0.0, 2.0], [0.0, 1.0, -1.0, 2.0, 0.5]])
    return latent @ mixing + 0.1 * rng.normal(size=(200, 5))


def test_components_are_orthonormal_and_sorted(X):
    pca = PCA().fit(X)
    np.testing.assert_allclose(pca.components_ @ pca.components_.T, np.eye(5), atol=1e-10)
    assert np.all(np.diff(pca.explained_variance_) <= 1e-12)
    assert pca.explained_variance_ratio_.sum() == pytest.approx(1.0)


def test_scores_are_uncorrelated_with_eigenvalue_variances(X):
    pca = PCA().fit(X)
    Z = pca.transform(X)
    cov = np.cov(Z.T)
    np.testing.assert_allclose(np.diag(cov), pca.explained_variance_, rtol=1e-10)
    np.testing.assert_allclose(cov - np.diag(np.diag(cov)), 0, atol=1e-10)


def test_two_latent_factors_explain_almost_everything(X):
    assert PCA(0.99).fit(X).n_components_ == 2


def test_full_reconstruction_and_whitening(X):
    pca = PCA().fit(X)
    np.testing.assert_allclose(pca.inverse_transform(pca.transform(X)), X, atol=1e-10)
    white = PCA(2, whiten=True).fit(X)
    np.testing.assert_allclose(white.transform(X).std(axis=0, ddof=1), 1.0)
    np.testing.assert_allclose(white.inverse_transform(white.transform(X)),
                               PCA(2).fit(X).inverse_transform(PCA(2).fit(X).transform(X)), atol=1e-10)


def test_eigen_and_svd_solvers_agree(X):
    a, b = PCA(solver="svd").fit(X), PCA(solver="eigen").fit(X)
    np.testing.assert_allclose(a.explained_variance_, b.explained_variance_, rtol=1e-10)
    np.testing.assert_allclose(a.components_, b.components_, atol=1e-8)


def test_matches_sklearn(X):
    decomposition = pytest.importorskip("sklearn.decomposition")
    ours, ref = PCA(3).fit(X), decomposition.PCA(3).fit(X)
    np.testing.assert_allclose(ours.explained_variance_, ref.explained_variance_)
    np.testing.assert_allclose(ours.explained_variance_ratio_, ref.explained_variance_ratio_)
    # Each component is only defined up to its sign.
    signs = np.sign(np.sum(ours.components_ * ref.components_, axis=1))
    np.testing.assert_allclose(ours.components_, ref.components_ * signs[:, None], atol=1e-10)
    np.testing.assert_allclose(ours.transform(X), ref.transform(X) * signs, atol=1e-10)
