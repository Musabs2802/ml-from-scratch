"""PCA on real data.

1. Breast Cancer: 30 correlated features -> how many components are really needed?
2. Wine: 13 features -> 2-D projection that separates the three cultivars

Run from the repository root:

    python -m mlfromscratch.pca.demo
"""

import numpy as np

from mlfromscratch._demo_utils import section, table, title
from mlfromscratch.datasets import load_breast_cancer, load_wine
from mlfromscratch.knn_classifier import KNNClassifier
from mlfromscratch.logistic_regression import LogisticRegression
from mlfromscratch.model_selection import train_test_split
from mlfromscratch.pca import PCA
from mlfromscratch.preprocessing import StandardScaler


def breast_cancer_demo():
    title("PCA from scratch | Breast Cancer (30 features)")
    data = load_breast_cancer()
    X_train, X_test, y_train, y_test = train_test_split(
        data.X, data.y, test_size=0.2, random_state=42, stratify=data.y
    )
    # PCA is driven by variance, so put every feature on the same scale first.
    scaler = StandardScaler().fit(X_train)
    Z_train, Z_test = scaler.transform(X_train), scaler.transform(X_test)

    pca = PCA().fit(Z_train)
    section("Explained variance (standardised features)")
    cum = np.cumsum(pca.explained_variance_ratio_)
    rows = [(f"PC{i + 1}", pca.explained_variance_[i], pca.explained_variance_ratio_[i], cum[i]) for i in range(10)]
    print(table(rows, ["component", "eigenvalue", "variance ratio", "cumulative"]))
    for target in (0.80, 0.90, 0.95, 0.99):
        print(f"Components needed for {target:.0%} of the variance: {PCA(target).fit(Z_train).n_components_}")
    print(f"Kaiser rule (eigenvalue > 1): {int(np.sum(pca.explained_variance_ > 1))} components")

    section("What PC1 and PC2 mean (largest loadings)")
    for c in range(2):
        top = np.argsort(-np.abs(pca.components_[c]))[:5]
        print(f"PC{c + 1}: " + ", ".join(f"{data.feature_names[j]} ({pca.components_[c, j]:+.2f})" for j in top))

    section("Solvers agree: eigendecomposition vs SVD")
    eig = PCA(solver="eigen").fit(Z_train)
    print(f"max |eigenvalue difference| = {np.max(np.abs(eig.explained_variance_ - pca.explained_variance_)):.2e}")
    print(f"max |component difference|  = {np.max(np.abs(eig.components_[:10] - pca.components_[:10])):.2e} (first 10)")

    section("Compression: reconstruction error and downstream accuracy")
    rows = []
    for k in [1, 2, 3, 5, 10, 20, 30]:
        p = PCA(k).fit(Z_train)
        clf = LogisticRegression(learning_rate=0.1, n_iters=3000, alpha=0.01).fit(p.transform(Z_train), y_train)
        rows.append((k, np.cumsum(p.explained_variance_ratio_)[-1], p.reconstruction_error(Z_test),
                     clf.score(p.transform(Z_test), y_test)))
    print(table(rows, ["k", "variance kept", "test recon. MSE", "logistic test acc"]))
    print("Keeping a handful of the 30 dimensions preserves nearly all of the predictive information.")


def wine_demo():
    title("PCA from scratch | Wine: 13 features -> 2-D")
    data = load_wine()
    X_train, X_test, y_train, y_test = train_test_split(
        data.X, data.y, test_size=0.3, random_state=42, stratify=data.y
    )

    section("Standardise first? PC1 variance share with and without scaling")
    raw = PCA(2).fit(X_train)
    print(f"Raw:          PC1 explains {raw.explained_variance_ratio_[0]:.1%}; its top loading is "
          f"{data.feature_names[np.argmax(np.abs(raw.components_[0]))]} ({np.max(np.abs(raw.components_[0])):.3f})")
    scaler = StandardScaler().fit(X_train)
    Z_train, Z_test = scaler.transform(X_train), scaler.transform(X_test)
    pca = PCA(2).fit(Z_train)
    print(f"Standardised: PC1 explains {pca.explained_variance_ratio_[0]:.1%}, PC1+PC2 "
          f"{pca.explained_variance_ratio_.sum():.1%}")
    print("Without scaling, PCA just rediscovers the feature with the largest numeric range (proline: hundreds to thousands).")

    section("Class centroids in the 2-D PCA space (standardised)")
    P_train = pca.transform(Z_train)
    rows = [(c, *P_train[y_train == c].mean(axis=0), *P_train[y_train == c].std(axis=0)) for c in np.unique(y_train)]
    print(table(rows, ["cultivar", "mean PC1", "mean PC2", "std PC1", "std PC2"]))

    section("Classifying with only 2 components (KNN, k = 5)")
    knn_full = KNNClassifier(5).fit(Z_train, y_train).score(Z_test, y_test)
    knn_2d = KNNClassifier(5).fit(P_train, y_train).score(pca.transform(Z_test), y_test)
    print(f"All 13 standardised features: test accuracy {knn_full:.4f}")
    print(f"2 principal components:       test accuracy {knn_2d:.4f}")


def main():
    breast_cancer_demo()
    wine_demo()


if __name__ == "__main__":
    main()
