"""KNN Classifier on real data.

1. Wine: 3 cultivars; shows why feature scaling is essential for KNN
2. Breast Cancer: malignant vs benign; choosing k, comparing distance metrics

Run from the repository root:

    python -m mlfromscratch.knn_classifier.demo
"""

import numpy as np

from mlfromscratch import metrics
from mlfromscratch._demo_utils import confusion_table, section, table, title
from mlfromscratch.datasets import load_breast_cancer, load_wine
from mlfromscratch.knn_classifier import KNNClassifier
from mlfromscratch.model_selection import cross_val_score, train_test_split
from mlfromscratch.preprocessing import MinMaxScaler, StandardScaler


def wine_demo():
    title("KNN Classifier from scratch | Wine (3 cultivars)")
    data = load_wine()
    X_train, X_test, y_train, y_test = train_test_split(
        data.X, data.y, test_size=0.3, random_state=42, stratify=data.y
    )
    ranges = np.ptp(X_train, axis=0)
    print(f"Feature ranges differ wildly: proline spans {ranges[data.feature_names.index('proline')]:.0f}, "
          f"hue spans {ranges[data.feature_names.index('hue')]:.2f}")

    section("Feature scaling (k = 5)")
    rows = []
    for name, scaler in [("none (raw)", None), ("min-max [0, 1]", MinMaxScaler()), ("standardise (z-score)", StandardScaler())]:
        if scaler is None:
            A, B = X_train, X_test
        else:
            scaler.fit(X_train)
            A, B = scaler.transform(X_train), scaler.transform(X_test)
        model = KNNClassifier(5).fit(A, y_train)
        cv = cross_val_score(KNNClassifier(5), A, y_train, cv=5, random_state=0)
        rows.append((name, cv.mean(), model.score(B, y_test)))
    print(table(rows, ["scaling", "5-fold CV acc", "test acc"]))
    print("Unscaled, the distance is essentially |proline difference|: the other 12 features barely count.")

    scaler = StandardScaler().fit(X_train)
    Z_train, Z_test = scaler.transform(X_train), scaler.transform(X_test)

    section("Choosing k by cross-validation (standardised)")
    rows = []
    for k in [1, 3, 5, 7, 9, 11, 15, 21, 31]:
        rows.append((k, cross_val_score(KNNClassifier(k), Z_train, y_train, cv=5, random_state=0).mean(),
                     KNNClassifier(k).fit(Z_train, y_train).score(Z_train, y_train)))
    print(table(rows, ["k", "CV acc", "train acc"]))
    best_k = rows[int(np.argmax([r[1] for r in rows]))][0]

    section(f"Final model (k = {best_k}) on the test set")
    model = KNNClassifier(best_k).fit(Z_train, y_train)
    y_pred = model.predict(Z_test)
    print(f"Test accuracy: {metrics.accuracy_score(y_test, y_pred):.4f}")
    print(confusion_table(y_test, y_pred, model.classes_.tolist()))
    proba = model.predict_proba(Z_test[:1])[0]
    print(f"\nFirst test wine (true {y_test[0]}): vote shares "
          + ", ".join(f"{c}: {p:.2f}" for c, p in zip(model.classes_, proba)))


def breast_cancer_demo():
    title("KNN Classifier from scratch | Breast Cancer (malignant vs benign)")
    data = load_breast_cancer()
    X_train, X_test, y_train, y_test = train_test_split(
        data.X, data.y, test_size=0.2, random_state=42, stratify=data.y
    )
    scaler = StandardScaler().fit(X_train)
    Z_train, Z_test = scaler.transform(X_train), scaler.transform(X_test)

    section("Metric x weighting (k = 7, 5-fold CV accuracy)")
    rows = []
    for metric in ["euclidean", "manhattan"]:
        for weights in ["uniform", "distance"]:
            cv = cross_val_score(KNNClassifier(7, weights=weights, metric=metric), Z_train, y_train, cv=5, random_state=0)
            rows.append((metric, weights, cv.mean()))
    print(table(rows, ["metric", "weights", "CV acc"]))

    model = KNNClassifier(7).fit(Z_train, y_train)
    y_pred = model.predict(Z_test)
    section("Test set (k = 7, euclidean, uniform)")
    print(f"Accuracy : {metrics.accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {metrics.precision_score(y_test, y_pred, pos_label='M'):.4f}")
    print(f"Recall   : {metrics.recall_score(y_test, y_pred, pos_label='M'):.4f}")
    print(confusion_table(y_test, y_pred, ["B", "M"]))


def main():
    wine_demo()
    breast_cancer_demo()


if __name__ == "__main__":
    main()
