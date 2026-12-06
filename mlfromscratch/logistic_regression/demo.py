"""Logistic Regression on real data.

1. Binary:     Breast Cancer Wisconsin, malignant (M) vs benign (B)
2. Multiclass: Iris, 3 species (softmax regression)

Run from the repository root:

    python -m mlfromscratch.logistic_regression.demo
"""

import numpy as np

from mlfromscratch import metrics
from mlfromscratch._demo_utils import confusion_table, section, table, title
from mlfromscratch.datasets import load_breast_cancer, load_iris
from mlfromscratch.logistic_regression import LogisticRegression
from mlfromscratch.model_selection import train_test_split
from mlfromscratch.preprocessing import StandardScaler


def binary_demo():
    title("Logistic Regression (sigmoid) | Breast Cancer: malignant vs benign")
    data = load_breast_cancer()
    X, y = data.X, data.y
    print(f"Samples: {X.shape[0]}, features: {X.shape[1]}, classes: {dict(zip(*(a.tolist() for a in np.unique(y, return_counts=True))))}")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler().fit(X_train)            # fit on train only (no test leakage)
    Z_train, Z_test = scaler.transform(X_train), scaler.transform(X_test)

    model = LogisticRegression(learning_rate=0.1, n_iters=5000, alpha=0.01).fit(Z_train, y_train)
    print(f"Classes: {model.classes_.tolist()} -> positive class = '{model.classes_[1]}' (malignant)")
    print(f"Iterations: {model.n_iter_}, cross-entropy: {model.loss_history_[0]:.4f} -> {model.loss_history_[-1]:.4f}")

    section("Test-set evaluation (threshold 0.5)")
    y_pred = model.predict(Z_test)
    proba = model.predict_proba(Z_test)
    print(f"Accuracy : {metrics.accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {metrics.precision_score(y_test, y_pred, pos_label='M'):.4f}")
    print(f"Recall   : {metrics.recall_score(y_test, y_pred, pos_label='M'):.4f}")
    print(f"F1       : {metrics.f1_score(y_test, y_pred, pos_label='M'):.4f}")
    print(f"Log loss : {metrics.log_loss(y_test, proba, labels=model.classes_):.4f}")
    print("\nConfusion matrix:")
    print(confusion_table(y_test, y_pred, ["B", "M"]))

    section("Precision/recall trade-off: changing the decision threshold")
    rows = []
    for threshold in [0.05, 0.1, 0.3, 0.5, 0.7, 0.9]:
        pred = np.where(proba[:, 1] >= threshold, "M", "B")
        rows.append((threshold,
                     metrics.precision_score(y_test, pred, pos_label="M"),
                     metrics.recall_score(y_test, pred, pos_label="M"),
                     int(np.sum((pred == "B") & (y_test == "M")))))
    print(table(rows, ["threshold", "precision", "recall", "missed malignant"]))

    section("Most influential features (standardised log-odds weights)")
    order = np.argsort(-np.abs(model.coef_))[:6]
    rows = [(data.feature_names[i], model.coef_[i], np.exp(model.coef_[i])) for i in order]
    print(table(rows, ["feature", "weight", "odds ratio / +1 std"]))


def multiclass_demo():
    title("Logistic Regression (softmax) | Iris: 3 species")
    data = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        data.X, data.y, test_size=0.3, random_state=42, stratify=data.y
    )
    scaler = StandardScaler().fit(X_train)
    model = LogisticRegression(learning_rate=0.1, n_iters=5000).fit(scaler.transform(X_train), y_train)
    y_pred = model.predict(scaler.transform(X_test))
    print(f"Iterations: {model.n_iter_}, cross-entropy: {model.loss_history_[0]:.4f} -> {model.loss_history_[-1]:.4f}")
    print(f"Test accuracy: {metrics.accuracy_score(y_test, y_pred):.4f}\n")
    print(metrics.classification_report(y_test, y_pred))
    print("\nConfusion matrix:")
    print(confusion_table(y_test, y_pred, model.classes_.tolist()))
    sample = scaler.transform(X_test[:1])
    probs = model.predict_proba(sample)[0]
    print(f"\nExample: first test flower {X_test[0].tolist()} (true: {y_test[0]})")
    print("  P(class) = " + ", ".join(f"{c}: {p:.3f}" for c, p in zip(model.classes_, probs)))


def main():
    binary_demo()
    multiclass_demo()


if __name__ == "__main__":
    main()
