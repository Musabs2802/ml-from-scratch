"""Random Forest Classifier on real data.

1. Breast Cancer: malignant vs benign (same split as the decision tree / logistic demos)
2. Wine: 3 cultivars

Run from the repository root:

    python -m mlfromscratch.random_forest_classifier.demo
"""

import numpy as np

from mlfromscratch import metrics
from mlfromscratch._demo_utils import confusion_table, section, table, title
from mlfromscratch.datasets import load_breast_cancer, load_wine
from mlfromscratch.decision_tree_classifier import DecisionTreeClassifier
from mlfromscratch.model_selection import train_test_split
from mlfromscratch.random_forest_classifier import RandomForestClassifier


def breast_cancer_demo():
    title("Random Forest Classifier from scratch | Breast Cancer (malignant vs benign)")
    data = load_breast_cancer()
    X_train, X_test, y_train, y_test = train_test_split(
        data.X, data.y, test_size=0.2, random_state=42, stratify=data.y
    )
    print(f"Train: {len(y_train)}   Test: {len(y_test)}   Features: {X_train.shape[1]} "
          f"(sqrt -> {int(np.sqrt(X_train.shape[1]))} per split)")

    section("Single tree vs bagging vs random forest (200 trees)")
    models = [
        ("Single full-depth tree", DecisionTreeClassifier(random_state=0)),
        ("Bagging (max_features=None)", RandomForestClassifier(200, max_features=None, oob_score=True, random_state=0)),
        ("Random forest (max_features='sqrt')", RandomForestClassifier(200, oob_score=True, random_state=0)),
    ]
    rows, fitted = [], {}
    for name, model in models:
        model.fit(X_train, y_train)
        fitted[name] = model
        y_pred = model.predict(X_test)
        oob = getattr(model, "oob_score_", float("nan"))
        rows.append((name, metrics.accuracy_score(y_test, y_pred),
                     metrics.recall_score(y_test, y_pred, pos_label="M"),
                     metrics.f1_score(y_test, y_pred, pos_label="M"),
                     metrics.log_loss(y_test, model.predict_proba(X_test), labels=model.classes_), oob))
    print(table(rows, ["model", "test acc", "recall (M)", "F1 (M)", "log loss", "OOB acc"]))

    forest = fitted["Random forest (max_features='sqrt')"]
    y_pred = forest.predict(X_test)
    section("Random forest: confusion matrix and report")
    print(confusion_table(y_test, y_pred, ["B", "M"]))
    print()
    print(metrics.classification_report(y_test, y_pred))

    section("Effect of max_features (200 trees, OOB accuracy)")
    rows = []
    for mf in [1, 2, "sqrt", 10, 0.5, None]:
        f = RandomForestClassifier(200, max_features=mf, oob_score=True, random_state=0).fit(X_train, y_train)
        rows.append((str(mf), f.estimators_[0]._n_features_per_split, f.oob_score_, f.score(X_test, y_test)))
    print(table(rows, ["max_features", "features/split", "OOB acc", "test acc"]))

    section("Top 8 features (mean Gini decrease)")
    order = np.argsort(-forest.feature_importances_)[:8]
    print(table([(data.feature_names[i], forest.feature_importances_[i]) for i in order], ["feature", "importance"]))


def wine_demo():
    title("Random Forest Classifier from scratch | Wine (3 cultivars)")
    data = load_wine()
    X_train, X_test, y_train, y_test = train_test_split(
        data.X, data.y, test_size=0.3, random_state=42, stratify=data.y
    )
    tree = DecisionTreeClassifier(random_state=0).fit(X_train, y_train)
    forest = RandomForestClassifier(200, oob_score=True, random_state=0).fit(X_train, y_train)
    print(f"Single tree test accuracy:   {tree.score(X_test, y_test):.4f}")
    print(f"Random forest test accuracy: {forest.score(X_test, y_test):.4f}   (OOB {forest.oob_score_:.4f})")
    print(confusion_table(y_test, forest.predict(X_test), forest.classes_.tolist()))


def main():
    breast_cancer_demo()
    wine_demo()


if __name__ == "__main__":
    main()
