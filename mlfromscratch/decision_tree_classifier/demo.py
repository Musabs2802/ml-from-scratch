"""Decision Tree Classifier on real data.

1. Iris: 3 species, small and readable tree
2. Breast Cancer: malignant vs benign, depth tuning with cross-validation

Run from the repository root:

    python -m mlfromscratch.decision_tree_classifier.demo
"""

import numpy as np

from mlfromscratch import metrics
from mlfromscratch._demo_utils import confusion_table, section, table, title
from mlfromscratch.datasets import load_breast_cancer, load_iris
from mlfromscratch.decision_tree_classifier import DecisionTreeClassifier
from mlfromscratch.model_selection import cross_val_score, train_test_split


def iris_demo():
    title("Decision Tree Classifier from scratch | Iris (3 species)")
    data = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        data.X, data.y, test_size=0.3, random_state=42, stratify=data.y
    )
    rows = []
    for criterion in ["gini", "entropy"]:
        tree = DecisionTreeClassifier(criterion=criterion, max_depth=3).fit(X_train, y_train)
        rows.append((criterion, tree.get_depth(), tree.get_n_leaves(),
                     tree.score(X_train, y_train), tree.score(X_test, y_test)))
    print(table(rows, ["criterion", "depth", "leaves", "train acc", "test acc"]))

    section("Regularisation: max_depth x min_samples_leaf")
    rows = []
    for depth in [2, 3, 4, None]:
        for min_leaf in [1, 5]:
            params = dict(max_depth=depth, min_samples_leaf=min_leaf)
            tree = DecisionTreeClassifier(**params).fit(X_train, y_train)
            cv = cross_val_score(DecisionTreeClassifier(**params), X_train, y_train, cv=5, random_state=0)
            rows.append((str(depth), min_leaf, tree.get_n_leaves(), tree.score(X_train, y_train),
                         cv.mean(), tree.score(X_test, y_test)))
    print(table(rows, ["max_depth", "min_leaf", "leaves", "train acc", "CV acc", "test acc"]))
    print("Leaves with a single sample memorise noise; min_samples_leaf=5 generalises better.")

    tree = DecisionTreeClassifier(criterion="gini", max_depth=3, min_samples_leaf=5).fit(X_train, y_train)
    section("Learned rules (gini, max_depth=3, min_samples_leaf=5)")
    print(tree.export_text(data.feature_names, decimals=2))
    section("Test-set confusion matrix")
    print(confusion_table(y_test, tree.predict(X_test), tree.classes_.tolist()))
    section("Feature importances")
    print(table(list(zip(data.feature_names, tree.feature_importances_)), ["feature", "importance"]))


def breast_cancer_demo():
    title("Decision Tree Classifier from scratch | Breast Cancer (malignant vs benign)")
    data = load_breast_cancer()
    X_train, X_test, y_train, y_test = train_test_split(
        data.X, data.y, test_size=0.2, random_state=42, stratify=data.y
    )
    section("Choosing max_depth with 5-fold cross-validation")
    rows = []
    for depth in [1, 2, 3, 4, 5, 6, 8, None]:
        cv = cross_val_score(DecisionTreeClassifier(max_depth=depth), X_train, y_train, cv=5, random_state=0)
        tree = DecisionTreeClassifier(max_depth=depth).fit(X_train, y_train)
        rows.append((str(depth), tree.get_n_leaves(), tree.score(X_train, y_train), cv.mean(), cv.std()))
    print(table(rows, ["max_depth", "leaves", "train acc", "CV acc", "CV std"]))
    best = rows[int(np.argmax([r[3] for r in rows]))][0]
    best = None if best == "None" else int(best)

    section(f"Final tree (max_depth={best}) on the test set")
    tree = DecisionTreeClassifier(max_depth=best).fit(X_train, y_train)
    y_pred = tree.predict(X_test)
    print(f"Accuracy : {metrics.accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {metrics.precision_score(y_test, y_pred, pos_label='M'):.4f}")
    print(f"Recall   : {metrics.recall_score(y_test, y_pred, pos_label='M'):.4f}")
    print(f"F1       : {metrics.f1_score(y_test, y_pred, pos_label='M'):.4f}")
    print(confusion_table(y_test, y_pred, ["B", "M"]))
    order = np.argsort(-tree.feature_importances_)[:5]
    print("\nTop features:")
    print(table([(data.feature_names[i], tree.feature_importances_[i]) for i in order], ["feature", "importance"]))


def main():
    iris_demo()
    breast_cancer_demo()


if __name__ == "__main__":
    main()
