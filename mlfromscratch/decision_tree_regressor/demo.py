"""Decision Tree Regressor on the red Wine Quality dataset: predict the quality score (3-8).

Run from the repository root:

    python -m mlfromscratch.decision_tree_regressor.demo
"""

import numpy as np

from mlfromscratch._demo_utils import regression_report, section, table, title
from mlfromscratch.datasets import load_wine_quality
from mlfromscratch.decision_tree_regressor import DecisionTreeRegressor
from mlfromscratch.linear_regression import LinearRegression
from mlfromscratch.model_selection import cross_val_score, train_test_split


def main():
    title("Decision Tree Regressor from scratch | Red Wine Quality (score 3-8)")
    data = load_wine_quality()
    X, y = data.X, data.y
    print(f"Samples: {X.shape[0]}, features: {X.shape[1]}")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Train: {len(y_train)}   Test: {len(y_test)}   (trees need no feature scaling)")

    section("Effect of max_depth (bias-variance trade-off)")
    rows = []
    for depth in [1, 2, 3, 4, 5, 6, 8, 10, None]:
        tree = DecisionTreeRegressor(max_depth=depth, random_state=0).fit(X_train, y_train)
        cv = cross_val_score(DecisionTreeRegressor(max_depth=depth), X_train, y_train, cv=5, random_state=0)
        rows.append((str(depth), tree.get_n_leaves(), tree.score(X_train, y_train), cv.mean(), tree.score(X_test, y_test)))
    print(table(rows, ["max_depth", "leaves", "train R2", "5-fold CV R2", "test R2"]))
    best_depth = rows[int(np.argmax([r[3] for r in rows]))][0]
    best_depth = None if best_depth == "None" else int(best_depth)
    print(f"\nBest depth by cross-validation: {best_depth}")

    section("Final models on the test set")
    regression_report("Mean predictor", y_test, np.full_like(y_test, y_train.mean()))
    regression_report("Linear regression (reference)", y_test, LinearRegression().fit(X_train, y_train).predict(X_test))
    full = DecisionTreeRegressor(random_state=0).fit(X_train, y_train)
    regression_report("Tree, unlimited depth (overfit)", y_test, full.predict(X_test))
    tree = DecisionTreeRegressor(max_depth=best_depth, min_samples_leaf=5, random_state=0).fit(X_train, y_train)
    regression_report(f"Tree, max_depth={best_depth}, min_leaf=5", y_test, tree.predict(X_test))
    print(f"Unlimited tree: depth {full.get_depth()}, {full.get_n_leaves()} leaves "
          f"(train R2 = {full.score(X_train, y_train):.3f} -> memorises the training set)")

    section("Feature importances (variance reduction)")
    order = np.argsort(-tree.feature_importances_)[:6]
    print(table([(data.feature_names[i], tree.feature_importances_[i]) for i in order], ["feature", "importance"]))

    section("A depth-2 tree is readable as rules")
    small = DecisionTreeRegressor(max_depth=2).fit(X_train, y_train)
    print(small.export_text(data.feature_names))


if __name__ == "__main__":
    main()
