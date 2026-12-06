"""Random Forest Regressor on the red Wine Quality dataset (same split as the decision tree demo).

Run from the repository root (takes ~30 s, since every tree is grown in pure Python/NumPy):

    python -m mlfromscratch.random_forest_regressor.demo
"""

import numpy as np

from mlfromscratch._demo_utils import regression_report, section, table, title
from mlfromscratch.datasets import load_wine_quality
from mlfromscratch.decision_tree_regressor import DecisionTreeRegressor
from mlfromscratch.metrics import r2_score
from mlfromscratch.model_selection import train_test_split
from mlfromscratch.random_forest_regressor import RandomForestRegressor


def tree_diagnostics(forest, X, y):
    """Mean pairwise correlation of the trees' predictions (across test samples) and the
    average R^2 of a single tree, versus the R^2 of the whole ensemble."""
    preds = np.array([t.predict(X) for t in forest.estimators_])      # (B, n)
    corr = np.corrcoef(preds)
    rho = corr[np.triu_indices_from(corr, k=1)].mean()
    single = np.mean([r2_score(y, p) for p in preds])
    return rho, single, r2_score(y, preds.mean(axis=0))


def main():
    title("Random Forest Regressor from scratch | Red Wine Quality (score 3-8)")
    data = load_wine_quality()
    X_train, X_test, y_train, y_test = train_test_split(data.X, data.y, test_size=0.2, random_state=42)
    print(f"Train: {len(y_train)}   Test: {len(y_test)}   Features: {X_train.shape[1]}")

    section("Single tree vs bagging vs random forest (100 trees each)")
    regression_report("Mean predictor", y_test, np.full_like(y_test, y_train.mean()))
    tree = DecisionTreeRegressor(random_state=0).fit(X_train, y_train)
    regression_report("Single full-depth tree", y_test, tree.predict(X_test))
    bagging = RandomForestRegressor(n_estimators=100, max_features=None, oob_score=True,
                                    random_state=0).fit(X_train, y_train)
    regression_report("Bagging (all 11 features/split)", y_test, bagging.predict(X_test))
    forest = RandomForestRegressor(n_estimators=100, max_features=1 / 3, oob_score=True,
                                   random_state=0).fit(X_train, y_train)
    regression_report("Random forest (3 features/split)", y_test, forest.predict(X_test))
    print(f"\nOut-of-bag R2 (free validation estimate): bagging {bagging.oob_score_:.4f}, "
          f"random forest {forest.oob_score_:.4f}")

    section("Why it works: averaging decorrelated trees reduces variance")
    rows = []
    for name, model in [("Bagging", bagging), ("Random forest", forest)]:
        rows.append((name, *tree_diagnostics(model, X_test, y_test)))
    print(table(rows, ["ensemble", "corr between trees", "R2 of one tree (avg)", "R2 of the average"]))
    print("Each tree alone is poor. Random feature subsets make the trees individually a little")
    print("worse but less correlated, so their errors cancel more when averaged.")

    section("Test R2 as trees are added (one 200-tree forest)")
    big = RandomForestRegressor(n_estimators=200, random_state=1).fit(X_train, y_train)
    preds = np.array([t.predict(X_test) for t in big.estimators_])
    running = np.cumsum(preds, axis=0) / np.arange(1, len(preds) + 1)[:, None]
    rows = [(b, r2_score(y_test, running[b - 1])) for b in [1, 5, 10, 25, 50, 100, 200]]
    print(table(rows, ["n_estimators", "test R2"]))
    print("More trees never overfit; the gain just flattens out.")

    section("Feature importances (mean variance reduction over 100 trees)")
    order = np.argsort(-forest.feature_importances_)
    print(table([(data.feature_names[i], forest.feature_importances_[i]) for i in order], ["feature", "importance"]))


if __name__ == "__main__":
    main()
