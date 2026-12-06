"""KNN Regressor on the Auto MPG dataset (same split as the linear regression demo).

Run from the repository root:

    python -m mlfromscratch.knn_regressor.demo
"""

import numpy as np

from mlfromscratch._demo_utils import regression_report, section, table, title
from mlfromscratch.datasets import load_auto_mpg
from mlfromscratch.knn_regressor import KNNRegressor
from mlfromscratch.linear_regression import LinearRegression
from mlfromscratch.model_selection import cross_val_score, train_test_split
from mlfromscratch.preprocessing import OneHotEncoder, StandardScaler


def load_features():
    data = load_auto_mpg(include_car_name=True)
    origin_col = data.feature_names.index("origin")
    numeric_cols = [i for i in range(data.X.shape[1]) if i != origin_col]
    onehot = OneHotEncoder(drop_first=True).fit(data.X[:, [origin_col]])
    X = np.hstack([data.X[:, numeric_cols], onehot.transform(data.X[:, [origin_col]])])
    names = [data.feature_names[i] for i in numeric_cols] + ["origin_europe", "origin_japan"]
    return X, data.y, names, np.array(data.extra["car_name"])


def main():
    title("KNN Regressor from scratch | Auto MPG (predict miles per gallon)")
    X, y, names, cars = load_features()
    X_train, X_test, y_train, y_test, cars_train, cars_test = train_test_split(
        X, y, cars, test_size=0.2, random_state=42
    )
    print(f"Train: {len(y_train)}   Test: {len(y_test)}   Features: {names}")

    section("Why scaling matters (k = 5)")
    raw = KNNRegressor(n_neighbors=5).fit(X_train, y_train)
    regression_report("Raw features", y_test, raw.predict(X_test))
    scaler = StandardScaler().fit(X_train)
    Z_train, Z_test = scaler.transform(X_train), scaler.transform(X_test)
    regression_report("Standardised features", y_test, KNNRegressor(5).fit(Z_train, y_train).predict(Z_test))
    print(f"Raw feature ranges: weight spans {np.ptp(X_train[:, 3]):.0f} lb, acceleration only "
          f"{np.ptp(X_train[:, 4]):.1f} s,\nso unscaled distances are almost entirely about weight. "
          "Weight is also the single most predictive\nfeature here, so the damage is small "
          "(see the KNN classifier demo for a dramatic case).")

    section("Choosing k and the weighting with 5-fold cross-validation")
    rows = []
    for k in [1, 3, 5, 7, 10, 15, 20, 30, 50]:
        uni = cross_val_score(KNNRegressor(k), Z_train, y_train, cv=5, random_state=0).mean()
        dis = cross_val_score(KNNRegressor(k, weights="distance"), Z_train, y_train, cv=5, random_state=0).mean()
        rows.append((k, uni, dis))
    print(table(rows, ["k", "CV R2 uniform", "CV R2 distance"]))
    best = max(((r[1], r[0], "uniform") for r in rows), key=lambda t: t[0])
    best = max([best] + [(r[2], r[0], "distance") for r in rows], key=lambda t: t[0])
    best_k, best_w = best[1], best[2]
    print(f"\nBest: k = {best_k}, weights = '{best_w}' (CV R2 = {best[0]:.4f})")
    print("Small k -> low bias, high variance (noisy); large k -> smooth but biased towards the mean.")

    section("Test-set comparison")
    regression_report("Mean predictor", y_test, np.full_like(y_test, y_train.mean()))
    regression_report("Linear regression", y_test, LinearRegression().fit(X_train, y_train).predict(X_test))
    model = KNNRegressor(best_k, weights=best_w).fit(Z_train, y_train)
    regression_report(f"KNN (k={best_k}, {best_w})", y_test, model.predict(Z_test))

    section("Explaining one prediction: its nearest neighbours")
    i = 0
    dist, idx = model.kneighbors(Z_test[i:i + 1])
    print(f"Query: {cars_test[i]} (true mpg {y_test[i]:.1f}) -> predicted {model.predict(Z_test[i:i + 1])[0]:.1f}")
    print(table([(cars_train[j], y_train[j], d) for d, j in zip(dist[0], idx[0])],
                ["neighbour", "mpg", "distance (std units)"]))


if __name__ == "__main__":
    main()
