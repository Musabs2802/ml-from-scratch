"""Linear Regression on the Auto MPG dataset: predict a car's fuel economy (mpg).

Run from the repository root:

    python -m mlfromscratch.linear_regression.demo
"""

import numpy as np

from mlfromscratch._demo_utils import regression_report, section, table, title
from mlfromscratch.datasets import load_auto_mpg
from mlfromscratch.linear_regression import LinearRegression
from mlfromscratch.model_selection import cross_val_score, train_test_split
from mlfromscratch.preprocessing import OneHotEncoder, StandardScaler


def main():
    title("Linear Regression from scratch | Auto MPG (predict miles per gallon)")
    data = load_auto_mpg()

    # 'origin' (1 = USA, 2 = Europe, 3 = Japan) is a category, not a quantity:
    # one-hot encode it, dropping USA as the reference level to avoid the dummy trap.
    origin_col = data.feature_names.index("origin")
    numeric_cols = [i for i in range(data.X.shape[1]) if i != origin_col]
    encoder = OneHotEncoder(drop_first=True).fit(data.X[:, [origin_col]])
    X = np.hstack([data.X[:, numeric_cols], encoder.transform(data.X[:, [origin_col]])])
    feature_names = [data.feature_names[i] for i in numeric_cols] + ["origin_europe", "origin_japan"]
    y = data.y
    print(f"Samples: {X.shape[0]}, features: {X.shape[1]} -> {feature_names}")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Train: {len(y_train)}   Test: {len(y_test)}")

    section("Baseline: always predict the training mean")
    regression_report("Mean predictor (test)", y_test, np.full_like(y_test, y_train.mean()))

    section("1) Normal equation on raw features")
    ols = LinearRegression(method="normal").fit(X_train, y_train)
    regression_report("Normal equation (train)", y_train, ols.predict(X_train))
    regression_report("Normal equation (test)", y_test, ols.predict(X_test))
    print(f"\nIntercept: {ols.intercept_:.4f}")
    print(table(list(zip(feature_names, ols.coef_)), ["feature", "coef (mpg per unit)"]))

    section("2) Gradient descent on standardised features")
    scaler = StandardScaler().fit(X_train)
    Z_train, Z_test = scaler.transform(X_train), scaler.transform(X_test)
    gd = LinearRegression(method="gd", learning_rate=0.1, n_iters=20000).fit(Z_train, y_train)
    exact = LinearRegression(method="normal").fit(Z_train, y_train)
    regression_report("Gradient descent (test)", y_test, gd.predict(Z_test))
    print(f"Iterations run: {gd.n_iter_}, cost: {gd.loss_history_[0]:.2f} -> {gd.loss_history_[-1]:.4f}")
    print(f"Max |w_gd - w_normal| = {np.max(np.abs(gd.coef_ - exact.coef_)):.2e}  (GD converges to the exact solution)")
    print("\nStandardised coefficients (mpg change per 1 std-dev increase; comparable across features):")
    order = np.argsort(-np.abs(gd.coef_))
    print(table([(feature_names[i], gd.coef_[i]) for i in order], ["feature", "std. coef"]))

    section("3) Ridge (L2) regularisation on standardised features")
    rows = []
    for alpha in [0.0, 1.0, 10.0, 100.0]:
        model = LinearRegression(alpha=alpha).fit(Z_train, y_train)
        cv = cross_val_score(LinearRegression(alpha=alpha), Z_train, y_train, cv=5, random_state=0)
        rows.append((alpha, cv.mean(), model.score(Z_test, y_test), np.linalg.norm(model.coef_)))
    print(table(rows, ["alpha", "5-fold CV R2", "test R2", "||w||"]))

    section("4) Residual check (model assumptions)")
    train_residuals = y_train - ols.predict(X_train)
    print(f"Mean train residual: {train_residuals.mean():.2e} (exactly 0 by construction with an intercept)")
    residuals = y_test - ols.predict(X_test)
    print(f"Mean test residual:  {residuals.mean():.3f}")
    pred = ols.predict(X_test)
    low, high = pred < np.median(pred), pred >= np.median(pred)
    print(f"Residual std for low predictions:  {residuals[low].std():.3f}")
    print(f"Residual std for high predictions: {residuals[high].std():.3f}")
    print("A larger spread for high-mpg cars hints at heteroscedasticity and mild non-linearity.")


if __name__ == "__main__":
    main()
