# Decision Tree Regressor

> Predict a number by asking a sequence of **yes/no questions about the features**
> (*"is alcohol ≤ 10.5?"*). Each final group (leaf) predicts the **average target** of its training samples.

| | |
|---|---|
| **Task** | Regression |
| **Implementation** | [`model.py`](model.py): `DecisionTreeRegressor`, built on the shared CART engine [`../_tree.py`](../_tree.py) |
| **Demo** | [`demo.py`](demo.py): red Wine Quality (predict the expert score 3–8) |
| **Run** | `python -m mlfromscratch.decision_tree_regressor.demo` |

---

## 1. Intuition

A regression tree cuts the feature space into rectangles and predicts a constant (the mean) inside each one.
The prediction function is therefore a **piecewise-constant step function**.

The algorithm is **CART** (Classification And Regression Trees, Breiman et al. 1984):

1. Look at every feature and every possible threshold.
2. Pick the single question that makes the two resulting groups **as homogeneous as possible**,
   meaning lowest variance of $y$ inside each group.
3. Repeat inside each group (recursion) until a stopping rule fires.

This is a **greedy** algorithm: it picks the best split *now* and never revisits it.
Finding the globally optimal tree is NP-hard.

## 2. The model

A fitted tree with leaves (regions) $R_1, \dots, R_M$ predicts

$$
\hat{f}(\mathbf{x}) = \sum_{m=1}^{M} c_m\,\mathbb{1}[\mathbf{x} \in R_m],
\qquad c_m = \frac{1}{|R_m|}\sum_{i:\,\mathbf{x}_i \in R_m} y_i
$$

The leaf value $c_m$ is the mean, because the mean is the constant that minimises squared error inside a region.

## 3. Assumptions

Decision trees are **non-parametric**. They make very few assumptions:

- **No linearity, normality or homoscedasticity assumptions.** Trees model non-linear effects and interactions automatically.
- **No feature scaling needed.** Splits depend only on the *order* of feature values, so any monotonic transformation gives the same tree.
- **Samples are independent and identically distributed (i.i.d.)**, as for any supervised model.
- **The target is well approximated by a piecewise-constant function** with axis-aligned boundaries.
  Smooth or diagonal relationships need many splits; a line $y = x_1 + x_2$, for example, becomes a staircase.
- **Extrapolation is impossible.** A tree never predicts outside the range of training targets.

## 4. Split criterion: variance (MSE) reduction

The impurity of a node $S$ with $n_S$ samples is the variance of its targets, which is also the MSE of predicting their mean:

$$
I(S) = \frac{1}{n_S}\sum_{i \in S}\left(y_i - \bar{y}_S\right)^2
$$

A split of feature $j$ at threshold $t$ sends $S_L = \{x_j \le t\}$ left and $S_R = \{x_j > t\}$ right.
The **weighted child impurity** is

$$
I_{\text{children}}(j, t) = \frac{n_L}{n_S} I(S_L) + \frac{n_R}{n_S} I(S_R)
$$

and the best split maximises the **impurity decrease** (variance reduction):

$$
(j^*, t^*) = \arg\max_{j,\,t}\;\Delta I = I(S) - I_{\text{children}}(j, t)
$$

### Fast computation with cumulative sums

The naive approach recomputes two variances for each of the $n-1$ thresholds, which costs $O(n^2)$ per feature.
The code instead sorts by the feature once and uses

$$
\text{SSE}(S) = \sum y_i^2 - \frac{\left(\sum y_i\right)^2}{n_S}
$$

With cumulative sums of $y$ and $y^2$, the left and right SSE for *every* threshold come out of a few vectorised
NumPy operations: $O(n \log n)$ per feature, dominated by the sort.
See `_children_impurity` in [`model.py`](model.py). Thresholds are midpoints between consecutive distinct values.

## 5. Algorithm step by step

```
grow(node samples S, depth):
    value     = mean(y_S)
    impurity  = var(y_S)
    if impurity == 0  or  |S| < min_samples_split  or  depth == max_depth:
        return Leaf(value)
    for each candidate feature j (all, or a random subset of max_features):
        sort S by x_j
        for every cut between distinct values (respecting min_samples_leaf):
            compute weighted child variance
    pick (j*, t*) with the lowest child variance
    if (|S|/n) * (impurity - child variance) < min_impurity_decrease:
        return Leaf(value)
    left  = grow(S where x_j* <= t*, depth+1)
    right = grow(S where x_j* >  t*, depth+1)
    return Node(j*, t*, left, right)
```

**Prediction:** start at the root, go left if $x_{j} \le t$, otherwise right, and return the leaf's mean.

**Feature importance:** the sum of $n_S \cdot \Delta I$ over every split that uses feature $j$, normalised to sum to 1.

## 6. Overfitting and pruning

An unlimited tree keeps splitting until every leaf is pure. It **memorises** the training data
(train R² = 1.0) and generalises poorly: low bias, very high variance. The controls are:

| Pre-pruning parameter | Effect |
|-----------------------|--------|
| `max_depth` | caps the number of questions on any path |
| `min_samples_split` | a node needs this many samples to be split |
| `min_samples_leaf` | each leaf keeps at least this many samples, which smooths predictions |
| `min_impurity_decrease` | ignore splits that barely help |

Choose them with cross-validation, as the demo does. Post-pruning (cost-complexity pruning,
minimising $\text{SSE} + \alpha\,|\text{leaves}|$) is another option. **Random forests** (see
[`random_forest_regressor`](../random_forest_regressor/)) solve the variance problem by averaging many trees.

## 7. Worked example by hand

$x = [1, 2, 3, 4, 5, 6]$, $y = [10, 12, 11, 30, 32, 29]$.
Root: $\bar{y} = 20.67$, $I(\text{root}) = \operatorname{var}(y) = 94.56$.

Evaluate every threshold (midpoints between consecutive $x$ values):

| threshold | left $y$ | $\bar{y}_L$ | $I(S_L)$ | right $y$ | $\bar{y}_R$ | $I(S_R)$ | weighted $I_\text{children}$ |
|---:|---|---:|---:|---|---:|---:|---:|
| 1.5 | [10] | 10.00 | 0.000 | [12, 11, 30, 32, 29] | 22.80 | 86.160 | 71.80 |
| 2.5 | [10, 12] | 11.00 | 1.000 | [11, 30, 32, 29] | 25.50 | 71.250 | 47.83 |
| **3.5** | [10, 12, 11] | 11.00 | 0.667 | [30, 32, 29] | 30.33 | 1.556 | **1.11** |
| 4.5 | [10, 12, 11, 30] | 15.75 | 68.188 | [32, 29] | 30.50 | 2.250 | 46.21 |
| 5.5 | [10, 12, 11, 30, 32] | 19.00 | 96.800 | [29] | 29.00 | 0.000 | 80.67 |

For example, at threshold 3.5: $\frac{3}{6}(0.667) + \frac{3}{6}(1.556) = 1.11$.
The best split is $x \le 3.5$, with variance reduction $94.56 - 1.11 = 93.44$.

```
|--- x <= 3.500
|   |--- value: 11.000  [n=3]
|--- x >  3.500
|   |--- value: 30.333  [n=3]
```

A second level would split the left node at $x \le 1.5$ (child variance $\frac{1}{3}\cdot0 + \frac{2}{3}\cdot0.25 = 0.167$,
which beats $0.667$ at $x \le 2.5$). The output above is exactly what `DecisionTreeRegressor(max_depth=1).export_text(["x"])` prints.

## 8. Usage

```python
from mlfromscratch.decision_tree_regressor import DecisionTreeRegressor

tree = DecisionTreeRegressor(max_depth=4, min_samples_leaf=5)
tree.fit(X_train, y_train)                 # no scaling needed
tree.predict(X_test)
tree.score(X_test, y_test)                 # R^2
tree.feature_importances_
print(tree.export_text(feature_names))     # if/else rules
tree.get_depth(), tree.get_n_leaves()
```

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `max_depth` | `None` | maximum depth (`None` = grow until pure) |
| `min_samples_split` | `2` | minimum samples needed to split a node |
| `min_samples_leaf` | `1` | minimum samples in each leaf |
| `max_features` | `None` | features tried per split: `None`, int, float fraction, `"sqrt"`, `"log2"` |
| `min_impurity_decrease` | `0.0` | minimum weighted variance reduction for a split |
| `random_state` | `None` | seed for feature sub-sampling |

## 9. Results on real data: red Wine Quality

1,279 training and 320 test wines, 11 physicochemical features, target = quality score.

| max_depth | leaves | train R² | 5-fold CV R² | test R² |
|---:|---:|---:|---:|---:|
| 1 | 2 | 0.194 | 0.191 | 0.088 |
| 2 | 4 | 0.274 | 0.234 | 0.167 |
| 3 | 8 | 0.355 | 0.287 | 0.226 |
| **4** | 16 | 0.415 | **0.302** | 0.201 |
| 6 | 46 | 0.551 | 0.254 | 0.183 |
| 10 | 203 | 0.857 | 0.085 | 0.020 |
| None | 337 | **1.000** | 0.014 | −0.072 |

This is the **bias-variance trade-off** in one table. Training R² always rises with depth,
while validation R² peaks at depth 4 and then collapses as the tree memorises noise.

| Model (test set) | R² | RMSE | MAE |
|---|---:|---:|---:|
| Mean predictor | −0.021 | 0.777 | 0.659 |
| Linear regression (reference) | 0.321 | 0.634 | 0.480 |
| Tree, unlimited depth | −0.072 | 0.797 | 0.447 |
| Tree, `max_depth=4, min_samples_leaf=5` | 0.256 | 0.663 | 0.513 |

- A single tree is **unstable**. Here it does not beat linear regression, which is why we build random forests next.
  See the [random forest results](../random_forest_regressor/README.md#9-results-on-real-data-red-wine-quality) on the same split.
- Feature importances: `alcohol` 0.57, `sulphates` 0.19, `volatile_acidity` 0.18.
  These match the wine-science literature: more alcohol and sulphates and less acetic acid go with higher scores.
- The depth-2 tree is directly readable:

```
|--- alcohol <= 10.525
|   |--- sulphates <= 0.535  -> 5.05  [n=185]
|   |--- sulphates >  0.535  -> 5.47  [n=597]
|--- alcohol >  10.525
|   |--- sulphates <= 0.645  -> 5.78  [n=222]
|   |--- sulphates >  0.645  -> 6.37  [n=275]
```

Depth-limited trees produce **identical predictions to scikit-learn's `DecisionTreeRegressor`** (see `tests/`).

## 10. Strengths and weaknesses

**Strengths:** interpretable rules, no scaling needed, captures non-linearity and interactions,
handles mixed feature types, fast predictions.

**Weaknesses:** high variance (small data changes produce a different tree), a staircase approximation of smooth
functions, no extrapolation, and a greedy algorithm that is not globally optimal.

## References

- Breiman, Friedman, Olshen & Stone, *Classification and Regression Trees*, 1984.
- Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning*, 2nd ed., §9.2.
