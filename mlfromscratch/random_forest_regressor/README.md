# Random Forest Regressor

> Train many decision trees, each on a **random bootstrap sample** of the data and using a
> **random subset of features at every split**, then **average** their predictions.

| | |
|---|---|
| **Task** | Regression |
| **Implementation** | [`model.py`](model.py): `RandomForestRegressor`, built on the bagging engine [`../_forest.py`](../_forest.py) and the [Decision Tree Regressor](../decision_tree_regressor/) |
| **Demo** | [`demo.py`](demo.py): red Wine Quality (same split as the decision tree demo) |
| **Run** | `python -m mlfromscratch.random_forest_regressor.demo` (about 25 s) |

---

## 1. Intuition

A fully grown decision tree has **low bias but very high variance**: change a few training rows and you get a
different tree with different predictions. Averaging many such trees keeps the low bias while cancelling much of
the variance. This is the "wisdom of crowds", and it only works if the trees **make different mistakes**.

Random forests (Breiman, 2001) make the trees different in two ways:

1. **Bagging (bootstrap aggregating):** each tree is trained on $n$ rows drawn *with replacement* from the $n$ training rows.
2. **Feature sub-sampling:** at every split, a tree may only choose among `max_features` randomly selected features.
   This stops every tree from splitting on the same dominant feature first, which **decorrelates** the trees.

## 2. The model

With $B$ trees $T_1, \dots, T_B$, each grown on bootstrap sample $\mathcal{D}_b$ with random feature subsets $\Theta_b$:

$$
\hat{f}_{\text{RF}}(\mathbf{x}) = \frac{1}{B}\sum_{b=1}^{B} T_b(\mathbf{x};\,\mathcal{D}_b, \Theta_b)
$$

## 3. Why averaging works: the variance formula

Suppose each tree's prediction at a point $\mathbf{x}$ is a random variable (random over the training sample and the
algorithm's randomness) with variance $\sigma^2$, and any two trees have correlation $\rho$. Then the variance of
their average is

$$
\operatorname{Var}\!\left(\frac{1}{B}\sum_{b=1}^{B} T_b\right) = \rho\,\sigma^2 + \frac{1-\rho}{B}\,\sigma^2
$$

- The second term **vanishes as $B$ grows**, so adding trees never hurts and just yields diminishing returns.
- The first term **does not shrink with $B$**. The only way to lower it is to reduce the correlation $\rho$.
  Feature sub-sampling does exactly that: it makes each tree slightly worse but much less correlated.
- **Bias** is unchanged by averaging, since it is the bias of one deep tree, which is low. That is why forests use
  **deep, unpruned trees**.

## 4. Assumptions

Random forests inherit the tree's lack of distributional assumptions:

- No linearity, normality or scaling requirements, and interactions are captured automatically.
- **i.i.d. samples.** Bootstrap and out-of-bag estimates assume rows are exchangeable, so be careful with time series
  and grouped data.
- **Enough informative features relative to `max_features`.** If only a few of many features matter, a very small
  `max_features` often gives splits without any useful feature.
- **No extrapolation.** Like single trees, predictions stay within the range of training targets.

## 5. Out-of-bag (OOB) evaluation

The probability that a given row is **never** drawn in a bootstrap sample of size $n$ is

$$
\left(1 - \frac{1}{n}\right)^n \xrightarrow{n\to\infty} e^{-1} \approx 0.368
$$

So each tree never sees about 36.8% of the rows: its **out-of-bag** rows. Predicting each row using only the trees
that did not train on it gives a nearly unbiased estimate of test performance, without a separate validation set
(`oob_score=True`).

## 6. Algorithm step by step

```
fit(X, y):
    for b = 1 .. B:
        idx_b  = n random row indices drawn with replacement
        tree_b = DecisionTreeRegressor(max_features=m, max_depth=None, random_state=seed_b)
        tree_b.fit(X[idx_b], y[idx_b])        # each split looks at m random features only
        if oob_score: add tree_b's predictions to the rows NOT in idx_b
    feature_importances_ = mean over trees of each tree's importances
    oob_score_           = R^2 of the averaged out-of-bag predictions

predict(x):
    return mean(tree_b.predict(x) for all b)
```

**Hyperparameter defaults:** `max_features = 1/3` of the features, Breiman's $p/3$ rule for regression.
(scikit-learn uses 1.0, plain bagging, by default.) Trees are grown to full depth.

## 7. Worked example by hand

Data from the tree example: $x = [1,2,3,4,5,6]$, $y = [10,12,11,30,32,29]$. Build $B=3$ stumps (depth-1 trees)
on three bootstrap samples (indices drawn with replacement, written as $x$ values):

| tree | bootstrap $x$ | best split | left mean | right mean | out-of-bag rows |
|---|---|---|---:|---:|---|
| 1 | 1, 1, 3, 4, 5, 6 | $x \le 3.5$ | 10.33 | 30.33 | $x=2$ |
| 2 | 2, 3, 3, 4, 6, 6 | $x \le 3.5$ | 11.33 | 29.33 | $x=1,\ 5$ |
| 3 | 1, 2, 4, 4, 5, 5 | $x \le 3.0$ | 11.00 | 31.00 | $x=3,\ 6$ |

Each tree saw a different sample and so learned a slightly different rule.

**Prediction** for a new point $x = 3.7$: the trees say $30.33$, $29.33$ and $31.00$, so the forest
predicts $(30.33 + 29.33 + 31.00)/3 = 30.22$.

**OOB predictions** use only trees that did not see the row:
$x=1 \to 11.33$ (true 10), $x=2 \to 10.33$ (true 12), $x=3 \to 11.00$ (true 11),
$x=5 \to 29.33$ (true 32), $x=6 \to 31.00$ (true 29). The row $x=4$ was in every bootstrap sample,
so it has no OOB prediction. With hundreds of trees that almost never happens.

## 8. Usage

```python
from mlfromscratch.random_forest_regressor import RandomForestRegressor

rf = RandomForestRegressor(n_estimators=200, max_features=1/3, oob_score=True, random_state=0)
rf.fit(X_train, y_train)
rf.predict(X_test)
rf.score(X_test, y_test)          # R^2
rf.oob_score_                     # validation estimate for free
rf.feature_importances_
rf.estimators_[0]                 # the individual DecisionTreeRegressor objects
```

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `n_estimators` | `100` | number of trees $B$ (more = better but slower) |
| `max_features` | `1/3` | features per split: int, float fraction, `"sqrt"`, `"log2"`, `None` (= bagging) |
| `max_depth` | `None` | depth of each tree (forests usually use full depth) |
| `min_samples_split` / `min_samples_leaf` | `2` / `1` | tree size controls |
| `bootstrap` | `True` | sample rows with replacement for each tree |
| `max_samples` | `None` | bootstrap size (default $n$) |
| `oob_score` | `False` | compute `oob_score_` and `oob_prediction_` |
| `random_state` | `None` | seed for reproducibility |

## 9. Results on real data: red Wine Quality

Same split as the decision tree demo: 1,279 train and 320 test wines, 11 features, 100 trees.

| Model (test set) | R² | RMSE | MAE |
|---|---:|---:|---:|
| Mean predictor | −0.021 | 0.777 | 0.659 |
| Single full-depth tree | −0.072 | 0.797 | 0.447 |
| Best pruned single tree (`max_depth=4`) | 0.256 | 0.663 | 0.513 |
| Linear regression | 0.321 | 0.634 | 0.480 |
| Bagging (`max_features=None`) | 0.454 | 0.568 | 0.389 |
| **Random forest (`max_features=1/3`, 3 features/split)** | **0.495** | **0.547** | **0.385** |

**Out-of-bag R²** is 0.484, close to the test R² of 0.495, without touching the test set.

**Why it works**, measured on the test set:

| Ensemble | correlation between trees | R² of one tree (average) | R² of the average |
|---|---:|---:|---:|
| Bagging | 0.464 | −0.202 | 0.454 |
| Random forest | **0.397** | −0.217 | **0.495** |

Each individual tree is *worse than predicting the mean*. Feature sub-sampling makes the trees slightly worse
individually but less correlated, and that gives a better average. This is the $\rho\sigma^2$ term of section 3 in action.
(Here the correlation is measured across test samples, Breiman's notion of tree correlation.)

**Number of trees** (cumulative average of one 200-tree forest):

| trees | 1 | 5 | 10 | 25 | 50 | 100 | 200 |
|---|---:|---:|---:|---:|---:|---:|---:|
| test R² | −0.352 | 0.326 | 0.399 | 0.469 | 0.476 | 0.494 | 0.497 |

**Feature importances** are spread out much more evenly than in the single tree:
`alcohol` 0.19, `volatile_acidity` 0.13, `sulphates` 0.13, `density` 0.09, and so on.
Feature sub-sampling gives secondary features a chance to be used.

## 10. Strengths and weaknesses

**Strengths:** strong accuracy out of the box with little tuning, robust to noise and outliers, no scaling needed,
built-in OOB validation and feature importances, and trees that can be trained in parallel.

**Weaknesses:** far less interpretable than one tree, large models that are slow to predict, no extrapolation, and
impurity-based importances biased towards continuous or high-cardinality features (permutation importance is more reliable).

## References

- Breiman, "Random Forests", *Machine Learning* 45, 2001.
- Breiman, "Bagging Predictors", *Machine Learning* 24, 1996.
- Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning*, 2nd ed., ch. 15.
