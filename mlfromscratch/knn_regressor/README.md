# K-Nearest Neighbours (KNN) Regressor

> To predict a value for a new point, find the **k most similar training points** and **average their targets**.

| | |
|---|---|
| **Task** | Regression |
| **Implementation** | [`model.py`](model.py): `KNNRegressor`, built on the shared neighbour engine [`../_neighbors.py`](../_neighbors.py) |
| **Demo** | [`demo.py`](demo.py): Auto MPG (same split as the linear regression demo) |
| **Run** | `python -m mlfromscratch.knn_regressor.demo` |

---

## 1. Intuition

"Similar inputs have similar outputs." To estimate the fuel economy of a car, look up the five most similar cars you
know, by weight, power, age and so on, and average their mpg.

KNN is a **lazy, instance-based, non-parametric** learner:

- **Lazy:** `fit` just stores the training data. All the work happens at prediction time.
- **Non-parametric:** there are no weights to learn. The "model" is the data itself, so model complexity grows with $n$.

## 2. The model

Let $N_k(\mathbf{x})$ be the indices of the $k$ training points closest to $\mathbf{x}$ under a distance $d$:

$$
\hat{y}(\mathbf{x}) = \frac{\sum_{i \in N_k(\mathbf{x})} w_i\, y_i}{\sum_{i \in N_k(\mathbf{x})} w_i},
\qquad
w_i = \begin{cases} 1 & \texttt{weights="uniform"} \text{ (plain mean)}\\[2pt] \dfrac{1}{d(\mathbf{x}, \mathbf{x}_i)} & \texttt{weights="distance"}\end{cases}
$$

With distance weighting, if $\mathbf{x}$ coincides exactly with a training point ($d = 0$), only the exact matches are used.

### Distance metrics

| metric | formula | notes |
|---|---|---|
| Euclidean ($L_2$) | $\sqrt{\sum_j (x_j - x'_j)^2}$ | default; straight-line distance |
| Manhattan ($L_1$) | $\sum_j \lvert x_j - x'_j\rvert$ | less sensitive to one large coordinate difference |
| Minkowski ($L_p$) | $\left(\sum_j \lvert x_j - x'_j\rvert^p\right)^{1/p}$ | $p=1$ Manhattan, $p=2$ Euclidean |

**Vectorised Euclidean distances.** For all query/training pairs at once, the code uses
$\lVert\mathbf{a}-\mathbf{b}\rVert^2 = \lVert\mathbf{a}\rVert^2 + \lVert\mathbf{b}\rVert^2 - 2\,\mathbf{a}^\top\mathbf{b}$,
which reduces to one matrix multiplication. Tiny negative values from rounding are clipped to 0. Queries are processed
in batches (`batch_size`) to bound memory. `np.argpartition` finds the $k$ smallest distances in $O(n)$ per query
without sorting all $n$.

## 3. Assumptions

| Assumption | Why it matters |
|------------|----------------|
| **Smoothness / locality:** nearby points have similar targets | This is the core assumption. KNN fails if the target changes erratically with the features. |
| **The distance metric reflects similarity** | Features must be on **comparable scales**, or a feature measured in thousands (weight in lb) swamps one measured in units (cylinders). **Standardise first.** Irrelevant features add noise to every distance, so do feature selection. |
| **Low to moderate dimensionality** | Under the **curse of dimensionality**, distances concentrate as $d$ grows: the nearest and farthest neighbours become almost equally far, so "nearest" loses meaning. The data needed to cover the space grows exponentially. |
| **Training data covers the query region** | KNN cannot extrapolate. Far from the data it predicts the average of distant points. |

There are no assumptions about linearity, distribution or functional form.

## 4. Choosing k: the bias-variance trade-off

- **$k = 1$:** each prediction copies one neighbour. Training error is 0 and variance is high, so it is sensitive to noise.
- **Large $k$:** predictions are smoothed over many points, which lowers variance and raises bias.
  At $k = n$ every prediction equals the global mean.
- Pick $k$ (and the weighting and metric) with **cross-validation**, as in the demo.

For uniform weights the effective number of parameters is about $n/k$ (Hastie et al., §2.3.2).

## 5. Algorithm step by step

```
fit(X, y):            store X, y                         # O(1) work
predict(x):
    1. compute d(x, x_i) for every training point i      # O(n d)
    2. take the k smallest distances (argpartition)       # O(n)
    3. weights w_i = 1 or 1/d_i
    4. return sum(w_i y_i) / sum(w_i)
```

Prediction costs $O(n\,d)$ per query with brute force. Tree structures such as KD-trees and ball trees speed this up in
low dimensions; brute force is used here for clarity.

## 6. Worked example by hand

Predict an apartment's **monthly energy use (kWh)** from floor area (m²) and building age (years).
(The features are left unscaled here to keep the arithmetic simple.)

| # | area (m²) | age (years) | energy (kWh) | distance to query (75, 8) |
|---|---:|---:|---:|---:|
| 1 | 50 | 10 | 150 | $\sqrt{25^2 + 2^2} = 25.08$ |
| 2 | 60 | 5 | 200 | $\sqrt{15^2 + 3^2} = 15.30$ |
| 3 | 80 | 20 | 210 | $\sqrt{5^2 + 12^2} = 13.00$ |
| 4 | 100 | 2 | 350 | $\sqrt{25^2 + 6^2} = 25.71$ |
| 5 | 120 | 15 | 330 | $\sqrt{45^2 + 7^2} = 45.54$ |

**Query:** 75 m², 8 years old, with $k = 3$. The nearest neighbours are #3 (13.00), #2 (15.30) and #1 (25.08).

- **Uniform:** $\hat{y} = (210 + 200 + 150)/3 = 186.7$ kWh
- **Distance-weighted:** $w = (1/13.00,\ 1/15.30,\ 1/25.08) = (0.0769,\ 0.0654,\ 0.0399)$, so
  $\hat{y} = \frac{0.0769\cdot210 + 0.0654\cdot200 + 0.0399\cdot150}{0.0769+0.0654+0.0399} = 193.3$ kWh.
  The closer apartments pull the estimate towards their higher values.

Note how area (range 70 m²) dominates age (range 18 years) in these raw distances. With standardised features, age
would count more. This is why scaling is a modelling decision for KNN.

## 7. Usage

```python
from mlfromscratch.knn_regressor import KNNRegressor
from mlfromscratch.preprocessing import StandardScaler

scaler = StandardScaler().fit(X_train)
knn = KNNRegressor(n_neighbors=5, weights="distance", metric="euclidean")
knn.fit(scaler.transform(X_train), y_train)
knn.predict(scaler.transform(X_test))
dist, idx = knn.kneighbors(scaler.transform(X_test[:1]))     # inspect the neighbours
```

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `n_neighbors` | `5` | $k$ |
| `weights` | `"uniform"` | `"uniform"` or `"distance"` (1/d) |
| `metric` | `"euclidean"` | `"euclidean"`, `"manhattan"`, `"minkowski"` |
| `p` | `2` | Minkowski power |
| `batch_size` | `512` | query rows per distance-matrix batch (memory control) |

## 8. Results on real data: Auto MPG

Same features (one-hot `origin`) and split as the linear regression demo: 313 train, 79 test.

**Scaling (k = 5):** raw features give test R² 0.770 and standardised features give 0.779. Weight spans 3,491 lb while
acceleration spans 16.8 s, so raw distances are essentially "difference in weight". Weight happens to be the most
predictive feature, so the loss is small here. On the Wine data the effect is dramatic
(see the [KNN Classifier](../knn_classifier/)).

**Choosing k by 5-fold CV** (standardised):

| k | 1 | 3 | **5** | 7 | 10 | 15 | 20 | 30 | 50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CV R², uniform | 0.782 | 0.838 | 0.836 | 0.830 | 0.823 | 0.806 | 0.791 | 0.766 | 0.719 |
| CV R², distance | 0.782 | 0.842 | **0.846** | 0.842 | 0.837 | 0.825 | 0.814 | 0.797 | 0.772 |

The table traces the bias-variance curve: $k=1$ is too noisy and large $k$ over-smooths.
Distance weighting is consistently a little better.

| Model (test set) | R² | RMSE (mpg) | MAE (mpg) |
|---|---:|---:|---:|
| Mean predictor | −0.088 | 8.29 | 7.00 |
| Linear regression | 0.778 | 3.74 | 2.72 |
| **KNN (k = 5, distance-weighted)** | **0.803** | **3.53** | **2.62** |

KNN beats linear regression here because the mpg-weight relationship is curved, and KNN adapts locally to that
curvature without any feature engineering.

**Explainability by example.** The *Ford Mustang II 2+2* (true 25.5 mpg) is predicted at 25.4 mpg from its neighbours:
Ford Fairmont (25.1), Capri II (25.0), Buick Skylark Limited (28.4), Plymouth Arrow GS (25.5) and Plymouth Sapporo (23.2).

Predictions match scikit-learn's `KNeighborsRegressor` exactly for both metrics and weightings (see `tests/`).

## 9. Strengths and weaknesses

**Strengths:** simple, no training time, naturally non-linear, few hyperparameters, predictions explained by
concrete similar examples, and new data can be added without retraining.

**Weaknesses:** slow and memory-heavy at prediction time ($O(nd)$ per query), must store all the data, very sensitive
to feature scaling and irrelevant features, suffers from the curse of dimensionality, and cannot extrapolate.

## References

- Cover & Hart, "Nearest neighbor pattern classification", *IEEE Trans. Information Theory* 13, 1967.
- Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning*, 2nd ed., §2.3 and §13.3.
