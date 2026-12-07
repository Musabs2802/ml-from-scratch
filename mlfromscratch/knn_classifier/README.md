# K-Nearest Neighbours (KNN) Classifier

> To classify a new point, find the **k most similar training points** and let them **vote**.
> The class with the most (optionally distance-weighted) votes wins.

| | |
|---|---|
| **Task** | Binary and multiclass classification |
| **Implementation** | [`model.py`](model.py): `KNNClassifier`, built on the shared neighbour engine [`../_neighbors.py`](../_neighbors.py) |
| **Demo** | [`demo.py`](demo.py): Wine (3 cultivars, effect of scaling) and Breast Cancer |
| **Run** | `python -m mlfromscratch.knn_classifier.demo` |

---

## 1. Intuition

"Tell me who your neighbours are and I'll tell you who you are." A wine whose chemistry resembles cultivar-1 wines is
probably a cultivar-1 wine. KNN makes no attempt to learn a formula. It stores the labelled examples and, for each new
point, looks at the closest ones.

Like the [KNN Regressor](../knn_regressor/), it is **lazy** (no training work), **instance-based** and
**non-parametric**. Distance metrics, the vectorised distance computation, the curse of dimensionality and the choice
of $k$ are covered in detail there. This page focuses on the classification side.

## 2. The model

With $N_k(\mathbf{x})$ the $k$ nearest training points and weights $w_i$ (1 for uniform, $1/d(\mathbf{x},\mathbf{x}_i)$ for distance weighting):

$$
\text{score}_c(\mathbf{x}) = \sum_{i \in N_k(\mathbf{x})} w_i\,\mathbb{1}[y_i = c],
\qquad
\hat{P}(y = c \mid \mathbf{x}) = \frac{\text{score}_c(\mathbf{x})}{\sum_{c'} \text{score}_{c'}(\mathbf{x})},
\qquad
\hat{y}(\mathbf{x}) = \arg\max_c\,\text{score}_c(\mathbf{x})
$$

With uniform weights this is a plain **majority vote**, and $\hat{P}$ is the share of the $k$ neighbours in each class.

**Ties.** When two classes receive the same score, the implementation picks the one listed first in `classes_`, as
scikit-learn does. An odd $k$ avoids ties in *binary* problems with uniform weights, but not with 3+ classes. The Wine
demo hits a real 15–15 tie at $k = 31$.

**Decision boundary.** With $k = 1$, the feature space is split into the **Voronoi cells** of the training points, and
each cell takes its point's label. Larger $k$ gives smoother boundaries.

**Theory.** As $n \to \infty$, the 1-NN error rate is at most twice the Bayes (optimal) error rate (Cover & Hart, 1967).
With $k \to \infty$ and $k/n \to 0$, KNN is consistent and its error converges to the Bayes rate.

## 3. Assumptions

| Assumption | Why it matters |
|------------|----------------|
| **Points of the same class lie close together** in feature space | This is the core locality assumption. |
| **Features are on comparable scales** | Distances are dominated by large-range features. In the Wine data, proline spans about 1,400 units and hue about 1, so unscaled KNN effectively uses proline alone. **Standardise or min-max scale.** |
| **All features are relevant** | Irrelevant features add noise to every distance. |
| **Low to moderate dimensionality** | Under the curse of dimensionality, nearest and farthest neighbours become almost equally far. |
| **Reasonably balanced classes**, or distance weighting | A big majority class tends to dominate the neighbourhood of every point. |

There are no distributional assumptions and no assumption that the boundary is linear.

## 4. Algorithm step by step

```
fit(X, y):      store X; encode labels as 0..K-1 (classes_)
predict_proba(x):
    1. distances d(x, x_i) to all training points
    2. indices of the k smallest (argpartition, then sort those k)
    3. weights w_i = 1 or 1/d_i   (exact match d=0 -> only exact matches vote)
    4. score_c = sum of w_i over neighbours of class c
    5. return score / sum(score)
predict(x) = classes_[argmax predict_proba(x)]
```

## 5. Worked example by hand

Training points in 2-D: class A at (1,1), (2,1), (1,2), and class B at (5,5), (6,5), (5,6), (3,3).
Query $\mathbf{x} = (2.5, 2.5)$. The Euclidean distances are:

| point | class | distance |
|---|---|---:|
| (3, 3) | B | $\sqrt{0.5^2+0.5^2} = 0.707$ |
| (2, 1) | A | $\sqrt{0.5^2+1.5^2} = 1.581$ |
| (1, 2) | A | 1.581 |
| (1, 1) | A | 2.121 |
| (5, 5) | B | 3.536 |
| (6, 5), (5, 6) | B | 4.301 |

| k | neighbours | uniform vote | prediction | distance-weighted vote | prediction |
|---|---|---|---|---|---|
| 1 | B | B 1/1 | **B** | B 100% | **B** |
| 3 | B, A, A | A 2/3, B 1/3 | **A** | A: $\frac{1}{1.581}+\frac{1}{1.581} = 1.265$; B: $\frac{1}{0.707} = 1.414$, so A 0.472 and B 0.528 | **B** |
| 5 | B, A, A, A, B | A 3/5, B 2/5 | **A** | A 0.506, B 0.494 | **A** |

The *same* query gets different answers depending on $k$ and the weighting, which is why both are tuned with
cross-validation. With $k=3$, the single very close B point outweighs two farther A points once votes are weighted by $1/d$.

## 6. Usage

```python
from mlfromscratch.knn_classifier import KNNClassifier
from mlfromscratch.preprocessing import StandardScaler

scaler = StandardScaler().fit(X_train)
knn = KNNClassifier(n_neighbors=7, weights="uniform", metric="euclidean")
knn.fit(scaler.transform(X_train), y_train)
knn.predict(scaler.transform(X_test))
knn.predict_proba(scaler.transform(X_test))       # vote shares, columns = knn.classes_
knn.kneighbors(scaler.transform(X_test[:1]))      # (distances, indices)
```

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `n_neighbors` | `5` | $k$ |
| `weights` | `"uniform"` | `"uniform"` (majority vote) or `"distance"` (1/d) |
| `metric` | `"euclidean"` | `"euclidean"`, `"manhattan"`, `"minkowski"` |
| `p` | `2` | Minkowski power |
| `batch_size` | `512` | query rows per distance batch |

## 7. Results on real data

### Wine: 3 cultivars (stratified 124 train / 54 test)

**Feature scaling is not optional** (k = 5):

| scaling | 5-fold CV acc | test acc |
|---|---:|---:|
| none (raw) | 0.661 | 0.778 |
| min-max to [0, 1] | **0.992** | **0.944** |
| standardise (z-score) | 0.968 | 0.926 |

Without scaling, distances are essentially the proline difference (range 1,402) and the other 12 features
(hue has a range of only 0.97) barely count. Scaling raises CV accuracy from 66% to 97–99%.

**Choosing k** (standardised, 5-fold CV):

| k | 1 | 3 | 5 | 7 | 9 | 15 | 21 | 31 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CV acc | 0.960 | 0.984 | 0.968 | 0.968 | 0.984 | 0.984 | 0.984 | **0.992** |
| train acc | 1.000 | 0.976 | 0.992 | 1.000 | 0.984 | 0.984 | 0.992 | 0.992 |

$k = 1$ memorises the training set (train accuracy 1.0) and generalises worst. Beyond that the curve is flat around
0.98, and CV picks $k = 31$ by a hair. With only 124 training wines, differences of one or two wines are noise; any
$k$ from 3 to 31 is a reasonable choice.

**Test accuracy with k = 31: 0.944** (cultivar 1: 18/18, cultivar 2: 18/21, cultivar 3: 15/15).
One of the errors is the exact tie mentioned above: the first test wine gets vote shares 0.48 / 0.48 / 0.03,
and the tie goes to cultivar 1 while the truth is cultivar 2.

### Breast Cancer (stratified 455 / 114, standardised)

With $k = 7$, all four combinations of {Euclidean, Manhattan} × {uniform, distance} give the same 5-fold CV accuracy
(0.956), so the choice does not matter on this data.

| Metric (test, k = 7) | Value |
|---|---:|
| Accuracy | **0.965** |
| Precision (M) | 0.975 |
| Recall (M) | 0.929 |

Confusion: B 71/72 correct, M 39/42 found (3 missed). This is on par with the random forest (0.965) and slightly
below logistic regression (0.974) on the same split.

Probabilities and predictions match scikit-learn's `KNeighborsClassifier` exactly (see `tests/`).

## 8. Strengths and weaknesses

**Strengths:** simple and intuitive, no training phase, naturally multiclass, arbitrarily complex decision boundaries,
predictions explained by real examples, and new labelled data can be added instantly.

**Weaknesses:** slow predictions on large datasets, the whole training set must be stored, very sensitive to scaling and
irrelevant features, degrades in high dimensions, coarse probabilities (multiples of $1/k$), and sensitive to class imbalance.

## References

- Cover & Hart, "Nearest neighbor pattern classification", *IEEE Trans. Information Theory* 13, 1967.
- Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning*, 2nd ed., §13.3.
