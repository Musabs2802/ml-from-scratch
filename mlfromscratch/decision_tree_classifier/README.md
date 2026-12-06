# Decision Tree Classifier

> Classify a sample by walking down a tree of **yes/no questions about its features** until you reach a leaf.
> The leaf predicts its **majority class**, and its class proportions serve as probabilities.

| | |
|---|---|
| **Task** | Binary and multiclass classification |
| **Implementation** | [`model.py`](model.py): `DecisionTreeClassifier`, built on the shared CART engine [`../_tree.py`](../_tree.py) |
| **Demo** | [`demo.py`](demo.py): Iris (3 species) and Breast Cancer (malignant vs benign) |
| **Run** | `python -m mlfromscratch.decision_tree_classifier.demo` |

---

## 1. Intuition

The tree plays "20 questions" with the data. At each step it asks the question that best **separates the classes**,
so the groups it creates are as *pure* as possible: ideally each contains only one class.
Questions are always of the form $x_j \le t$, so the decision regions are axis-aligned rectangles.

It is the same greedy **CART** procedure as the [Decision Tree Regressor](../decision_tree_regressor/).
Only two things change:

| | Regressor | Classifier |
|---|---|---|
| Impurity of a node | variance of $y$ | **Gini impurity** or **entropy** of the class distribution |
| Leaf prediction | mean of $y$ | **majority class** (and class proportions) |

## 2. The model

Let $p_{mk}$ be the proportion of class $k$ among the training samples in leaf $R_m$. Then

$$
\hat{P}(y = k \mid \mathbf{x} \in R_m) = p_{mk} = \frac{1}{|R_m|}\sum_{i:\,\mathbf{x}_i \in R_m}\mathbb{1}[y_i = k],
\qquad
\hat{y}(\mathbf{x}) = \arg\max_k\,p_{mk}
$$

## 3. Assumptions

Like the regressor, the classifier is non-parametric and assumption-light:

- **No distributional assumptions** and **no feature scaling** needed, because only the order of feature values matters.
- **Class boundaries are well approximated by axis-aligned splits.** Diagonal boundaries need many splits and look like staircases.
- **i.i.d. samples**, and a training class balance representative of the data the model will see.
  Trees favour the majority class when the data is imbalanced.
- **Enough samples per leaf** for leaf proportions to be meaningful probabilities.
  A leaf with one sample claims 100% certainty.

## 4. Impurity measures

For a node with class proportions $p_1, \dots, p_K$:

**Gini impurity** is the probability of misclassifying a random sample if it is labelled randomly according to the node's distribution:

$$
G = \sum_{k=1}^{K} p_k (1 - p_k) = 1 - \sum_{k=1}^{K} p_k^2
$$

**Entropy** is the average number of bits needed to encode the class of a sample:

$$
H = -\sum_{k=1}^{K} p_k \log_2 p_k \qquad (0\log 0 := 0)
$$

| Node | Gini | Entropy |
|---|---:|---:|
| pure, $[1, 0]$ | 0 | 0 |
| 50/50, $[0.5, 0.5]$ | 0.5 (maximum for 2 classes) | 1 bit (maximum for 2 classes) |
| $[0.75, 0.25]$ | 0.375 | 0.811 |
| uniform over $K$ classes | $1 - 1/K$ | $\log_2 K$ |

Both are concave and reach their maximum when the classes are perfectly mixed. They usually pick the same splits.
Gini is slightly cheaper because it needs no logarithm. Misclassification error, $1 - \max_k p_k$, is a poor
criterion for growing trees: it is not strictly concave, so it often fails to reward splits that make nodes purer.

**Split quality.** As for regression, minimise the weighted impurity of the children, or equivalently maximise the decrease:

$$
\Delta I = I(S) - \left[\frac{n_L}{n_S} I(S_L) + \frac{n_R}{n_S} I(S_R)\right]
$$

With entropy, $\Delta I$ is the **information gain**.

**Fast computation.** After sorting by a feature, a cumulative sum of one-hot labels gives the class counts on the left
of every cut. The right counts are the total minus the left counts. Gini or entropy for all $n-1$ cuts then takes a
single vectorised expression (`_children_impurity` in [`model.py`](model.py)).

## 5. Algorithm step by step

1. Encode the labels as $0..K-1$ (`classes_`).
2. `grow(S, depth)`:
   1. Store the class proportions $p_k$ of $S$ as the node value.
   2. Stop if the node is pure, $|S| <$ `min_samples_split`, or `depth == max_depth`.
   3. For each candidate feature, sort, score every valid cut by weighted child impurity, and keep the best.
   4. Stop if no valid cut exists or the weighted decrease is below `min_impurity_decrease`.
   5. Otherwise split with $x_{j^*} \le t^*$ going left, and recurse on both sides.
3. **Predict:** route the sample to a leaf and return $\arg\max_k p_k$. `predict_proba` returns $p_k$.
4. **Feature importance:** sum $n_S\,\Delta I$ per feature over all its splits, then normalise.

## 6. Worked example by hand

One feature, 8 samples: $x = [1, \dots, 8]$, classes $y = $ `A A A B A B B B`.
Root: $p = (0.5, 0.5)$, so Gini $= 1 - 0.5^2 - 0.5^2 = 0.5$ and entropy $= 1$ bit.

| threshold | left | Gini(L) | right | Gini(R) | weighted Gini | Gini decrease | information gain |
|---:|---|---:|---|---:|---:|---:|---:|
| 1.5 | A | 0 | AABABBB | 0.490 | 0.429 | 0.071 | 0.138 |
| 2.5 | AA | 0 | ABABBB | 0.444 | 0.333 | 0.167 | 0.311 |
| **3.5** | AAA | 0 | BABBB | 0.320 | **0.200** | **0.300** | **0.549** |
| 4.5 | AAAB | 0.375 | ABBB | 0.375 | 0.375 | 0.125 | 0.189 |
| 5.5 | AAABA | 0.320 | BBB | 0 | 0.200 | 0.300 | 0.549 |
| 6.5 | AAABAB | 0.444 | BB | 0 | 0.333 | 0.167 | 0.311 |
| 7.5 | AAABABB | 0.490 | B | 0 | 0.429 | 0.071 | 0.138 |

For example, at threshold 3.5 the right side `BABBB` has $p = (0.2, 0.8)$, so
Gini $= 1 - 0.04 - 0.64 = 0.32$ and the weighted Gini is $\frac{3}{8}\cdot 0 + \frac{5}{8}\cdot 0.32 = 0.20$.

Thresholds 3.5 and 5.5 **tie** (the data is symmetric). The implementation keeps the first one it finds,
because a later split must be *strictly* better. Gini and entropy agree on the ranking here. Growing to purity gives:

```
|--- x <= 3.500
|   |--- class: A  (proba [1.00, 0.00])  [n=3]
|--- x >  3.500
|   |--- x <= 5.500
|   |   |--- x <= 4.500
|   |   |   |--- class: B  (proba [0.00, 1.00])  [n=1]
|   |   |--- x >  4.500
|   |   |   |--- class: A  (proba [1.00, 0.00])  [n=1]
|   |--- x >  5.500
|   |   |--- class: B  (proba [0.00, 1.00])  [n=3]
```

The two single-sample leaves for $x=4$ and $x=5$ are exactly the kind of noise-fitting that
`min_samples_leaf` and `max_depth` prevent.

## 7. Usage

```python
from mlfromscratch.decision_tree_classifier import DecisionTreeClassifier

clf = DecisionTreeClassifier(criterion="gini", max_depth=3, min_samples_leaf=5)
clf.fit(X_train, y_train)                    # any label type, no scaling needed
clf.predict(X_test)
clf.predict_proba(X_test)                    # leaf class proportions, columns = clf.classes_
clf.score(X_test, y_test)                    # accuracy
print(clf.export_text(feature_names))
clf.feature_importances_
```

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `criterion` | `"gini"` | `"gini"` or `"entropy"` |
| `max_depth` | `None` | maximum depth |
| `min_samples_split` | `2` | minimum samples to split a node |
| `min_samples_leaf` | `1` | minimum samples per leaf |
| `max_features` | `None` | features tried per split (`"sqrt"` is used by random forests) |
| `min_impurity_decrease` | `0.0` | minimum weighted impurity decrease |
| `random_state` | `None` | seed for feature sub-sampling |

## 8. Results on real data

### Iris (stratified 105 train / 45 test)

| max_depth | min_samples_leaf | leaves | train acc | 5-fold CV acc | test acc |
|---:|---:|---:|---:|---:|---:|
| 2 | 1 | 3 | 0.971 | 0.971 | 0.911 |
| 3 | 1 | 5 | 0.981 | 0.943 | 0.889 |
| 3 | **5** | 5 | 0.971 | **0.971** | **0.911** |
| None | 1 | 6 | 1.000 | 0.943 | 0.867 |
| None | 5 | 5 | 0.971 | 0.971 | 0.911 |

Without a minimum leaf size, the depth-3 tree spends a split isolating **one** training flower
(`sepal_length <= 4.95`, n=1). That split raises training accuracy and lowers test accuracy. `min_samples_leaf=5`
removes it. The final tree is almost entirely about petals (`petal_length` importance 0.98):

```
|--- petal_length <= 2.45                -> setosa       [n=35]
|--- petal_length >  2.45
|   |--- petal_length <= 4.85
|   |   |--- sepal_length <= 5.55        -> versicolor   (0.88) [n=8]
|   |   |--- sepal_length >  5.55        -> versicolor   (1.00) [n=26]
|   |--- petal_length >  4.85
|   |   |--- petal_width <= 1.75         -> virginica    (0.60) [n=5]
|   |   |--- petal_width >  1.75         -> virginica    (1.00) [n=31]
```

Test confusion: setosa 15/15, versicolor 13/15, virginica 13/15. Gini and entropy produce the same tree here.

### Breast Cancer (stratified 455 train / 114 test)

| max_depth | leaves | train acc | 5-fold CV acc |
|---:|---:|---:|---:|
| 1 | 2 | 0.925 | 0.895 |
| **2** | 4 | 0.965 | **0.939** |
| 3 | 7 | 0.971 | 0.919 |
| 5 | 14 | 0.996 | 0.934 |
| None | 16 | 1.000 | 0.928 |

The final depth-2 tree reaches **test accuracy 0.939**, precision 0.927, recall 0.905 and F1 0.916 for malignant
(B: 69 correct, 3 false alarms; M: 38 found, 4 missed). `concave_points_worst` alone carries 82% of the importance.
The tree is less accurate than logistic regression (0.974) on this smooth, nearly linear problem, but it is a set of
rules a clinician can read. The random forest combines the two strengths.

Depth-limited trees produce **identical probabilities to scikit-learn's `DecisionTreeClassifier`** for both criteria (see `tests/`).

## 9. Strengths and weaknesses

**Strengths:** human-readable rules, no preprocessing, handles multiclass natively, captures interactions,
fast to train and predict.

**Weaknesses:** high variance, overfits without pruning, axis-aligned boundaries only, biased towards features with
many possible split points, and poorly calibrated probabilities in small leaves.

## References

- Breiman, Friedman, Olshen & Stone, *Classification and Regression Trees*, 1984.
- Quinlan, "Induction of Decision Trees" (ID3, information gain), *Machine Learning* 1, 1986.
- Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning*, 2nd ed., §9.2.
