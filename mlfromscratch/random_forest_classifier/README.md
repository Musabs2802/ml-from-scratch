# Random Forest Classifier

> An ensemble of decision trees, each grown on a **bootstrap sample** with **random feature subsets at every split**.
> The forest **averages the trees' class probabilities** and predicts the most probable class.

| | |
|---|---|
| **Task** | Binary and multiclass classification |
| **Implementation** | [`model.py`](model.py): `RandomForestClassifier`, built on [`../_forest.py`](../_forest.py) and the [Decision Tree Classifier](../decision_tree_classifier/) |
| **Demo** | [`demo.py`](demo.py): Breast Cancer (binary) and Wine (3 cultivars) |
| **Run** | `python -m mlfromscratch.random_forest_classifier.demo` (about 15 s) |

---

## 1. Intuition

A single deep classification tree memorises its training data, so it has high variance and gives overconfident 0/1
probabilities. A random forest trains hundreds of such trees, deliberately making each one **different**, and lets
them vote. Their individual mistakes partly cancel, while the signal they share adds up.

The two sources of randomness are the same as in the
[Random Forest Regressor](../random_forest_regressor/), which also contains the bias-variance derivation:

1. **Bagging:** each tree sees $n$ rows sampled *with replacement*, leaving about 36.8% of rows out-of-bag.
2. **Random feature subsets:** each split considers only `max_features` random features.
   The default is $\sqrt{p}$ for classification, which **decorrelates** the trees.

## 2. The model: soft voting

Each tree $T_b$ returns class proportions $\hat{p}_{b,k}(\mathbf{x})$ from the leaf $\mathbf{x}$ lands in. The forest averages them:

$$
\hat{P}_{\text{RF}}(y = k \mid \mathbf{x}) = \frac{1}{B}\sum_{b=1}^{B}\hat{p}_{b,k}(\mathbf{x}),
\qquad
\hat{y}(\mathbf{x}) = \arg\max_k\,\hat{P}_{\text{RF}}(y=k\mid\mathbf{x})
$$

This is **soft voting**, which is what scikit-learn does. **Hard voting** (each tree casts one vote for its arg-max
class, and the majority wins) was Breiman's original formulation. With fully grown trees the leaves are usually
pure, so the two give nearly the same answer, but soft voting also produces smoother, better-calibrated probabilities.

## 3. Assumptions

- **No distributional assumptions and no scaling.** The forest inherits these properties from its trees.
- **i.i.d. samples**, needed for bootstrap and OOB estimates to be valid.
- **Reasonable class balance**, or class weighting or resampling. Majority classes dominate the leaves of every tree.
- **`max_features` large enough** for informative features to show up in a split's random subset.
- **Trees that are diverse but individually better than chance.** Breiman showed that the generalisation error is
  bounded by $\bar{\rho}\,(1 - s^2)/s^2$, where $s$ is the *strength* (average margin) of the trees and
  $\bar{\rho}$ their mean correlation. Good forests have strong yet uncorrelated trees.

## 4. Algorithm step by step

```
fit(X, y):
    encode labels as 0..K-1   (classes_)
    for b = 1 .. B:
        idx_b  = n row indices drawn with replacement
        tree_b = DecisionTreeClassifier(criterion, max_features="sqrt", max_depth=None, seed_b)
        tree_b.fit(X[idx_b], y[idx_b])
        if oob_score: accumulate tree_b.predict_proba on rows NOT in idx_b
    feature_importances_ = mean of the trees' Gini importances
    oob_score_ = accuracy of arg-max of the averaged OOB probabilities

predict_proba(x) = mean over trees of tree_b.predict_proba(x)    # K columns
predict(x)       = classes_[argmax predict_proba(x)]
```

**Implementation detail:** a bootstrap sample can miss a rare class entirely. That tree then knows only, say,
2 of 3 classes, and its `predict_proba` has 2 columns. `_tree_output` scatters each tree's columns into the forest's
$K$ columns, giving missing classes probability 0 so the average stays correct.

## 5. Worked example by hand

**Voting.** Three trees give these probabilities for (class A, class B) at a point $\mathbf{x}$:

| tree | P(A) | P(B) | tree's vote |
|---|---:|---:|---|
| 1 | 0.90 | 0.10 | A |
| 2 | 0.40 | 0.60 | B |
| 3 | 0.45 | 0.55 | B |
| **average** | **0.583** | **0.417** | |

- **Soft voting:** $P(A) = (0.90 + 0.40 + 0.45)/3 = 0.583$, so the forest predicts **A**.
- **Hard voting:** 2 votes for B against 1 for A, so it would predict **B**.

Tree 1 is very confident and trees 2 and 3 are barely on the B side. Soft voting takes that confidence into account.

**Out-of-bag.** With $n = 455$ training rows, $P(\text{a row is not drawn}) = (1 - 1/455)^{455} \approx 0.367$.
In a 200-tree forest each row is therefore OOB for about 73 trees, enough for a reliable OOB vote.

**Feature subsets.** The Breast Cancer data has $p = 30$ features, so `max_features="sqrt"` lets each split choose
among $\lfloor\sqrt{30}\rfloor = 5$ random features. The dominant feature (`concave_points_worst`) is therefore
unavailable at about $1 - 5/30 \approx 83\%$ of splits, and other features get used.

## 6. Usage

```python
from mlfromscratch.random_forest_classifier import RandomForestClassifier

rf = RandomForestClassifier(n_estimators=200, max_features="sqrt", oob_score=True, random_state=0)
rf.fit(X_train, y_train)
rf.predict(X_test)
rf.predict_proba(X_test)          # averaged probabilities, columns = rf.classes_
rf.oob_score_                     # out-of-bag accuracy
rf.feature_importances_
```

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `n_estimators` | `100` | number of trees |
| `criterion` | `"gini"` | `"gini"` or `"entropy"` for each tree |
| `max_features` | `"sqrt"` | features per split: int, float, `"sqrt"`, `"log2"`, `None` (= bagging) |
| `max_depth`, `min_samples_split`, `min_samples_leaf` | `None`, `2`, `1` | tree size controls |
| `bootstrap`, `max_samples` | `True`, `None` | bootstrap sampling and its size |
| `oob_score` | `False` | compute `oob_score_` and `oob_decision_function_` |
| `random_state` | `None` | seed |

## 7. Results on real data

### Breast Cancer: malignant vs benign
Same stratified split as the other classifier demos (455 train / 114 test), 200 trees.

| Model | Test acc | Recall (M) | F1 (M) | Log loss | OOB acc |
|---|---:|---:|---:|---:|---:|
| Single full-depth tree | 0.939 | 0.952 | 0.920 | 2.121 | n/a |
| Bagging (`max_features=None`) | 0.965 | 0.952 | 0.952 | 0.414 | 0.952 |
| **Random forest (`"sqrt"`, 5 features/split)** | **0.965** | **0.952** | **0.952** | **0.146** | **0.958** |
| *Logistic regression (for reference)* | *0.974* | *0.952* | *0.964* | *0.106* | n/a |

- The **log loss** column shows the biggest gain. One deep tree outputs 0/1 probabilities, and a confident mistake
  costs $-\log(10^{-15}) \approx 34.5$ nats. Averaging 200 trees gives graded probabilities, and the log loss falls
  from 2.12 to 0.15.
- Random forest confusion matrix: B 70/72, M 40/42 (2 false alarms, 2 missed).
- **`max_features`** (200 trees): 1 feature/split gives 0.956 test accuracy, 2 gives 0.974, 5 (`sqrt`) gives 0.965,
  15 gives 0.965, and 30 (bagging) gives 0.965. Results are fairly flat over a wide range. OOB accuracy is lowest for
  pure bagging (0.952), where the trees are most correlated.
- Importances are spread over the tumour-size and concavity family: `concave_points_worst` 0.145, `perimeter_worst` 0.127,
  `concave_points_mean` 0.108, `area_worst` 0.098. The single tree put 82% of its weight on one feature.

### Wine: 3 cultivars (stratified 124 train / 54 test)

| Model | Test accuracy |
|---|---:|
| Single full-depth tree | 0.833 |
| **Random forest (200 trees)** | **0.944** |

The OOB accuracy is 1.000. With only 124 training rows, a single estimate is noisy, so read OOB and test results
together. Cultivars 1 and 3 are classified perfectly, and 3 of 21 cultivar-2 wines are confused.

The forest's test accuracy is within 0.05 of scikit-learn's `RandomForestClassifier` on synthetic data
(`tests/`). The random number streams differ, so the trees differ.

## 8. Strengths and weaknesses

**Strengths:** among the best "default" classifiers for tabular data, little tuning, robust to noise, outliers and
irrelevant features, no scaling needed, natively multiclass, better probabilities than a single tree, and OOB validation for free.

**Weaknesses:** a black box compared with one tree, memory- and time-hungry with many deep trees,
impurity importances biased towards high-cardinality features, and weaker than gradient boosting on many benchmarks.

## References

- Breiman, "Random Forests", *Machine Learning* 45, 2001.
- Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning*, 2nd ed., ch. 15.
- Louppe, *Understanding Random Forests: From Theory to Practice*, PhD thesis, 2014.
