# Logistic Regression

> A linear model for **classification**. It passes a weighted sum of the features through the
> **sigmoid** (two classes) or **softmax** (many classes) to output a probability for each class.

| | |
|---|---|
| **Task** | Binary and multiclass classification |
| **Implementation** | [`model.py`](model.py): `LogisticRegression`, `sigmoid`, `softmax` |
| **Demo** | [`demo.py`](demo.py): Breast Cancer (binary) and Iris (3 classes) |
| **Run** | `python -m mlfromscratch.logistic_regression.demo` |

---

## 1. Intuition

Linear regression outputs any real number, but a probability must lie in $[0, 1]$. Logistic regression keeps the
linear score $z = \mathbf{w}^\top\mathbf{x} + b$ and squashes it with the S-shaped **sigmoid**:

$$
\sigma(z) = \frac{1}{1 + e^{-z}}, \qquad \sigma(z) \in (0, 1), \quad \sigma(0) = 0.5
$$

The score $z$ is the **log-odds** (logit) of the positive class:

$$
z = \log\frac{P(y=1\mid\mathbf{x})}{1 - P(y=1\mid\mathbf{x})} = \mathbf{w}^\top\mathbf{x} + b
$$

So each weight has a clean interpretation: **increasing $x_j$ by one unit multiplies the odds by $e^{w_j}$**.
The decision boundary $\{\mathbf{x} : \mathbf{w}^\top\mathbf{x} + b = 0\}$ is a straight line or hyperplane,
so logistic regression is a *linear classifier*.

## 2. The model

**Binary** ($y \in \{0, 1\}$):

$$
P(y = 1 \mid \mathbf{x}) = \hat{p} = \sigma(\mathbf{w}^\top\mathbf{x} + b), \qquad
\hat{y} = \begin{cases}1 & \hat{p} \ge \text{threshold (default 0.5)}\\ 0 & \text{otherwise}\end{cases}
$$

**Multiclass / softmax regression** ($y \in \{1, \dots, K\}$): one weight vector per class, giving scores
$z_k = \mathbf{w}_k^\top\mathbf{x} + b_k$, turned into probabilities that sum to 1:

$$
P(y = k \mid \mathbf{x}) = \operatorname{softmax}(\mathbf{z})_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}, \qquad
\hat{y} = \arg\max_k P(y=k\mid\mathbf{x})
$$

With $K=2$, softmax reduces to the sigmoid of $z_1 - z_0$.

## 3. Assumptions

| Assumption | Notes |
|------------|-------|
| **Linear log-odds** | The log-odds are a linear function of the features. Curved boundaries need feature engineering such as interactions, polynomials or splines. |
| **Independent observations** | No repeated measures or clustered samples without accounting for them. |
| **Little multicollinearity** | Correlated features make individual weights unstable and hard to interpret. Predictions are less affected. L2 regularisation helps. |
| **No perfect separation**, or use regularisation | If a hyperplane separates the classes perfectly, the unregularised weights grow to infinity, because a steeper sigmoid always lowers the loss. Use `alpha > 0`. |
| **Enough data per feature** | A common rule of thumb is ≥ 10 events of the rarer class per feature. |

Unlike linear regression, logistic regression does **not** assume normally distributed errors or constant
variance: the target follows a Bernoulli (or categorical) distribution.

## 4. Cost function: cross-entropy (negative log-likelihood)

Each sample's label is a Bernoulli trial with success probability $\hat{p}_i$. The likelihood of the data is
$\prod_i \hat{p}_i^{y_i}(1-\hat{p}_i)^{1-y_i}$. Maximising it is the same as minimising the average negative
log-likelihood, the **binary cross-entropy**:

$$
J(\mathbf{w}, b) = -\frac{1}{n}\sum_{i=1}^{n}\Big[y_i\log\hat{p}_i + (1-y_i)\log(1-\hat{p}_i)\Big] + \frac{\alpha}{2}\lVert\mathbf{w}\rVert^2
$$

For $K$ classes with one-hot targets $Y_{ik}$ (**categorical cross-entropy**):

$$
J(W, \mathbf{b}) = -\frac{1}{n}\sum_{i=1}^{n}\sum_{k=1}^{K} Y_{ik}\log P_{ik} + \frac{\alpha}{2}\lVert W\rVert_F^2
$$

Why not squared error? Combined with the sigmoid, MSE gives a non-convex loss with flat regions.
Cross-entropy is **convex**, so gradient descent reaches the global minimum, and it punishes confident wrong
predictions heavily.

## 5. The gradient

The derivative of the sigmoid is $\sigma'(z) = \sigma(z)(1-\sigma(z))$. Apply the chain rule to one sample:

$$
\frac{\partial}{\partial z}\Big[-y\log\sigma(z) - (1-y)\log(1-\sigma(z))\Big]
= -y(1-\sigma(z)) + (1-y)\sigma(z) = \sigma(z) - y = \hat{p} - y
$$

So the gradient has the same "error × input" form as linear regression:

$$
\frac{\partial J}{\partial\mathbf{w}} = \frac{1}{n}X^\top(\hat{\mathbf{p}} - \mathbf{y}) + \alpha\mathbf{w},
\qquad
\frac{\partial J}{\partial b} = \frac{1}{n}\sum_i(\hat{p}_i - y_i)
$$

Softmax gives the same result in matrix form: $\nabla_W J = \frac{1}{n}X^\top(P - Y) + \alpha W$.

There is **no closed-form solution**, so we iterate gradient descent:
$\mathbf{w} \leftarrow \mathbf{w} - \eta\,\nabla_\mathbf{w}J$, $b \leftarrow b - \eta\,\partial J/\partial b$.

## 6. Algorithm step by step

1. Map the labels to indices $0..K-1$ (`classes_`). Standardise the features.
2. Initialise $\mathbf{w} = \mathbf{0}, b = 0$. Every probability then starts at $1/K$, and the loss at $\log K$
   ($0.693$ for 2 classes, $1.099$ for 3).
3. Repeat until $\lVert\nabla J\rVert <$ `tol` or `n_iters` is reached:
   1. scores $z = X\mathbf{w} + b$
   2. probabilities $\hat{p} = \sigma(z)$ (or $P = \operatorname{softmax}(Z)$)
   3. error $\hat{p} - y$
   4. gradient $\frac{1}{n}X^\top(\hat{p}-y) + \alpha\mathbf{w}$ and the mean error
   5. update $\mathbf{w}$ and $b$
4. Predict: compute the probabilities, then threshold them (binary) or take the arg-max (multiclass).

**Numerical stability.** The code never evaluates $e^{-z}$ for large negative $z$. It uses
$\frac{e^{z}}{1+e^{z}}$ there instead, and subtracts the row maximum before softmax.
Probabilities are clipped to $[10^{-15}, 1-10^{-15}]$ inside the log.

## 7. Worked example by hand

Hours studied $x = [1, 2, 3, 4, 5]$, exam passed $y = [0, 0, 1, 0, 1]$, learning rate $\eta = 0.5$.

**Iteration 1** (start at $w = b = 0$):

| | |
|---|---|
| scores | $z = [0,0,0,0,0]$ |
| probabilities | $\hat{p} = \sigma(0) = [0.5, 0.5, 0.5, 0.5, 0.5]$ |
| loss | $J = -\log 0.5 = 0.6931$ |
| error | $\hat{p} - y = [0.5, 0.5, -0.5, 0.5, -0.5]$ |
| $\partial J/\partial w$ | $\frac{1}{5}(0.5\cdot1 + 0.5\cdot2 - 0.5\cdot3 + 0.5\cdot4 - 0.5\cdot5) = \frac{-0.5}{5} = -0.1$ |
| $\partial J/\partial b$ | $\frac{1}{5}(0.5+0.5-0.5+0.5-0.5) = 0.1$ |
| update | $w = 0 - 0.5(-0.1) = 0.05$, $b = 0 - 0.5(0.1) = -0.05$ |

**Iteration 2**: $\hat{p} = \sigma(0.05x - 0.05) = [0.500, 0.513, 0.525, 0.537, 0.550]$ and the loss drops to $0.6850$.

**Converged** (about 10⁴ iterations): $w = 1.090$, $b = -3.894$, final loss $0.484$.

- Predicted pass probabilities: $[0.057, 0.153, 0.349, 0.615, 0.826]$
- Decision boundary: $\hat{p}=0.5 \iff z = 0 \iff x = 3.894/1.090 \approx 3.57$ hours
- Odds ratio: each extra hour multiplies the odds of passing by $e^{1.090} \approx 2.97$

## 8. Usage

```python
from mlfromscratch.logistic_regression import LogisticRegression
from mlfromscratch.preprocessing import StandardScaler

scaler = StandardScaler().fit(X_train)
clf = LogisticRegression(learning_rate=0.1, n_iters=5000, alpha=0.01)
clf.fit(scaler.transform(X_train), y_train)       # labels can be strings, e.g. "M"/"B"

clf.predict_proba(scaler.transform(X_test))       # columns follow clf.classes_
clf.predict(scaler.transform(X_test))
clf.coef_, clf.intercept_, clf.loss_history_
```

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `learning_rate` | `0.1` | gradient-descent step size $\eta$ |
| `n_iters` | `1000` | maximum iterations |
| `alpha` | `0.0` | L2 penalty $\frac{\alpha}{2}\lVert\mathbf{w}\rVert^2$; equivalent to scikit-learn's `C = 1/(n·alpha)` |
| `fit_intercept` | `True` | learn the bias |
| `tol` | `1e-6` | stop when the gradient norm is below this |
| `threshold` | `0.5` | positive-class probability cut-off (binary only) |

## 9. Results on real data

### Breast Cancer Wisconsin: malignant (M) vs benign (B)
Stratified 80/20 split (455 train / 114 test), standardised features, `alpha=0.01`, 5,000 iterations.

| Metric (test) | Value |
|---|---:|
| Accuracy | **0.974** |
| Precision (M) | 0.976 |
| Recall (M) | 0.952 |
| F1 (M) | 0.964 |
| Log loss | 0.106 |

Confusion matrix (rows = truth): B → 71 correct, 1 wrongly flagged as M. M → 40 found, **2 missed**.

**Threshold choice matters.** In a screening setting a missed malignancy costs far more than a false alarm,
so you can lower the threshold:

| Threshold | Precision | Recall | Missed malignant |
|---:|---:|---:|---:|
| 0.05 | 0.774 | 0.976 | 1 |
| 0.30 | 0.930 | 0.952 | 2 |
| 0.50 | 0.976 | 0.952 | 2 |
| 0.90 | 1.000 | 0.857 | 6 |

Largest standardised weights: `texture_worst` (odds × 2.13 per +1 std), `radius_worst` (× 1.92),
`concave_points_worst` (× 1.86). Larger, more irregular nuclei raise the malignancy odds.

### Iris: 3 species with softmax
Stratified 70/30 split (105 / 45). **Test accuracy 1.000**: all 45 flowers are classified correctly, and the
cross-entropy falls from $\log 3 = 1.099$ to $0.066$. A typical setosa gets $P = 0.994 / 0.006 / 0.000$.

Gradient descent with $\alpha>0$ reaches the same probabilities as scikit-learn's L-BFGS solver to $10^{-4}$
(see `tests/test_logistic_regression.py`).

## 10. Strengths and weaknesses

**Strengths:** well-calibrated probabilities, interpretable odds ratios, fast, a convex loss with no local minima,
and a strong baseline for classification.

**Weaknesses:** linear decision boundaries only, sensitivity to feature scaling and outliers during optimisation,
and weights that blow up under perfect separation unless regularised.

## References

- Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning*, 2nd ed., §4.4.
- Bishop, *Pattern Recognition and Machine Learning*, §4.3.
