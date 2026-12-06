# Linear Regression

> Predict a continuous number as a **weighted sum of the input features plus a constant**.

| | |
|---|---|
| **Task** | Regression |
| **Implementation** | [`model.py`](model.py): `LinearRegression` |
| **Demo** | [`demo.py`](demo.py): Auto MPG dataset (predict fuel economy) |
| **Run** | `python -m mlfromscratch.linear_regression.demo` |

---

## 1. Intuition

Linear regression draws the straight line (with one feature), plane (two features) or hyperplane
(many features) that passes **as close as possible to all the training points**.
"As close as possible" means it minimises the **sum of squared vertical distances** (residuals)
between the points and the line. That is why the method is also called
**Ordinary Least Squares (OLS)**.

Each learned weight has a direct meaning: *"holding every other feature fixed, a one-unit increase
in feature j changes the prediction by w_j."*

## 2. The model

For one sample with features $x_1, \dots, x_p$:

$$
\hat{y} = b + w_1 x_1 + w_2 x_2 + \dots + w_p x_p = b + \mathbf{w}^\top \mathbf{x}
$$

For all $n$ samples at once, with $X \in \mathbb{R}^{n \times p}$:

$$
\hat{\mathbf{y}} = X\mathbf{w} + b
$$

A common trick is to add a column of ones to $X$, so the bias becomes weight $w_0$ and
$\hat{\mathbf{y}} = X\mathbf{w}$.

## 3. Assumptions

OLS always returns *a* line. These assumptions decide whether that line, and especially the
standard errors and confidence intervals, can be trusted:

| # | Assumption | What it means | How to check / what breaks |
|---|------------|---------------|----------------------------|
| 1 | **Linearity** | $E[y \mid \mathbf{x}]$ is a linear function of the features | Residuals vs. predictions should show no curve. If violated, predictions are biased; add polynomial terms or transform features. |
| 2 | **Independence** | Errors of different samples are independent | Matters for time series and grouped data, where errors are often autocorrelated. |
| 3 | **Homoscedasticity** | Errors have constant variance $\sigma^2$ | A residual "funnel" shape means heteroscedasticity. Coefficients stay unbiased but standard errors are wrong. |
| 4 | **Normality of errors** | $\varepsilon \sim \mathcal{N}(0, \sigma^2)$ | Only needed for exact t-tests and intervals on small samples. Not needed for good predictions. |
| 5 | **No perfect multicollinearity** | No feature is an exact linear combination of others | Otherwise $X^\top X$ is singular and the weights are not unique. Strong (imperfect) collinearity makes weights unstable; ridge regularisation helps. |
| 6 | **Exogeneity** | $E[\varepsilon \mid X] = 0$: no omitted variable correlated with the features | Otherwise coefficients are biased and cannot be read causally. |

Under assumptions 1, 2, 3, 5 and 6, the **Gauss–Markov theorem** says OLS is the
*Best Linear Unbiased Estimator* (BLUE): it has the lowest variance among all linear unbiased estimators.

## 4. Cost function

We choose $\mathbf{w}, b$ to minimise the **mean squared error**. The factor $\tfrac{1}{2}$ only
simplifies the derivative:

$$
J(\mathbf{w}, b) = \frac{1}{2n} \sum_{i=1}^{n} \left(y_i - \hat{y}_i\right)^2
= \frac{1}{2n}\lVert \mathbf{y} - X\mathbf{w} - b \rVert^2
$$

With **L2 regularisation (ridge regression)**, large weights are penalised. The bias is not penalised:

$$
J(\mathbf{w}, b) = \frac{1}{2n}\left[\lVert \mathbf{y} - X\mathbf{w} - b \rVert^2 + \alpha \lVert \mathbf{w} \rVert^2\right]
$$

$J$ is a convex quadratic bowl, so there is exactly one minimum (assumption 5) and both methods below find it.

## 5. Method 1: the normal equation (closed form)

Set the gradient to zero. Using the "column of ones" form, $J = \frac{1}{2n}(\mathbf{y}-X\mathbf{w})^\top(\mathbf{y}-X\mathbf{w})$:

$$
\nabla_{\mathbf{w}} J = -\frac{1}{n} X^\top(\mathbf{y} - X\mathbf{w}) = 0
\quad\Longrightarrow\quad
X^\top X\,\mathbf{w} = X^\top \mathbf{y}
\quad\Longrightarrow\quad
\boxed{\mathbf{w} = (X^\top X)^{-1} X^\top \mathbf{y}}
$$

With ridge: $\mathbf{w} = (X^\top X + \alpha I)^{-1} X^\top \mathbf{y}$. Adding $\alpha I$ also makes the matrix
invertible even when features are collinear.

**How the code does it** (`_fit_normal_equation`):

1. Centre the data: $X_c = X - \bar{\mathbf{x}}$, $\mathbf{y}_c = \mathbf{y} - \bar{y}$. This removes $b$ from the system.
2. Solve $X_c^\top X_c\,\mathbf{w} = X_c^\top \mathbf{y}_c$. For $\alpha = 0$ the code uses `np.linalg.lstsq` (an SVD-based
   pseudo-inverse), which stays stable when $X^\top X$ is nearly singular. For $\alpha>0$ it uses `np.linalg.solve` on
   $(X_c^\top X_c + \alpha I)$. The code never forms an explicit inverse, which is slower and less accurate.
3. Recover the bias: $b = \bar{y} - \bar{\mathbf{x}}^\top \mathbf{w}$.

Cost: $O(np^2 + p^3)$. That is instant for hundreds of features and slow for hundreds of thousands.

## 6. Method 2: batch gradient descent

Start from $\mathbf{w}=\mathbf{0}, b=0$ and repeatedly step downhill:

$$
\frac{\partial J}{\partial \mathbf{w}} = \frac{1}{n}\left[X^\top(\hat{\mathbf{y}} - \mathbf{y}) + \alpha\mathbf{w}\right],
\qquad
\frac{\partial J}{\partial b} = \frac{1}{n}\sum_{i=1}^n(\hat{y}_i - y_i)
$$

$$
\mathbf{w} \leftarrow \mathbf{w} - \eta\,\frac{\partial J}{\partial \mathbf{w}}, \qquad
b \leftarrow b - \eta\,\frac{\partial J}{\partial b}
$$

The code stops when $\lVert\nabla J\rVert <$ `tol` or after `n_iters` steps. **Standardise features first**: with features
on different scales the bowl becomes a long narrow valley and one learning rate $\eta$ is either too slow for some weights
or divergent for others.

## 7. Worked example by hand

Five points: $x = [1, 2, 3, 4, 5]$, $y = [2, 4, 5, 4, 5]$.

**Step 1. Means.** $\bar{x} = 3$, $\bar{y} = 4$.

**Step 2. Slope.** With one feature, the normal equation reduces to

$$
w = \frac{\sum (x_i-\bar{x})(y_i-\bar{y})}{\sum (x_i-\bar{x})^2}
= \frac{(-2)(-2) + (-1)(0) + (0)(1) + (1)(0) + (2)(1)}{4+1+0+1+4} = \frac{6}{10} = 0.6
$$

**Step 3. Intercept.** $b = \bar{y} - w\bar{x} = 4 - 0.6 \cdot 3 = 2.2$, so $\hat{y} = 2.2 + 0.6x$.

**Same result in matrix form.** With a column of ones,
$X^\top X = \begin{bmatrix}5 & 15\\ 15 & 55\end{bmatrix}$, $X^\top \mathbf{y} = \begin{bmatrix}20\\ 66\end{bmatrix}$,
$(X^\top X)^{-1} = \frac{1}{50}\begin{bmatrix}55 & -15\\ -15 & 5\end{bmatrix}$, so
$\mathbf{w} = \frac{1}{50}\begin{bmatrix}55\cdot20 - 15\cdot66\\ -15\cdot20 + 5\cdot66\end{bmatrix} = \begin{bmatrix}2.2\\0.6\end{bmatrix}$ ✓

**Step 4. Evaluate.**

| $x$ | $y$ | $\hat{y}$ | residual $y-\hat{y}$ | residual² | $(y-\bar{y})^2$ |
|---|---|---|---|---|---|
| 1 | 2 | 2.8 | −0.8 | 0.64 | 4 |
| 2 | 4 | 3.4 | 0.6 | 0.36 | 0 |
| 3 | 5 | 4.0 | 1.0 | 1.00 | 1 |
| 4 | 4 | 4.6 | −0.6 | 0.36 | 0 |
| 5 | 5 | 5.2 | −0.2 | 0.04 | 1 |
| | | | **sum = 0** | **SS_res = 2.4** | **SS_tot = 6** |

$\text{MSE} = 2.4/5 = 0.48$ and $R^2 = 1 - \frac{SS_{res}}{SS_{tot}} = 1 - \frac{2.4}{6} = 0.6$.
The line explains 60% of the variance of $y$.

**One gradient-descent step** from $w=b=0$ with $\eta = 0.01$:
the error is $\hat{y}-y = [-2,-4,-5,-4,-5]$, so
$\partial J/\partial w = \frac{1}{5}\sum x_i(\hat{y}_i - y_i) = -66/5 = -13.2$ and $\partial J/\partial b = -20/5 = -4$.
The update gives $w = 0.132$ and $b = 0.04$, and the cost falls from $J = 86/10 = 8.6$ to $6.81$.
Repeating this step converges to $w=0.6, b=2.2$.

## 8. Usage

```python
from mlfromscratch.linear_regression import LinearRegression
from mlfromscratch.preprocessing import StandardScaler

model = LinearRegression()                    # normal equation
model.fit(X_train, y_train)
model.predict(X_test)
model.score(X_test, y_test)                   # R^2
model.coef_, model.intercept_

# Gradient descent (standardise first) with ridge penalty
scaler = StandardScaler().fit(X_train)
gd = LinearRegression(method="gd", learning_rate=0.1, n_iters=5000, alpha=1.0)
gd.fit(scaler.transform(X_train), y_train)
gd.loss_history_                              # cost per iteration
```

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `method` | `"normal"` | `"normal"` (closed form) or `"gd"` (gradient descent) |
| `fit_intercept` | `True` | learn the bias $b$ |
| `alpha` | `0.0` | L2 (ridge) strength; `0` = plain OLS |
| `learning_rate` | `0.01` | GD step size $\eta$ |
| `n_iters` | `1000` | maximum GD iterations |
| `tol` | `1e-6` | stop GD when the gradient norm falls below this |

## 9. Results on real data: Auto MPG

Predict `mpg` from 6 numeric features plus one-hot `origin` (USA as the reference level).
313 training and 79 test cars (`random_state=42`).

| Model | Test R² | Test RMSE (mpg) | Test MAE (mpg) |
|-------|--------:|----------------:|---------------:|
| Baseline (predict the training mean) | −0.088 | 8.29 | 7.00 |
| **Linear regression, normal equation** | **0.778** | **3.74** | **2.72** |
| Linear regression, gradient descent (standardised) | 0.778 | 3.74 | 2.72 |

- Gradient descent converged in 3,547 iterations to within $3\times10^{-5}$ of the exact weights.
  Our implementation matches scikit-learn's `LinearRegression`/`Ridge` to $10^{-10}$ (see `tests/`).
- **Standardised coefficients** (mpg change per +1 standard deviation): `weight` −4.97,
  `model_year` +2.81, `displacement` +2.78, `cylinders` −1.48, `origin_japan` +1.33.
  Heavier cars burn more fuel, and newer cars are more efficient.
- The positive `displacement` weight looks counter-intuitive. It is a symptom of **multicollinearity**:
  displacement, cylinders, horsepower and weight are strongly correlated, so their individual weights are unstable.
  Ridge ($\alpha=10$) shrinks $\lVert\mathbf{w}\rVert$ from 6.79 to 5.05 at a small cost in R².
- Residuals spread more for high-mpg cars (std 4.48 vs 2.63), which points to **heteroscedasticity**.
  The relationship mpg ~ weight is also curved, so a log target or polynomial terms would fit better.
  These are exactly the assumption checks from section 3.

## 10. Strengths and weaknesses

**Strengths:** fast, exact solution, interpretable weights, few hyperparameters, a strong baseline.

**Weaknesses:** it only captures linear relationships unless you engineer features, it is sensitive to outliers
(squared loss), and its weights are unstable under multicollinearity.

## References

- Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning*, 2nd ed., ch. 3.
- James, Witten, Hastie & Tibshirani, *An Introduction to Statistical Learning*, ch. 3.
