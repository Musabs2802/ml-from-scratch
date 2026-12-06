# Naive Bayes Classifier

> Apply **Bayes' theorem** with the "naive" assumption that **features are independent given the class**.
> Training reduces to counting and averaging, and prediction picks the class with the highest posterior probability.

| | |
|---|---|
| **Task** | Classification (binary and multiclass) |
| **Implementation** | [`model.py`](model.py): `GaussianNB` (continuous features) and `MultinomialNB` (counts, e.g. words) |
| **Demo** | [`demo.py`](demo.py): Wine cultivars (Gaussian) and SMS spam filter (Multinomial) |
| **Run** | `python -m mlfromscratch.naive_bayes.demo` |

---

## 1. Intuition

Ask: *"Given what I observe, which class is most likely?"* Bayes' theorem turns that around into quantities that are
easy to estimate from data: how common each class is (the **prior**) and how likely the observation is within each
class (the **likelihood**).

The "naive" part: estimating the joint distribution of $d$ features per class is impossible with realistic data.
Naive Bayes assumes the features are **conditionally independent given the class**, so the joint likelihood becomes a
product of $d$ one-dimensional distributions. Each one is easy to estimate. The assumption is almost never exactly
true, yet the classifier often works remarkably well.

## 2. The model

**Bayes' theorem** for class $k$ and feature vector $\mathbf{x} = (x_1, \dots, x_d)$:

$$
\underbrace{P(y=k \mid \mathbf{x})}_{\text{posterior}} =
\frac{\overbrace{P(y=k)}^{\text{prior}}\;\overbrace{P(\mathbf{x}\mid y=k)}^{\text{likelihood}}}{\underbrace{P(\mathbf{x})}_{\text{evidence}}}
$$

**Naive independence assumption:**

$$
P(\mathbf{x} \mid y=k) = \prod_{j=1}^{d} P(x_j \mid y=k)
$$

**Decision rule** (maximum a posteriori, MAP). The evidence $P(\mathbf{x})$ is the same for all classes, so it drops
out. Logs turn the product into a sum and avoid numerical underflow:

$$
\hat{y} = \arg\max_k \left[\log P(y=k) + \sum_{j=1}^{d}\log P(x_j \mid y=k)\right]
$$

To get probabilities, normalise the joint log-likelihoods $\ell_k$ with the **log-sum-exp** trick:
$\log P(y=k\mid\mathbf{x}) = \ell_k - \log\sum_c e^{\ell_c}$, where $\log\sum_c e^{\ell_c} = m + \log\sum_c e^{\ell_c - m}$ and $m = \max_c \ell_c$.

## 3. The two variants

### Gaussian Naive Bayes: continuous features

Each feature within each class is modelled as a normal distribution:

$$
P(x_j \mid y=k) = \frac{1}{\sqrt{2\pi\sigma_{kj}^2}}\exp\!\left(-\frac{(x_j - \mu_{kj})^2}{2\sigma_{kj}^2}\right)
$$

$$
\log P(\mathbf{x}\mid y=k) = -\frac{1}{2}\sum_j \log(2\pi\sigma_{kj}^2) - \frac{1}{2}\sum_j \frac{(x_j-\mu_{kj})^2}{\sigma_{kj}^2}
$$

**Training** is maximum likelihood: $\mu_{kj}$ is the mean and $\sigma^2_{kj}$ the variance of feature $j$ within class $k$.
A tiny $\varepsilon = 10^{-9}\cdot\max_j \operatorname{Var}(x_j)$ is added to every variance (`var_smoothing`) to avoid division by zero.

Because each class has its own variances, the decision boundary is **quadratic**. Gaussian NB is QDA restricted to
diagonal covariance matrices.

### Multinomial Naive Bayes: counts (text)

A document is a bag of words with counts $x_j$. Class $k$ has a word distribution $\theta_{k1},\dots,\theta_{kd}$ with $\sum_j\theta_{kj}=1$:

$$
P(\mathbf{x}\mid y=k) \propto \prod_{j=1}^d \theta_{kj}^{\,x_j}
\quad\Longrightarrow\quad
\log P(\mathbf{x}\mid y=k) = \sum_j x_j \log\theta_{kj} + \text{const}
$$

So the classifier is **linear in the counts**: `X @ feature_log_prob_.T + log_prior`.
The estimate of $\theta$ uses **additive (Laplace/Lidstone) smoothing**:

$$
\hat{\theta}_{kj} = \frac{N_{kj} + \alpha}{N_k + \alpha d}
$$

Here $N_{kj}$ is the total count of word $j$ in class-$k$ documents, $N_k = \sum_j N_{kj}$, and $d$ is the vocabulary size.
Without smoothing ($\alpha = 0$), one word never seen in spam training data would give $P(\text{spam}) = 0$ for any
message containing it. $\alpha = 1$ is Laplace smoothing, as if every word had been seen once more in every class.

## 4. Assumptions

| Assumption | Reality check |
|------------|---------------|
| **Conditional independence** of features given the class | Rarely true. In the Wine data, flavanoids and total phenols correlate at 0.87 within a cultivar. Correlated features get "double-counted", which pushes posteriors towards 0 or 1 (**overconfidence**), but the *ranking* of classes, and so the arg-max, is often still right. |
| **Gaussian NB:** each feature is normal within each class | Skewed features (counts, prices) fit poorly; a log transform helps. |
| **Multinomial NB:** features are non-negative counts or frequencies, and word order is irrelevant | Valid for bag-of-words and TF counts, not for negative values. |
| **Training class frequencies reflect deployment** (when priors are learned) | Otherwise set `priors=` explicitly. |

NB is a **generative** model: it models $P(\mathbf{x}, y)$. Discriminative models such as logistic regression model
$P(y\mid\mathbf{x})$ directly. Ng & Jordan (2002) showed NB approaches its (higher) asymptotic error faster, so it
often wins on small data, while logistic regression wins with lots of data.

## 5. Algorithm step by step

**Gaussian NB**

1. For each class $k$: prior $= n_k/n$, means $\mu_{kj}$, variances $\sigma^2_{kj} + \varepsilon$.
2. For a new $\mathbf{x}$: for each class, $\ell_k = \log\pi_k - \frac{1}{2}\sum_j\log(2\pi\sigma^2_{kj}) - \frac{1}{2}\sum_j(x_j-\mu_{kj})^2/\sigma^2_{kj}$.
3. Predict $\arg\max_k\ell_k$, with probabilities from log-sum-exp normalisation.

**Multinomial NB**

1. Vectorise the text into counts with `CountVectorizer` (fit on the training documents only).
2. For each class: prior $= n_k/n$ and word totals $N_{kj}$, so $\log\hat{\theta}_{kj} = \log(N_{kj}+\alpha) - \log(N_k+\alpha d)$.
3. For a new document: $\ell_k = \log\pi_k + \sum_j x_j\log\hat{\theta}_{kj}$, then arg-max or normalise.

Training is a single pass over the data, $O(nd)$, with no iterations or hyperparameter search beyond $\alpha$.

## 6. Worked examples by hand

### Multinomial: a tiny spam filter

| document | class |
|---|---|
| "free money" | spam |
| "free prize free" | spam |
| "meeting tomorrow" | ham |
| "money for lunch tomorrow" | ham |

Vocabulary ($d = 7$): for, free, lunch, meeting, money, prize, tomorrow.
Word totals: spam has free 3, money 1, prize 1, so $N_\text{spam} = 5$. Ham has for 1, lunch 1, meeting 1, money 1,
tomorrow 2, so $N_\text{ham} = 6$. Priors are $2/4 = 0.5$ each.

Classify **"free lunch"** with $\alpha = 1$:

| | spam | ham |
|---|---|---|
| $\hat\theta(\text{free})$ | $(3+1)/(5+7) = 4/12 = 0.333$ | $(0+1)/(6+7) = 1/13 = 0.077$ |
| $\hat\theta(\text{lunch})$ | $(0+1)/12 = 0.083$ | $(1+1)/13 = 0.154$ |
| prior × likelihood | $0.5 \times 0.333 \times 0.083 = 0.01389$ | $0.5 \times 0.077 \times 0.154 = 0.00592$ |
| **posterior** | $0.01389 / (0.01389 + 0.00592) = \mathbf{0.701}$ | $0.299$ |

"lunch" never appears in spam, but smoothing keeps $P(\text{lunch}\mid\text{spam}) > 0$. With $\alpha = 0$, spam
would be impossible here. This exact example is a unit test in `tests/test_naive_bayes.py`.

### Gaussian: one feature, two classes

Class A has $x = [2, 3, 4]$, giving $\mu_A = 3$ and $\sigma^2_A = 0.667$. Class B has $x = [5, 7, 9]$, giving
$\mu_B = 7$ and $\sigma^2_B = 2.667$. The priors are equal. Classify $x = 4.5$:

$$
P(4.5 \mid A) = \frac{1}{\sqrt{2\pi\cdot0.667}}e^{-\frac{(4.5-3)^2}{2\cdot0.667}} = 0.4886 \times e^{-1.6875} = 0.0904
$$

$$
P(4.5 \mid B) = \frac{1}{\sqrt{2\pi\cdot2.667}}e^{-\frac{(4.5-7)^2}{2\cdot2.667}} = 0.2443 \times e^{-1.1719} = 0.0757
$$

$$
P(A \mid 4.5) = \frac{0.0904}{0.0904 + 0.0757} = 0.544
$$

Because $\sigma_B > \sigma_A$, the boundary is quadratic, with **two** crossing points: $x = 4.56$ and $x = -1.22$.
Far to the left of A, the wider Gaussian B becomes more likely again, so $x < -1.22$ is classified as B.

## 7. Usage

```python
from mlfromscratch.naive_bayes import GaussianNB, MultinomialNB
from mlfromscratch.feature_extraction import CountVectorizer

# Continuous features
gnb = GaussianNB().fit(X_train, y_train)
gnb.predict(X_test); gnb.predict_proba(X_test)
gnb.theta_, gnb.var_, gnb.class_prior_

# Text
vec = CountVectorizer(min_df=2)
X_train_counts = vec.fit_transform(train_texts)
mnb = MultinomialNB(alpha=1.0).fit(X_train_counts, y_train)
mnb.predict(vec.transform(["WIN a free prize now"]))
```

| Class | Parameter | Default | Meaning |
|---|---|---|---|
| `GaussianNB` | `var_smoothing` | `1e-9` | fraction of the largest variance added to all variances |
| | `priors` | `None` | fixed class priors (else learned) |
| `MultinomialNB` | `alpha` | `1.0` | additive smoothing (1 = Laplace) |
| | `fit_prior` | `True` | learn priors; `False` = uniform |
| | `priors` | `None` | fixed class priors |

## 8. Results on real data

### Gaussian NB: Wine (13 chemical features, stratified 124 / 54)

| Metric | Value |
|---|---:|
| Test accuracy | **0.981** (53/54) |
| 5-fold CV accuracy (all 178 wines) | 0.949 ± 0.042 |

What it learned (class means, with standard deviations): `flavanoids` 3.04 (0.40) / 2.00 (0.60) / 0.80 (0.30), and
`proline` 1129 (215) / 531 (155) / 630 (112) for cultivars 1 / 2 / 3. These features alone separate the classes well.

The independence assumption is clearly violated: corr(flavanoids, total phenols) = 0.87 within cultivar 1. The cost
shows up in **calibration**, not accuracy. 91% of test wines get a top posterior above 0.99, and the single error
(a cultivar-2 wine predicted as 3) carries **99.5% confidence**.

### Multinomial NB: SMS spam (stratified 4,459 / 1,115 messages, vocabulary 3,651 words with `min_df=2`)

| alpha | accuracy | precision (spam) | recall (spam) |
|---:|---:|---:|---:|
| 0.01 | 0.983 | 0.958 | 0.913 |
| 0.1 | **0.984** | 0.958 | **0.919** |
| 1.0 | 0.981 | **0.964** | 0.893 |
| 2.0 | 0.979 | 0.963 | 0.879 |

With $\alpha = 1$: **accuracy 0.981**, spam precision 0.964, spam recall 0.893, spam F1 0.927.
Of 966 ham messages only 5 were flagged as spam, and 133 of 149 spam messages were caught.
Training plus prediction takes well under a second.

Most spam-indicative words, by $\log\frac{P(w\mid\text{spam})}{P(w\mid\text{ham})}$: *claim* (5.6), *prize* (5.3),
*150p* (5.2), *uk* (5.2), *tone* (4.9), *guaranteed* (4.9), *awarded* (4.7), *1000* (4.7).

Applied to new messages, "Congratulations! You have won a FREE prize…" and "URGENT: your mobile number has been
selected…" both get P(spam) ≈ 1.000, while "Hey, are we still meeting for lunch tomorrow?" gets P(spam) ≈ 0.000.

Both variants match scikit-learn's `GaussianNB` and `MultinomialNB` probabilities to $10^{-10}$ (see `tests/`).

## 9. Strengths and weaknesses

**Strengths:** extremely fast to train and predict, works with little data, scales to huge vocabularies, handles
multiclass natively, has few hyperparameters, and is a strong baseline for text classification.

**Weaknesses:** the independence assumption makes probabilities overconfident and poorly calibrated, correlated or
redundant features are double-counted, Gaussian NB fits skewed features badly, and it often loses to discriminative
models when data is plentiful.

## References

- Manning, Raghavan & Schütze, *Introduction to Information Retrieval*, ch. 13 (text classification and Naive Bayes).
- Ng & Jordan, "On Discriminative vs. Generative Classifiers: A comparison of logistic regression and naive Bayes", NeurIPS 2002.
- Murphy, *Machine Learning: A Probabilistic Perspective*, §3.5.
