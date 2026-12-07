# Principal Component Analysis (PCA)

> Rotate the data onto new, uncorrelated axes ordered by **how much variance they capture**, then keep only the first
> few. The result is a lower-dimensional representation that preserves as much of the data's spread as possible.

| | |
|---|---|
| **Task** | Unsupervised dimensionality reduction, feature extraction, visualisation, compression |
| **Implementation** | [`model.py`](model.py): `PCA` (SVD or eigendecomposition solver) |
| **Demo** | [`demo.py`](demo.py): Breast Cancer (30 → k features) and Wine (13 → 2-D) |
| **Run** | `python -m mlfromscratch.pca.demo` |

---

## 1. Intuition

Correlated features carry redundant information. In the Breast Cancer data, radius, perimeter and area of a nucleus
all measure "size". PCA finds the direction in feature space along which the data varies most (**PC1**), then the
direction of most remaining variance that is **perpendicular** to it (**PC2**), and so on. Projecting onto the first
$k$ of these directions:

- compresses $d$ correlated features into $k \ll d$ **uncorrelated** ones
- keeps as much of the total variance as any $k$-dimensional linear projection can
- equivalently, gives the **smallest squared reconstruction error** among all $k$-dimensional linear subspaces

PCA is **unsupervised**: it never looks at the labels.

## 2. The model

Centre the data, $X_c = X - \bar{\mathbf{x}}$ ($n \times d$). Let $V_k = [\mathbf{v}_1, \dots, \mathbf{v}_k]$ hold the
first $k$ principal axes (orthonormal columns). Then

$$
\text{transform: } Z = X_c V_k \quad (n \times k), \qquad
\text{inverse: } \hat{X} = Z V_k^\top + \bar{\mathbf{x}}
$$

The axes are the eigenvectors of the **sample covariance matrix**, ordered by eigenvalue:

$$
C = \frac{1}{n-1} X_c^\top X_c, \qquad C\,\mathbf{v}_j = \lambda_j \mathbf{v}_j, \qquad \lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_d \ge 0
$$

$\lambda_j$ is the variance of the data along $\mathbf{v}_j$, and the **explained variance ratio** of component $j$ is
$\lambda_j / \sum_i \lambda_i$.

## 3. Derivation: why eigenvectors?

Find the unit vector $\mathbf{v}$ that maximises the variance of the projections $X_c\mathbf{v}$:

$$
\max_{\mathbf{v}}\; \operatorname{Var}(X_c\mathbf{v}) = \mathbf{v}^\top C\,\mathbf{v} \quad \text{subject to } \mathbf{v}^\top\mathbf{v} = 1
$$

With a Lagrange multiplier, $\mathcal{L} = \mathbf{v}^\top C\mathbf{v} - \lambda(\mathbf{v}^\top\mathbf{v} - 1)$, and setting
$\nabla_{\mathbf{v}}\mathcal{L} = 2C\mathbf{v} - 2\lambda\mathbf{v} = 0$ gives

$$
C\mathbf{v} = \lambda\mathbf{v}, \qquad \text{and the variance achieved is } \mathbf{v}^\top C\mathbf{v} = \lambda
$$

So the best direction is the eigenvector with the **largest eigenvalue**. Repeating the argument with the extra
constraint $\mathbf{v}\perp\mathbf{v}_1$ gives the second eigenvector, and so on. Because $C$ is symmetric, its
eigenvectors are orthogonal, so the component scores are **uncorrelated**: $\operatorname{Cov}(Z) = \operatorname{diag}(\lambda_1, \dots, \lambda_k)$.

**Reconstruction view.** The squared error of reconstructing from $k$ components equals the variance that was dropped:
$\frac{1}{n}\lVert X_c - X_c V_k V_k^\top\rVert_F^2 = \frac{n-1}{n}\sum_{j>k}\lambda_j$. Maximising the variance kept and
minimising the reconstruction error are the same problem.

### Two ways to compute it

| solver | how | notes |
|---|---|---|
| `"eigen"` | form $C$, then `np.linalg.eigh` (for symmetric matrices) | textbook route; forming $X^\top X$ squares the condition number |
| `"svd"` (default) | $X_c = U S V^\top$ with `np.linalg.svd` | more stable; the rows of $V^\top$ are the axes and $\lambda_j = s_j^2/(n-1)$ |

Why SVD works: $C = \frac{1}{n-1}X_c^\top X_c = \frac{1}{n-1}V S U^\top U S V^\top = V\,\frac{S^2}{n-1}\,V^\top$, which is
exactly the eigendecomposition. The demo shows both solvers agree to $10^{-14}$.

**Sign convention.** An eigenvector $\mathbf{v}$ and $-\mathbf{v}$ are equally valid. The code flips each component so
its largest absolute loading is positive, which makes results reproducible.

## 4. Assumptions and caveats

| Assumption | Consequence |
|------------|-------------|
| **Linearity:** structure lies along linear directions | Curved manifolds such as a "swiss roll" are not unrolled; use kernel PCA, t-SNE or UMAP. |
| **Variance = information** | Directions with large variance are kept. A low-variance direction can still be the one that separates the classes, since PCA ignores labels; LDA uses them. |
| **Features on comparable scales** | PCA is scale-dependent. Raw Wine data gives 99.8% of the variance to PC1 = proline, because proline has the largest numbers. **Standardise first** unless all features share a unit. |
| **Mean and covariance summarise the data well** | Outliers distort covariance heavily (robust PCA exists). |
| **Enough samples** | A covariance estimate needs $n$ comfortably larger than $d$ to be stable. |

## 5. Algorithm step by step

```
fit(X):
    1. mean_ = column means;  Xc = X - mean_
    2. SVD:   Xc = U S V^T          ->  eigenvalues = S^2/(n-1), axes = rows of V^T
       (or)   C = Xc^T Xc/(n-1);  eigh(C), sort eigenpairs by descending eigenvalue
    3. fix signs (largest |loading| positive)
    4. choose k:  int, or smallest k whose cumulative variance ratio >= the float given
    5. keep components_[:k], explained_variance_[:k], explained_variance_ratio_[:k]
transform(X)         = (X - mean_) @ components_.T      (divided by sqrt(eigenvalue) if whiten)
inverse_transform(Z) = Z @ components_ + mean_
```

**How many components?** Use (a) a cumulative variance threshold such as 90–95%, (b) the elbow of the scree plot of
eigenvalues, (c) the Kaiser rule ($\lambda > 1$ on standardised data) or (d) cross-validated downstream performance.

## 6. Worked example by hand

Ten 2-D points (Lindsay Smith's classic PCA tutorial data):

| x₁ | 2.5 | 0.5 | 2.2 | 1.9 | 3.1 | 2.3 | 2.0 | 1.0 | 1.5 | 1.1 |
|---|---|---|---|---|---|---|---|---|---|---|
| x₂ | 2.4 | 0.7 | 2.9 | 2.2 | 3.0 | 2.7 | 1.6 | 1.1 | 1.6 | 0.9 |

**Step 1. Centre.** Means: $\bar{x}_1 = 1.81$, $\bar{x}_2 = 1.91$. The first point becomes $(0.69,\ 0.49)$.

**Step 2. Covariance** (divide by $n-1 = 9$):

$$
C = \begin{bmatrix} 0.616556 & 0.615444 \\ 0.615444 & 0.716556 \end{bmatrix}
$$

The large off-diagonal entry shows the two features are strongly correlated.

**Step 3. Eigenvalues** solve $\det(C - \lambda I) = 0$, which is
$\lambda^2 - \operatorname{tr}(C)\lambda + \det(C) = 0$ with $\operatorname{tr}(C) = 1.333111$ and $\det(C) = 0.063024$:

$$
\lambda = \frac{1.333111 \pm \sqrt{1.333111^2 - 4(0.063024)}}{2} \quad\Rightarrow\quad \lambda_1 = 1.284028,\quad \lambda_2 = 0.049083
$$

**Step 4. Eigenvectors.** For $\lambda_1$: $(C - \lambda_1 I)\mathbf{v} = 0$ gives $\mathbf{v} \propto (c_{12},\ \lambda_1 - c_{11}) = (0.615444,\ 0.667472)$.
Normalised, $\mathbf{v}_1 = (0.677873,\ 0.735179)$, close to the 45° diagonal. Then $\mathbf{v}_2 = (0.735179,\ -0.677873)$ is perpendicular to it.

**Step 5. Explained variance.** PC1 carries $1.284028 / 1.333111 = 96.3\%$ of the variance and PC2 3.7%,
so the data is essentially one-dimensional.

**Step 6. Project and reconstruct** the first point with $k = 1$:

- score: $z = (0.69,\ 0.49)\cdot(0.677873,\ 0.735179) = 0.8280$
- reconstruction: $\hat{\mathbf{x}} = 0.8280\,\mathbf{v}_1 + (1.81,\ 1.91) = (2.3713,\ 2.5187)$, against the original $(2.5,\ 2.4)$
- reconstruction MSE over all points and both coordinates: $0.022088 = \frac{n-1}{n}\cdot\frac{\lambda_2}{d} = \frac{9}{10}\cdot\frac{0.049083}{2}$
  ✓ This is exactly the dropped variance.

## 7. Usage

```python
from mlfromscratch.pca import PCA
from mlfromscratch.preprocessing import StandardScaler

scaler = StandardScaler().fit(X_train)
pca = PCA(n_components=0.95)          # or an int, or None for all components
Z_train = pca.fit_transform(scaler.transform(X_train))
Z_test = pca.transform(scaler.transform(X_test))   # fit on train only

pca.n_components_, pca.explained_variance_ratio_, pca.components_
X_back = pca.inverse_transform(Z_test)              # approximate reconstruction
pca.reconstruction_error(scaler.transform(X_test))
```

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `n_components` | `None` | `None` (all), int $k$, or float in (0, 1) = variance fraction to keep |
| `solver` | `"svd"` | `"svd"` or `"eigen"` (covariance eigendecomposition) |
| `whiten` | `False` | scale component scores to unit variance |

## 8. Results on real data

### Breast Cancer: 30 standardised features (fit on 455 training rows)

| component | eigenvalue | variance ratio | cumulative |
|---|---:|---:|---:|
| PC1 | 13.31 | 0.443 | 0.443 |
| PC2 | 5.84 | 0.194 | 0.637 |
| PC3 | 2.81 | 0.093 | 0.730 |
| PC4 | 1.96 | 0.065 | 0.795 |
| PC5 | 1.58 | 0.053 | 0.848 |
| PC6 | 1.27 | 0.042 | 0.890 |
| PC10 | 0.32 | 0.011 | 0.952 |

Components needed: **5 for 80%**, 7 for 90%, **10 for 95%** and 17 for 99% of the variance.
The Kaiser rule ($\lambda>1$) gives 6.

- **PC1 (44%)** loads almost equally (+0.23 to +0.26) on concave points, concavity, compactness and perimeter.
  It is an overall "size and irregularity" score, the axis that best separates malignant from benign.
- **PC2 (19%)** contrasts fractal dimension (+0.28 to +0.36) with radius and area (−0.24): small, intricately shaped
  nuclei against large, smooth ones.

**Compression versus usefulness** (logistic regression trained on the first $k$ components):

| k | variance kept | test reconstruction MSE | logistic test accuracy |
|---:|---:|---:|---:|
| 1 | 0.443 | 0.519 | 0.904 |
| 2 | 0.637 | 0.368 | 0.956 |
| 5 | 0.848 | 0.149 | 0.965 |
| **10** | **0.952** | **0.049** | **0.974** |
| 30 (all) | 1.000 | 0.000 | 0.974 |

Ten components (one third of the features) give the **same accuracy as all 30**, and two components already reach 95.6%.

### Wine: 13 features → 2-D

- **Without scaling**, PC1 explains 99.8% of the variance and is simply proline (loading 1.000), the feature with the
  largest numbers. The result is meaningless.
- **Standardised**, PC1 explains 36.3% and PC1+PC2 56.2%.

Class centroids in the 2-D PCA space, as mean (std) of the training scores:

| cultivar | PC1 | PC2 |
|---|---:|---:|
| 1 | +2.34 (0.83) | +0.96 (0.79) |
| 2 | −0.11 (1.18) | −1.67 (0.74) |
| 3 | −2.74 (0.65) | +1.34 (0.96) |

The three cultivars form well-separated clusters in just two dimensions: PC1 separates 1 from 3, and PC2 sets 2 apart.
KNN ($k=5$) on **2 components reaches 0.944 test accuracy**, compared with 0.926 using all 13 standardised features.
Dropping the noisy low-variance directions even helps slightly.

Eigenvalues, variance ratios, components (up to sign) and transforms match scikit-learn's `PCA` to $10^{-10}$ (see `tests/`).

## 9. Strengths and weaknesses

**Strengths:** fast and deterministic, with no hyperparameters other than $k$. It removes multicollinearity
(uncorrelated outputs), reduces noise and overfitting for downstream models, compresses data, and enables 2-D/3-D visualisation.

**Weaknesses:** linear only, sensitive to scaling and outliers, components are mixtures of all features and hard to
interpret, it ignores labels (so it may discard discriminative low-variance directions), and it must be fitted on
training data only to avoid leakage.

## References

- Pearson, "On lines and planes of closest fit to systems of points in space", *Philosophical Magazine* 2, 1901.
- Hotelling, "Analysis of a complex of statistical variables into principal components", *J. Educational Psychology* 24, 1933.
- Jolliffe & Cadima, "Principal component analysis: a review and recent developments", *Phil. Trans. R. Soc. A* 374, 2016.
- Smith, *A tutorial on Principal Components Analysis*, 2002 (source of the worked-example data).
