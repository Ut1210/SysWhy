# SysWhy Mathematical Derivations

This document derives every formula used in **SysWhy** (`syswhy/models/` and `syswhy/explain/`), ready for paper walkthroughs and viva verification.

Let $X \in \mathbb{R}^{n \times d}$ be clean baseline windows with $n$ samples and $d$ features.

---

## 1. Per-Feature Z-Score

For each feature $j \in \{1, \dots, d\}$, compute the baseline mean and standard deviation:

$$
\mu_j = \frac{1}{n} \sum_{i=1}^{n} x_{i,j}, \qquad
\sigma_j = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (x_{i,j} - \mu_j)^2}
$$

For a new window $x \in \mathbb{R}^d$, the standardized coordinate is:

$$
z_j = \frac{x_j - \mu_j}{\sigma_j}
$$

The univariate detector score takes the worst single-feature deviation:

$$
\text{score}_{\text{z}}(x) = \max_{j=1,\dots,d} |z_j|
$$

*Implementation:* `syswhy/models/zscore.py` and `syswhy/features/scaler.py`.

---

## 2. Full-Covariance Mahalanobis Distance (and Why It Breaks)

Euclidean distance $\lVert x - \mu \rVert_2$ ignores feature scales and correlations (counting correlated moves such as `mem_used_pct` rising and `mem_available_mb` falling twice). Mahalanobis distance whitens by the covariance matrix $\Sigma = \frac{1}{n-1}(X - \mathbf{1}\mu^\top)^\top(X - \mathbf{1}\mu^\top)$:

$$
D^2(x) = (x - \mu)^\top \Sigma^{-1} (x - \mu)
$$

### Singularity when $n < d$
The sample covariance $\Sigma$ is a sum of $n$ outer products of centered vectors whose sum is zero, so:

$$
\operatorname{rank}(\Sigma) \le \min(n - 1, d)
$$

Whenever $n \le d$ (or two metrics are collinear), $\operatorname{rank}(\Sigma) < d$, so $\Sigma$ has at least one zero eigenvalue and $\Sigma^{-1}$ **does not exist**.

*Verified in:* `tests/test_mahalanobis.py` and `eval/compare_sklearn.py:singularity_experiment`.

---

## 3. PCA Subspace ($D^2$ and $Q$ Residuals)

Because $\Sigma$ is symmetric positive semi-definite, spectral decomposition gives:

$$
\Sigma = P \Lambda P^\top, \qquad P^\top P = I_d, \qquad \Lambda = \operatorname{diag}(\lambda_1, \dots, \lambda_d)
$$

Sort eigenvalues $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_d \ge 0$ and retain the smallest $k$ components covering at least 95% of total variance:

$$
\frac{\sum_{i=1}^{k} \lambda_i}{\sum_{i=1}^{d} \lambda_i} \ge 0.95
$$

Let $P_k \in \mathbb{R}^{d \times k}$ and $\Lambda_k = \operatorname{diag}(\lambda_1, \dots, \lambda_k)$. For centered (and standardized) vector $\delta = x - \mu$:

1. **Subspace projection:**
   $$t = P_k^\top (x - \mu) \in \mathbb{R}^k$$
2. **In-subspace Mahalanobis distance ($D^2$, Hotelling's $T^2$):**
   $$D^2(x) = t^\top \Lambda_k^{-1} t = \sum_{i=1}^{k} \frac{t_i^2}{\lambda_i}$$
   Measures unusually large movement *along* the normal correlation directions.
3. **Orthogonal reconstruction residual ($Q$, Squared Prediction Error):**
   $$e = x - \mu - P_k t, \qquad Q(x) = \lVert e \rVert_2^2 = \sum_{j=1}^{d} e_j^2$$
   Measures correlation-breaking anomalies that the normal subspace cannot represent.

Even when $n < d$, keeping only the $k$ positive-variance principal directions avoids inverting zero eigenvalues.

*Implementation:* `syswhy/models/pca_mahalanobis.py`.

---

## 4. Exact Per-Feature Contribution Decomposition

### Splitting $D^2$
Since $t = P_k^\top (x - \mu)$:

$$
D^2(x) = (x - \mu)^\top P_k \Lambda_k^{-1} t = \sum_{j=1}^{d} (x_j - \mu_j)\, \big[ P_k \Lambda_k^{-1} t \big]_j
$$

Defining:

$$
c_j^{D} = (x_j - \mu_j)\, \big[ P_k \Lambda_k^{-1} t \big]_j
$$

gives the exact additive identity $\sum_{j=1}^d c_j^{D} = D^2(x)$. Individual $c_j^{D}$ terms can be negative when correlations partially cancel, so features are ranked by $|c_j^{D}|$.

### Splitting $Q$
By definition of squared Euclidean norm of $e = x - \mu - P_k t$:

$$
c_j^{Q} = e_j^2 \ge 0, \qquad \sum_{j=1}^{d} c_j^{Q} = Q(x)
$$

*Implementation:* `syswhy/explain/contributions.py`.

---

## 5. Isolation Forest

Each isolation tree draws a random subsample of size $\psi = \min(\text{max\_samples}, n)$ and recursively partitions it by choosing a random feature $q$ and a uniform random threshold $p \in [\min(X_q), \max(X_q)]$ up to height limit $\lceil \log_2 \psi \rceil$.

Anomalies sit in sparse regions and require fewer splits, yielding a shorter average path length $E[h(x)]$. The expected path length of an unsuccessful BST search with $n$ points is:

$$
c(n) = 2 H(n - 1) - \frac{2(n - 1)}{n}, \qquad H(i) \approx \ln i + 0.5772156649
$$

The normalized anomaly score is:

$$
s(x, n) = 2^{-E[h(x)] / c(n)} \in (0, 1]
$$

- $E[h(x)] \to 0 \implies s(x, n) \to 1$ (strong anomaly)
- $E[h(x)] \approx c(n) \implies s(x, n) \approx 0.5$ (indistinguishable from normal bulk)

*Implementation:* `syswhy/models/isolation_forest.py`.

---

## 6. Thresholding and 2-of-3 Consensus

Each detector $m \in \{\text{Z-score}, \text{PCA-Mahalanobis}, \text{IForest}\}$ sets its threshold $\tau_m$ as the **99th percentile** of its scores on clean baseline windows. An alert fires when:

$$
\sum_{m=1}^{3} \mathbf{1}\big[\text{score}_m(x) > \tau_m\big] \ge 2
$$
