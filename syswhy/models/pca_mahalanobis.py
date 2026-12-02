"""Full Mahalanobis and PCA-subspace (D^2 + Q) detectors in NumPy."""

from __future__ import annotations

import numpy as np

from syswhy.features.scaler import StandardScaler


class FullMahalanobisDetector:
    """Direct Mahalanobis distance detector using the full covariance inverse.

    Demonstrates why direct covariance inversion fails when samples < features
    (or when features are collinear): Sigma is singular and non-invertible.
    """

    def __init__(self, threshold_percentile: float = 99.0, eps: float = 1.0e-8) -> None:
        self.threshold_percentile = float(threshold_percentile)
        self.scaler = StandardScaler(eps=eps)
        self.mean_: np.ndarray | None = None
        self.cov_: np.ndarray | None = None
        self.cov_inv_: np.ndarray | None = None
        self.threshold_: float | None = None

    def fit(self, X: np.ndarray, standardize: bool = True) -> "FullMahalanobisDetector":
        """Fit full covariance matrix; raises LinAlgError if Sigma is singular."""
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 2:
            raise ValueError("At least 2 samples are required to estimate covariance.")

        Z = self.scaler.fit_transform(arr) if standardize else arr
        self._standardize = standardize
        self.mean_ = np.mean(Z, axis=0)
        self.cov_ = np.cov(Z, rowvar=False, ddof=1)
        if self.cov_.ndim == 0:
            self.cov_ = np.array([[float(self.cov_)]], dtype=np.float64)

        d = self.cov_.shape[0]
        rank = int(np.linalg.matrix_rank(self.cov_))
        if rank < d:
            raise np.linalg.LinAlgError(
                f"Covariance matrix is singular (rank={rank} < features={d}, samples={arr.shape[0]})."
            )

        self.cov_inv_ = np.linalg.inv(self.cov_)
        scores = self.score(arr)
        self.threshold_ = float(np.percentile(scores, self.threshold_percentile))
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """Compute D^2(x) = (x - mu)^T Sigma^-1 (x - mu)."""
        if self.mean_ is None or self.cov_inv_ is None:
            raise RuntimeError("FullMahalanobisDetector must be fitted before score().")
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]
        Z = self.scaler.transform(arr) if getattr(self, "_standardize", True) else arr
        diff = Z - self.mean_
        return np.einsum("ij,jk,ik->i", diff, self.cov_inv_, diff)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return boolean anomaly flags."""
        if self.threshold_ is None:
            raise RuntimeError("FullMahalanobisDetector must be fitted before predict().")
        return self.score(X) > self.threshold_


class PCAMahalanobisDetector:
    """PCA subspace Mahalanobis (D^2) and reconstruction residual (Q) detector."""

    def __init__(
        self,
        variance_retained: float = 0.95,
        threshold_percentile: float = 99.0,
        min_eigenvalue: float = 1.0e-6,
        standardize: bool = True,
    ) -> None:
        self.variance_retained = float(variance_retained)
        self.threshold_percentile = float(threshold_percentile)
        self.min_eigenvalue = float(min_eigenvalue)
        self.standardize = standardize

        self.scaler = StandardScaler()
        self.mean_: np.ndarray | None = None
        self.eigenvectors_: np.ndarray | None = None  # P_k: shape (d, k)
        self.eigenvalues_: np.ndarray | None = None   # lambda_k: shape (k,)
        self.all_eigenvalues_: np.ndarray | None = None
        self.explained_variance_ratio_: np.ndarray | None = None
        self.n_components_: int = 0

        self.threshold_d2_: float | None = None
        self.threshold_q_: float | None = None
        self.threshold_: float | None = None

    def _prepare(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]
        return self.scaler.transform(arr) if self.standardize else arr

    def fit(self, X: np.ndarray) -> "PCAMahalanobisDetector":
        """Eigendecompose covariance on clean baseline data and keep k components."""
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 2:
            raise ValueError("X must be a 2D array with at least 2 samples.")

        Z = self.scaler.fit_transform(arr) if self.standardize else arr
        self.mean_ = np.mean(Z, axis=0)
        centered = Z - self.mean_

        # Symmetric covariance matrix; works even when n_samples < n_features.
        cov = (centered.T @ centered) / max(Z.shape[0] - 1, 1)
        eigvals, eigvecs = np.linalg.eigh(cov)

        # Sort descending by eigenvalue.
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        eigvecs = eigvecs[:, order]

        self.all_eigenvalues_ = eigvals
        total_var = float(np.sum(eigvals))
        if total_var <= 0.0:
            k = 1
            self.explained_variance_ratio_ = np.zeros_like(eigvals)
            self.explained_variance_ratio_[0] = 1.0
        else:
            ratios = eigvals / total_var
            self.explained_variance_ratio_ = ratios
            cum_var = np.cumsum(ratios)
            k = int(np.searchsorted(cum_var, self.variance_retained) + 1)
            k = min(max(k, 1), eigvals.shape[0])

        # Drop near-zero eigenvalues if another stable component exists.
        positive_count = int(np.sum(eigvals > self.min_eigenvalue))
        if positive_count >= 1:
            k = min(k, positive_count)

        self.n_components_ = k
        self.eigenvectors_ = eigvecs[:, :k]
        self.eigenvalues_ = np.maximum(eigvals[:k], self.min_eigenvalue)

        d2_base, q_base = self.score_components(arr)
        self.threshold_d2_ = max(
            float(np.percentile(d2_base, self.threshold_percentile)), 1.0e-9
        )
        self.threshold_q_ = max(
            float(np.percentile(q_base, self.threshold_percentile)), 1.0e-9
        )
        combined_base = np.maximum(d2_base / self.threshold_d2_, q_base / self.threshold_q_)
        self.threshold_ = float(np.percentile(combined_base, self.threshold_percentile))
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Project centered inputs into the k-dimensional PCA subspace: t = P_k^T (x - mu)."""
        if self.mean_ is None or self.eigenvectors_ is None:
            raise RuntimeError("PCAMahalanobisDetector must be fitted before transform().")
        Z = self._prepare(X)
        return (Z - self.mean_) @ self.eigenvectors_

    def score_components(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute (D^2, Q) scores for each sample in X."""
        if (
            self.mean_ is None
            or self.eigenvectors_ is None
            or self.eigenvalues_ is None
        ):
            raise RuntimeError("PCAMahalanobisDetector must be fitted first.")
        Z = self._prepare(X)
        centered = Z - self.mean_
        t = centered @ self.eigenvectors_
        d2 = np.sum((t ** 2) / self.eigenvalues_, axis=1)
        reconstructed = t @ self.eigenvectors_.T
        residual = centered - reconstructed
        q = np.sum(residual ** 2, axis=1)
        return d2, q

    def score(self, X: np.ndarray) -> np.ndarray:
        """Compute normalized combined score max(D^2 / tau_D2, Q / tau_Q)."""
        if self.threshold_d2_ is None or self.threshold_q_ is None:
            raise RuntimeError("PCAMahalanobisDetector must be fitted before score().")
        d2, q = self.score_components(X)
        return np.maximum(d2 / self.threshold_d2_, q / self.threshold_q_)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return True when either D^2 or Q exceeds its baseline threshold."""
        if (
            self.threshold_d2_ is None
            or self.threshold_q_ is None
            or self.threshold_ is None
        ):
            raise RuntimeError("PCAMahalanobisDetector must be fitted before predict().")
        return self.score(X) > self.threshold_
