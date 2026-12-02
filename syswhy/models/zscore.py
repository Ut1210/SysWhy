"""Per-feature Z-score anomaly detector implemented in NumPy."""

from __future__ import annotations

import numpy as np

from syswhy.features.scaler import StandardScaler


class ZScoreDetector:
    """Max absolute Z-score detector across features."""

    def __init__(self, threshold_percentile: float = 99.0, eps: float = 1.0e-8) -> None:
        self.threshold_percentile = float(threshold_percentile)
        self.scaler = StandardScaler(eps=eps)
        self.threshold_: float | None = None

    def fit(self, X: np.ndarray) -> "ZScoreDetector":
        """Learn feature means/stds on clean data and calibrate threshold."""
        arr = np.asarray(X, dtype=np.float64)
        self.scaler.fit(arr)
        scores = self.score(arr)
        self.threshold_ = float(np.percentile(scores, self.threshold_percentile))
        return self

    def z_matrix(self, X: np.ndarray) -> np.ndarray:
        """Return signed per-feature Z-scores for X."""
        return self.scaler.transform(X)

    def score(self, X: np.ndarray) -> np.ndarray:
        """Compute max_j |z_j| for each sample."""
        z = self.z_matrix(X)
        if z.ndim == 1:
            return np.array([float(np.max(np.abs(z)))], dtype=np.float64)
        return np.max(np.abs(z), axis=1)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return boolean anomaly flags where score exceeds baseline threshold."""
        if self.threshold_ is None:
            raise RuntimeError("ZScoreDetector must be fitted before predict().")
        return self.score(X) > self.threshold_
