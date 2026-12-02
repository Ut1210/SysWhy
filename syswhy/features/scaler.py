"""From-scratch standard scaler implemented in NumPy."""

from __future__ import annotations

import numpy as np


class StandardScaler:
    """Zero-mean, unit-variance feature standardization written from scratch."""

    def __init__(self, eps: float = 1.0e-8) -> None:
        self.eps = eps
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.constant_mask_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "StandardScaler":
        """Compute feature means and standard deviations on clean baseline data."""
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError("X must be a non-empty 2D array.")
        self.mean_ = np.mean(arr, axis=0)
        raw_std = np.std(arr, axis=0, ddof=0)
        self.constant_mask_ = raw_std < self.eps
        self.std_ = np.where(self.constant_mask_, 1.0, raw_std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Standardize X using the fitted baseline mean and standard deviation."""
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("StandardScaler must be fitted before transform().")
        arr = np.asarray(X, dtype=np.float64)
        single = arr.ndim == 1
        if single:
            arr = arr[np.newaxis, :]
        scaled = (arr - self.mean_) / self.std_
        if self.constant_mask_ is not None:
            scaled[:, self.constant_mask_] = 0.0
        return scaled[0] if single else scaled

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit on X and return standardized X."""
        return self.fit(X).transform(X)

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        """Map standardized features back to original feature scale."""
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("StandardScaler must be fitted before inverse_transform().")
        arr = np.asarray(Z, dtype=np.float64)
        return arr * self.std_ + self.mean_
