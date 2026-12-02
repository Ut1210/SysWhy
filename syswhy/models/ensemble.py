"""Consensus voting ensemble combining Z-score, PCA-Mahalanobis, and Isolation Forest."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .isolation_forest import IsolationForestDetector
from .pca_mahalanobis import PCAMahalanobisDetector
from .zscore import ZScoreDetector


@dataclass
class EnsemblePrediction:
    """Detailed per-detector and consensus predictions for a batch of windows."""

    zscore_scores: np.ndarray
    zscore_flags: np.ndarray
    pca_scores: np.ndarray
    pca_d2: np.ndarray
    pca_q: np.ndarray
    pca_flags: np.ndarray
    iforest_scores: np.ndarray
    iforest_flags: np.ndarray
    votes: np.ndarray
    consensus_flags: np.ndarray


class SysWhyEnsemble:
    """Three-detector consensus ensemble (2-of-3 vote)."""

    def __init__(
        self,
        feature_names: list[str],
        threshold_percentile: float = 99.0,
        consensus_min_votes: int = 2,
        variance_retained: float = 0.95,
        n_estimators: int = 100,
        max_samples: int = 256,
        random_state: int = 42,
    ) -> None:
        self.feature_names = list(feature_names)
        self.consensus_min_votes = int(consensus_min_votes)
        self.zscore = ZScoreDetector(threshold_percentile=threshold_percentile)
        self.pca = PCAMahalanobisDetector(
            variance_retained=variance_retained,
            threshold_percentile=threshold_percentile,
        )
        self.iforest = IsolationForestDetector(
            n_estimators=n_estimators,
            max_samples=max_samples,
            threshold_percentile=threshold_percentile,
            random_state=random_state,
        )
        self.is_fitted_: bool = False

    def fit(self, X_baseline: np.ndarray) -> "SysWhyEnsemble":
        """Train all three detectors on clean baseline windows."""
        arr = np.asarray(X_baseline, dtype=np.float64)
        self.zscore.fit(arr)
        self.pca.fit(arr)
        self.iforest.fit(arr)
        self.is_fitted_ = True
        return self

    def evaluate(self, X: np.ndarray) -> EnsemblePrediction:
        """Score X across all three detectors and compute consensus votes."""
        if not self.is_fitted_:
            raise RuntimeError("SysWhyEnsemble must be fitted before evaluate().")
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]

        z_scores = self.zscore.score(arr)
        z_flags = self.zscore.predict(arr)

        pca_d2, pca_q = self.pca.score_components(arr)
        pca_scores = self.pca.score(arr)
        pca_flags = self.pca.predict(arr)

        if_scores = self.iforest.score(arr)
        if_flags = self.iforest.predict(arr)

        votes = (
            z_flags.astype(int) + pca_flags.astype(int) + if_flags.astype(int)
        )
        consensus = votes >= self.consensus_min_votes

        return EnsemblePrediction(
            zscore_scores=z_scores,
            zscore_flags=z_flags,
            pca_scores=pca_scores,
            pca_d2=pca_d2,
            pca_q=pca_q,
            pca_flags=pca_flags,
            iforest_scores=if_scores,
            iforest_flags=if_flags,
            votes=votes,
            consensus_flags=consensus,
        )
