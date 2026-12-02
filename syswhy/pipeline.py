"""High-level training, scoring, and explanation pipeline shared by CLI & UI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from syswhy.collector.platform_adapter import COMMON_FEATURES
from syswhy.collector.sampler import SystemSample
from syswhy.explain.contributions import explain_pca_sample
from syswhy.explain.culprit import CulpritProcess, attribute_culprit_processes
from syswhy.explain.narrator import narrate_alert
from syswhy.features.windowing import build_windows_from_samples
from syswhy.models.ensemble import EnsemblePrediction, SysWhyEnsemble


@dataclass
class AlertRecord:
    """Complete explained anomaly alert for one window."""

    timestamp: float
    votes: int
    zscore_score: float
    pca_score: float
    pca_d2: float
    pca_q: float
    iforest_score: float
    explanation: dict[str, object]
    culprits: list[CulpritProcess]
    narrative: str


def train_ensemble_from_samples(
    baseline_samples: list[SystemSample],
    config: dict[str, Any],
) -> tuple[SysWhyEnsemble, list[str], np.ndarray]:
    """Build rolling windows from clean baseline samples and fit SysWhyEnsemble."""
    col_cfg = config.get("collector", {})
    model_cfg = config.get("models", {})
    feature_names = list(config.get("features", {}).get("common", COMMON_FEATURES))

    _, X_base, names, _ = build_windows_from_samples(
        baseline_samples,
        window_size_sec=float(col_cfg.get("window_size_sec", 30.0)),
        step_sec=float(col_cfg.get("window_step_sec", 5.0)),
        feature_names=feature_names,
    )
    if X_base.shape[0] < 3:
        raise ValueError(
            f"Need at least 3 baseline windows to train, got {X_base.shape[0]}."
        )

    pca_cfg = model_cfg.get("pca", {})
    if_cfg = model_cfg.get("isolation_forest", {})
    ensemble = SysWhyEnsemble(
        feature_names=names,
        threshold_percentile=float(model_cfg.get("threshold_percentile", 99.0)),
        consensus_min_votes=int(model_cfg.get("consensus_min_votes", 2)),
        variance_retained=float(pca_cfg.get("variance_retained", 0.95)),
        n_estimators=int(if_cfg.get("n_estimators", 100)),
        max_samples=int(if_cfg.get("max_samples", 256)),
        random_state=int(if_cfg.get("random_state", 42)),
    )
    ensemble.fit(X_base)
    return ensemble, names, X_base


def explain_window(
    ensemble: SysWhyEnsemble,
    x: np.ndarray,
    timestamp: float,
    process_snapshots: list[list[dict[str, Any]]],
    pred: EnsemblePrediction,
    row_idx: int = 0,
    window_sec: float = 30.0,
    top_k_features: int = 3,
    top_k_processes: int = 3,
) -> AlertRecord:
    """Produce feature contributions, culprit processes, and English narrative."""
    explanation = explain_pca_sample(
        ensemble.pca,
        x,
        feature_names=ensemble.feature_names,
        top_k=top_k_features,
    )
    top_feats = explanation["top_features"]
    top_feature_name = top_feats[0].feature if top_feats else ensemble.feature_names[0]
    culprits = attribute_culprit_processes(
        top_feature=top_feature_name,
        process_snapshots=process_snapshots,
        top_k=top_k_processes,
    )
    votes = int(pred.votes[row_idx])
    narrative = narrate_alert(
        explanation=explanation,
        culprits=culprits,
        window_sec=window_sec,
        votes=votes,
    )
    return AlertRecord(
        timestamp=timestamp,
        votes=votes,
        zscore_score=float(pred.zscore_scores[row_idx]),
        pca_score=float(pred.pca_scores[row_idx]),
        pca_d2=float(pred.pca_d2[row_idx]),
        pca_q=float(pred.pca_q[row_idx]),
        iforest_score=float(pred.iforest_scores[row_idx]),
        explanation=explanation,
        culprits=culprits,
        narrative=narrative,
    )
