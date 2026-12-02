"""Per-feature contribution decomposition for PCA Mahalanobis (D^2) and Q scores."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from syswhy.models.pca_mahalanobis import PCAMahalanobisDetector


@dataclass
class FeatureContribution:
    """Single feature's share of an anomaly score."""

    feature: str
    raw_value: float
    share_pct: float
    direction: str  # "up" or "down" relative to baseline


def decompose_d2_contributions(
    detector: PCAMahalanobisDetector, x: np.ndarray
) -> tuple[np.ndarray, float]:
    """Exact decomposition c_j^D = (z_j - mu_j) * [P_k Lambda_k^-1 t]_j.

    The sum of c^D equals D^2(x). Individual terms may be negative due to
    correlations, so downstream ranking uses |c_j^D|.
    """
    if (
        detector.mean_ is None
        or detector.eigenvectors_ is None
        or detector.eigenvalues_ is None
    ):
        raise RuntimeError("PCAMahalanobisDetector must be fitted first.")

    z = detector._prepare(x)[0]
    delta = z - detector.mean_
    t = detector.eigenvectors_.T @ delta
    weighted = detector.eigenvectors_ @ (t / detector.eigenvalues_)
    contrib = delta * weighted
    d2 = float(np.sum((t ** 2) / detector.eigenvalues_))
    return contrib, d2


def decompose_q_contributions(
    detector: PCAMahalanobisDetector, x: np.ndarray
) -> tuple[np.ndarray, float]:
    """Exact decomposition c_j^Q = e_j^2 with e = z - mu - P_k t."""
    if detector.mean_ is None or detector.eigenvectors_ is None:
        raise RuntimeError("PCAMahalanobisDetector must be fitted first.")

    z = detector._prepare(x)[0]
    delta = z - detector.mean_
    t = detector.eigenvectors_.T @ delta
    e = delta - (detector.eigenvectors_ @ t)
    contrib = e ** 2
    q = float(np.sum(contrib))
    return contrib, q


def explain_pca_sample(
    detector: PCAMahalanobisDetector,
    x: np.ndarray,
    feature_names: list[str],
    top_k: int = 5,
) -> dict[str, object]:
    """Decompose whichever of D^2 or Q triggered most strongly into top features."""
    z = detector._prepare(x)[0]
    c_d2, d2 = decompose_d2_contributions(detector, x)
    c_q, q = decompose_q_contributions(detector, x)

    tau_d2 = detector.threshold_d2_ or 1.0
    tau_q = detector.threshold_q_ or 1.0
    d2_ratio = d2 / tau_d2
    q_ratio = q / tau_q

    if q_ratio >= d2_ratio:
        mode = "Q"
        raw_scores = c_q
        magnitudes = np.abs(c_q)
    else:
        mode = "D2"
        raw_scores = c_d2
        magnitudes = np.abs(c_d2)

    total_mag = float(np.sum(magnitudes))
    order = np.argsort(magnitudes)[::-1]
    mean_vec = detector.mean_ if detector.mean_ is not None else np.zeros_like(z)

    ranked: list[FeatureContribution] = []
    for idx in order[:top_k]:
        share = (float(magnitudes[idx]) / total_mag * 100.0) if total_mag > 0 else 0.0
        direction = "up" if z[idx] >= mean_vec[idx] else "down"
        ranked.append(
            FeatureContribution(
                feature=feature_names[int(idx)],
                raw_value=float(raw_scores[idx]),
                share_pct=share,
                direction=direction,
            )
        )

    return {
        "mode": mode,
        "d2": d2,
        "q": q,
        "d2_ratio": d2_ratio,
        "q_ratio": q_ratio,
        "top_features": ranked,
        "all_magnitudes": {
            feature_names[i]: float(magnitudes[i]) for i in range(len(feature_names))
        },
    }
