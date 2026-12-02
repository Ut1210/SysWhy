"""Validation against scikit-learn and covariance singularity experiment."""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.ensemble import IsolationForest as SklearnIsolationForest

from syswhy.models.isolation_forest import IsolationForestDetector
from syswhy.models.pca_mahalanobis import (
    FullMahalanobisDetector,
    PCAMahalanobisDetector,
)


def compare_pca_with_sklearn(X_train: np.ndarray, X_test: np.ndarray) -> dict[str, float]:
    """Compare SysWhy PCAMahalanobisDetector subspace against sklearn.decomposition.PCA."""
    mine = PCAMahalanobisDetector(variance_retained=0.95, standardize=True).fit(X_train)
    Z_train = mine.scaler.transform(X_train)
    Z_test = mine.scaler.transform(X_test)

    sk_pca = SklearnPCA(n_components=0.95, svd_solver="full").fit(Z_train)
    mine_t = mine.transform(X_test)
    sk_t = sk_pca.transform(Z_test)

    # Projection norms ||t||^2 and reconstruction errors Q are sign-invariant.
    mine_proj_norm = np.sum(mine_t ** 2, axis=1)
    sk_proj_norm = np.sum(sk_t ** 2, axis=1)
    _, mine_q = mine.score_components(X_test)
    sk_recon = sk_pca.inverse_transform(sk_t)
    sk_q = np.sum((Z_test - sk_recon) ** 2, axis=1)

    return {
        "n_components_syswhy": float(mine.n_components_),
        "n_components_sklearn": float(sk_pca.n_components_),
        "max_proj_norm_diff": float(np.max(np.abs(mine_proj_norm - sk_proj_norm))),
        "max_q_diff": float(np.max(np.abs(mine_q - sk_q))),
    }


def compare_iforest_with_sklearn(
    X_train: np.ndarray, X_test: np.ndarray, random_state: int = 42
) -> dict[str, float]:
    """Compare SysWhy IsolationForestDetector anomaly scores against sklearn."""
    mine = IsolationForestDetector(
        n_estimators=100, max_samples=256, random_state=random_state
    ).fit(X_train)
    sk = SklearnIsolationForest(
        n_estimators=100, max_samples=min(256, X_train.shape[0]), random_state=random_state
    ).fit(X_train)

    mine_scores = mine.score(X_test)
    # sklearn score_samples returns negative anomaly scores (lower = more anomalous).
    sk_scores = -sk.score_samples(X_test)
    corr = float(np.corrcoef(mine_scores, sk_scores)[0, 1])
    return {
        "score_pearson_corr": corr,
        "syswhy_mean_score": float(np.mean(mine_scores)),
        "sklearn_mean_neg_score": float(np.mean(sk_scores)),
    }


def singularity_experiment(n_features: int = 14, n_samples: int = 8, seed: int = 0) -> dict[str, object]:
    """Demonstrate why Full Mahalanobis fails when samples < features while PCA succeeds."""
    rng = np.random.default_rng(seed)
    X_small = rng.normal(size=(n_samples, n_features))

    full_failed = False
    full_error = ""
    try:
        FullMahalanobisDetector().fit(X_small)
    except np.linalg.LinAlgError as exc:
        full_failed = True
        full_error = str(exc)

    pca = PCAMahalanobisDetector(variance_retained=0.95).fit(X_small)
    d2, q = pca.score_components(X_small)
    return {
        "n_samples": n_samples,
        "n_features": n_features,
        "full_mahalanobis_failed": full_failed,
        "full_error": full_error,
        "pca_succeeded": True,
        "pca_components": pca.n_components_,
        "pca_scores_finite": bool(np.all(np.isfinite(d2)) and np.all(np.isfinite(q))),
    }


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    X_tr = rng.normal(size=(300, 14))
    X_te = np.vstack([rng.normal(size=(50, 14)), rng.normal(loc=4.0, size=(20, 14))])
    print("PCA vs sklearn:", compare_pca_with_sklearn(X_tr, X_te))
    print("IForest vs sklearn:", compare_iforest_with_sklearn(X_tr, X_te))
    print("Singularity experiment:", singularity_experiment())
