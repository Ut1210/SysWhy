"""Tests for PCA subspace Mahalanobis (D^2, Q) and contribution decomposition."""

from __future__ import annotations

import unittest

import numpy as np
from sklearn.decomposition import PCA as SklearnPCA

from syswhy.explain.contributions import (
    decompose_d2_contributions,
    decompose_q_contributions,
    explain_pca_sample,
)
from syswhy.models.pca_mahalanobis import PCAMahalanobisDetector


class TestPCAMahalanobis(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(123)
        base = rng.normal(size=(250, 2))
        # Build 6 correlated features so PCA keeps fewer than 6 components.
        mix = np.array(
            [
                [1.0, 0.2, 0.9, -0.5, 0.3, 0.7],
                [0.1, 1.0, -0.4, 0.8, 0.6, -0.2],
            ]
        )
        self.X_clean = base @ mix + rng.normal(scale=0.05, size=(250, 6))
        self.feature_names = [f"f{i}" for i in range(6)]
        self.detector = PCAMahalanobisDetector(variance_retained=0.95).fit(self.X_clean)

    def test_matches_sklearn_pca_subspace(self) -> None:
        Z = self.detector.scaler.transform(self.X_clean)
        sk = SklearnPCA(n_components=0.95, svd_solver="full").fit(Z)
        self.assertEqual(self.detector.n_components_, sk.n_components_)

        t_mine = self.detector.transform(self.X_clean[:10])
        t_sk = sk.transform(Z[:10])
        np.testing.assert_allclose(
            np.sum(t_mine ** 2, axis=1),
            np.sum(t_sk ** 2, axis=1),
            atol=1e-6,
        )

        _, q_mine = self.detector.score_components(self.X_clean[:10])
        recon = sk.inverse_transform(t_sk)
        q_sk = np.sum((Z[:10] - recon) ** 2, axis=1)
        np.testing.assert_allclose(q_mine, q_sk, atol=1e-6)

    def test_contributions_sum_to_scores(self) -> None:
        sample = self.X_clean[0].copy()
        sample[2] += 5.0  # Inject deviation on feature f2.

        c_d2, d2 = decompose_d2_contributions(self.detector, sample)
        c_q, q = decompose_q_contributions(self.detector, sample)

        self.assertAlmostEqual(float(np.sum(c_d2)), d2, places=6)
        self.assertAlmostEqual(float(np.sum(c_q)), q, places=6)
        self.assertTrue(np.all(c_q >= 0.0))

        expl = explain_pca_sample(self.detector, sample, self.feature_names, top_k=2)
        self.assertEqual(expl["top_features"][0].feature, "f2")

    def test_pca_works_when_samples_fewer_than_features(self) -> None:
        rng = np.random.default_rng(7)
        X_small = rng.normal(size=(5, 12))
        det = PCAMahalanobisDetector(variance_retained=0.95).fit(X_small)
        d2, q = det.score_components(X_small)
        self.assertTrue(np.all(np.isfinite(d2)))
        self.assertTrue(np.all(np.isfinite(q)))


if __name__ == "__main__":
    unittest.main()
