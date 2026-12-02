"""Tests for full covariance Mahalanobis distance and singularity failure."""

from __future__ import annotations

import unittest

import numpy as np
from scipy.spatial.distance import mahalanobis

from syswhy.models.pca_mahalanobis import FullMahalanobisDetector


class TestFullMahalanobis(unittest.TestCase):
    def test_matches_scipy_mahalanobis(self) -> None:
        rng = np.random.default_rng(42)
        X = rng.normal(size=(120, 4))
        det = FullMahalanobisDetector().fit(X, standardize=False)

        x_query = np.array([2.5, -1.0, 0.5, 3.0])
        d2_mine = float(det.score(x_query)[0])

        mu = np.mean(X, axis=0)
        cov_inv = np.linalg.inv(np.cov(X, rowvar=False, ddof=1))
        d_scipy = mahalanobis(x_query, mu, cov_inv)
        self.assertAlmostEqual(d2_mine, d_scipy ** 2, places=6)

    def test_singular_when_samples_fewer_than_features(self) -> None:
        rng = np.random.default_rng(99)
        X_underdetermined = rng.normal(size=(6, 14))
        with self.assertRaises(np.linalg.LinAlgError):
            FullMahalanobisDetector().fit(X_underdetermined)


if __name__ == "__main__":
    unittest.main()
