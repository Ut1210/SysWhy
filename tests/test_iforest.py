"""Tests for from-scratch Isolation Forest against mathematical properties and sklearn."""

from __future__ import annotations

import unittest

import numpy as np
from sklearn.ensemble import IsolationForest as SklearnIsolationForest

from syswhy.models.isolation_forest import IsolationForestDetector, c_factor


class TestIsolationForest(unittest.TestCase):
    def test_c_factor_values(self) -> None:
        self.assertEqual(c_factor(1), 0.0)
        self.assertEqual(c_factor(2), 1.0)
        self.assertGreater(c_factor(256), 9.0)
        self.assertLess(c_factor(256), 11.0)

    def test_outliers_score_higher_than_inliers(self) -> None:
        rng = np.random.default_rng(11)
        X_inliers = rng.normal(loc=0.0, scale=1.0, size=(300, 6))
        X_outliers = rng.normal(loc=6.0, scale=0.5, size=(20, 6))

        det = IsolationForestDetector(
            n_estimators=100, max_samples=128, random_state=42
        ).fit(X_inliers)

        s_in = det.score(X_inliers)
        s_out = det.score(X_outliers)
        self.assertTrue(np.all((s_in > 0.0) & (s_in <= 1.0)))
        self.assertTrue(np.all((s_out > 0.0) & (s_out <= 1.0)))
        self.assertGreater(float(np.mean(s_out)), float(np.mean(s_in)) + 0.15)
        self.assertGreater(float(np.mean(det.predict(X_outliers))), 0.9)

    def test_correlates_with_sklearn(self) -> None:
        rng = np.random.default_rng(21)
        X_train = rng.normal(size=(250, 8))
        X_test = np.vstack(
            [rng.normal(size=(40, 8)), rng.normal(loc=4.5, size=(20, 8))]
        )

        mine = IsolationForestDetector(
            n_estimators=120, max_samples=256, random_state=42
        ).fit(X_train)
        sk = SklearnIsolationForest(
            n_estimators=120, max_samples=250, random_state=42
        ).fit(X_train)

        corr = float(np.corrcoef(mine.score(X_test), -sk.score_samples(X_test))[0, 1])
        self.assertGreater(corr, 0.85)


if __name__ == "__main__":
    unittest.main()
