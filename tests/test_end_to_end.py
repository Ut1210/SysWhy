"""End-to-end tests for windowing, ensemble consensus, culprit attribution, and eval."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from eval.metrics import evaluate_detector_suite
from eval.plots import plot_roc_and_pr, plot_score_timeline
from syswhy.collector.platform_adapter import COMMON_FEATURES
from syswhy.collector.sampler import SystemSample
from syswhy.explain.culprit import attribute_culprit_processes
from syswhy.explain.narrator import narrate_alert
from syswhy.features.windowing import build_windows_from_samples
from syswhy.models.ensemble import SysWhyEnsemble
from syswhy.pipeline import explain_window


def _make_sample(
    ts: float,
    cpu: float,
    mem: float,
    disk_write_total: float,
    procs: list[dict[str, object]],
) -> SystemSample:
    return SystemSample(
        timestamp=ts,
        system_raw={
            "timestamp": ts,
            "cpu_percent": cpu,
            "cpu_user_pct": cpu * 0.75,
            "cpu_system_pct": cpu * 0.25,
            "ctx_switches": ts * 2500.0,
            "interrupts": ts * 1200.0,
            "mem_used_pct": mem,
            "mem_available_mb": 8192.0 * (1.0 - mem / 100.0),
            "swap_used_pct": 4.0,
            "disk_read_bytes": ts * 1024.0 * 1024.0,
            "disk_write_bytes": disk_write_total,
            "net_sent_bytes": ts * 20000.0,
            "net_recv_bytes": ts * 35000.0,
            "proc_count": float(len(procs) + 120),
            "thread_count": 1400.0,
        },
        processes=procs,
    )


class TestEndToEndPipeline(unittest.TestCase):
    def test_ensemble_explain_and_evaluate(self) -> None:
        rng = np.random.default_rng(7)
        base_samples: list[SystemSample] = []
        disk_bytes = 0.0
        for i in range(180):
            ts = 1000.0 + i
            disk_bytes += 1.0 * 1024 * 1024
            base_samples.append(
                _make_sample(
                    ts=ts,
                    cpu=15.0 + rng.normal(0.0, 2.0),
                    mem=42.0 + rng.normal(0.0, 0.5),
                    disk_write_total=disk_bytes,
                    procs=[
                        {"pid": 100, "name": "idle_app.exe", "cpu_percent": 3.0, "rss_mb": 120.0, "read_bytes": 0.0, "write_bytes": 0.0, "num_threads": 4},
                    ],
                )
            )

        _, X_base, feat_names, _ = build_windows_from_samples(
            base_samples, window_size_sec=30.0, step_sec=5.0, feature_names=COMMON_FEATURES
        )
        ensemble = SysWhyEnsemble(feature_names=feat_names).fit(X_base)

        # Build an evaluation run with a synthetic memory leak fault in [2070, 2120].
        eval_samples: list[SystemSample] = []
        disk_bytes = 0.0
        for i in range(160):
            ts = 2000.0 + i
            disk_bytes += 1.0 * 1024 * 1024
            in_fault = 70 <= i <= 120
            mem = 42.0 + (0.9 * (i - 70) if in_fault else 0.0) + rng.normal(0.0, 0.4)
            leaker_rss = 150.0 + (45.0 * (i - 70) if in_fault else 0.0)
            eval_samples.append(
                _make_sample(
                    ts=ts,
                    cpu=15.0 + rng.normal(0.0, 2.0),
                    mem=mem,
                    disk_write_total=disk_bytes,
                    procs=[
                        {"pid": 100, "name": "idle_app.exe", "cpu_percent": 3.0, "rss_mb": 120.0, "read_bytes": 0.0, "write_bytes": 0.0, "num_threads": 4},
                        {"pid": 4121, "name": "leaker.exe", "cpu_percent": 12.0, "rss_mb": leaker_rss, "read_bytes": 0.0, "write_bytes": 0.0, "num_threads": 2},
                    ],
                )
            )

        ts_eval, X_eval, _, proc_slices = build_windows_from_samples(
            eval_samples, window_size_sec=30.0, step_sec=5.0, feature_names=COMMON_FEATURES
        )
        intervals = [
            {
                "scenario": "mem_leak",
                "start_ts": 2070.0,
                "end_ts": 2120.0,
                "expected_features": ["mem_used_pct", "mem_available_mb"],
            }
        ]
        summary_df, scenario_df = evaluate_detector_suite(
            ts_eval, X_eval, intervals, ensemble, proc_slices=proc_slices
        )

        consensus_row = summary_df[summary_df["detector"] == "consensus_2of3"].iloc[0]
        self.assertGreater(consensus_row["f1"], 0.7)
        self.assertTrue(bool(scenario_df.iloc[0]["consensus_detected"]))
        self.assertTrue(bool(scenario_df.iloc[0]["expected_feature_hit"]))
        self.assertIn("leaker.exe", str(scenario_df.iloc[0]["top_culprit"]))

        # Verify narrative & plotting cleanly.
        pred = ensemble.evaluate(X_eval)
        alert_idx = int(np.flatnonzero(pred.consensus_flags)[-1])
        alert = explain_window(
            ensemble=ensemble,
            x=X_eval[alert_idx],
            timestamp=float(ts_eval[alert_idx]),
            process_snapshots=proc_slices[alert_idx],
            pred=pred,
            row_idx=alert_idx,
        )
        self.assertIn("leaker.exe", alert.narrative)
        self.assertIn("4121", alert.narrative)

        with tempfile.TemporaryDirectory() as tmp:
            t_path = plot_score_timeline(ts_eval, ensemble, X_eval, intervals, Path(tmp) / "timeline.png")
            r_path = plot_roc_and_pr(
                (ts_eval >= 2070.0) & (ts_eval <= 2120.0),
                ensemble,
                X_eval,
                Path(tmp) / "roc_pr.png",
            )
            self.assertTrue(t_path.exists() and t_path.stat().st_size > 0)
            self.assertTrue(r_path.exists() and r_path.stat().st_size > 0)

    def test_culprit_and_narrator_directly(self) -> None:
        snaps = [
            [{"pid": 1, "name": "python.exe", "cpu_percent": 2.0, "rss_mb": 100.0, "read_bytes": 0.0, "write_bytes": 0.0, "num_threads": 2}],
            [{"pid": 1, "name": "python.exe", "cpu_percent": 4.0, "rss_mb": 1943.2, "read_bytes": 0.0, "write_bytes": 0.0, "num_threads": 2}],
        ]
        culprits = attribute_culprit_processes("mem_used_pct", snaps)
        self.assertEqual(culprits[0].pid, 1)
        self.assertGreater(culprits[0].delta_value, 1800.0)


if __name__ == "__main__":
    unittest.main()
