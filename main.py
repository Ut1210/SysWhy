"""SysWhy command-line interface."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from eval.compare_sklearn import (
    compare_iforest_with_sklearn,
    compare_pca_with_sklearn,
    singularity_experiment,
)
from eval.metrics import evaluate_detector_suite, labels_from_intervals
from eval.plots import plot_roc_and_pr, plot_score_timeline
import numpy as np

from syswhy.collector.platform_adapter import COMMON_FEATURES
from syswhy.collector.sampler import SystemSampler
from syswhy.collector.storage import (
    load_process_snapshots_jsonl,
    load_samples_csv,
    save_process_snapshots_jsonl,
    save_samples_csv,
)
from syswhy.config import PROJECT_ROOT, load_config
from syswhy.features.windowing import RollingWindowAggregator, build_windows_from_samples
from syswhy.pipeline import explain_window, train_ensemble_from_samples


def cmd_collect(duration: float, out_path: Path | None) -> None:
    cfg = load_config()
    col_cfg = cfg["collector"]
    sampler = SystemSampler(top_processes=int(col_cfg["top_processes_per_sample"]))
    print(f"[SysWhy] Collecting baseline for {duration:.0f}s...")
    samples = sampler.collect(
        duration_sec=duration,
        interval_sec=float(col_cfg["sample_interval_sec"]),
    )
    target = out_path or (
        PROJECT_ROOT / cfg["paths"]["raw_dir"] / f"baseline_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    )
    save_samples_csv(samples, target)
    save_process_snapshots_jsonl(samples, target.with_suffix(".procs.jsonl"))
    print(f"[SysWhy] Saved {len(samples)} samples to {target}")


def cmd_monitor(baseline: Path, duration: float) -> None:
    cfg = load_config()
    col_cfg = cfg["collector"]
    feature_names = list(cfg["features"]["common"])
    base_samples = load_samples_csv(baseline)
    ensemble, _, _ = train_ensemble_from_samples(base_samples, cfg)

    sampler = SystemSampler(top_processes=int(col_cfg["top_processes_per_sample"]))
    agg = RollingWindowAggregator(
        window_size_sec=float(col_cfg["window_size_sec"]),
        feature_names=feature_names,
    )
    interval = float(col_cfg["sample_interval_sec"])
    end_t = time.monotonic() + duration
    print(f"[SysWhy] Monitoring live for {duration:.0f}s (Ctrl+C to stop)...")
    try:
        while time.monotonic() < end_t:
            sample = sampler.sample_once()
            rec = agg.push(sample)
            if rec is not None:
                pred = ensemble.evaluate(rec.vector)
                if bool(pred.consensus_flags[0]):
                    alert = explain_window(
                        ensemble=ensemble,
                        x=rec.vector,
                        timestamp=rec.timestamp,
                        process_snapshots=rec.process_snapshots,
                        pred=pred,
                        row_idx=0,
                        window_sec=float(col_cfg["window_size_sec"]),
                    )
                    print(f"[ALERT] {alert.narrative}")
                else:
                    print(
                        f"[OK] votes={int(pred.votes[0])}/3 "
                        f"z={pred.zscore_scores[0]:.2f} "
                        f"pca={pred.pca_scores[0]:.2f} "
                        f"if={pred.iforest_scores[0]:.3f}"
                    )
            time.sleep(interval)
    except KeyboardInterrupt:
        print("\n[SysWhy] Stopped.")


def cmd_eval(baseline: Path, labeled: Path) -> None:
    cfg = load_config()
    col_cfg = cfg["collector"]
    feature_names = list(cfg["features"]["common"])

    base_samples = load_samples_csv(baseline)
    ensemble, _, _ = train_ensemble_from_samples(base_samples, cfg)

    eval_samples = load_samples_csv(labeled)
    proc_map = load_process_snapshots_jsonl(labeled.with_suffix(".procs.jsonl"))
    for s in eval_samples:
        s.processes = proc_map.get(s.timestamp, [])

    ts, X_eval, _, proc_slices = build_windows_from_samples(
        eval_samples,
        window_size_sec=float(col_cfg["window_size_sec"]),
        step_sec=float(col_cfg["window_step_sec"]),
        feature_names=feature_names,
    )
    with labeled.with_suffix(".labels.json").open("r", encoding="utf-8") as fh:
        intervals = json.load(fh)["intervals"]

    summary_df, scenario_df = evaluate_detector_suite(
        ts, X_eval, intervals, ensemble, proc_slices=proc_slices
    )
    out_dir = PROJECT_ROOT / cfg["paths"]["eval_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_dir / "detector_metrics.csv", index=False)
    scenario_df.to_csv(out_dir / "scenario_explanations.csv", index=False)

    plot_score_timeline(ts, ensemble, X_eval, intervals, out_dir / "score_timeline.png")
    y_true = labels_from_intervals(ts, intervals)
    plot_roc_and_pr(y_true, ensemble, X_eval, out_dir / "roc_pr_curves.png")

    print("\n=== Detector Summary ===")
    print(summary_df.to_string(index=False))
    print("\n=== Scenario Explanations ===")
    print(scenario_df.to_string(index=False))
    print(f"\nSaved plots and tables to {out_dir}")


def cmd_compare() -> None:
    rng = np.random.default_rng(7)
    X_tr = rng.normal(size=(300, len(COMMON_FEATURES)))
    X_te = np.vstack(
        [
            rng.normal(size=(60, len(COMMON_FEATURES))),
            rng.normal(loc=4.0, size=(20, len(COMMON_FEATURES))),
        ]
    )
    print("PCA vs sklearn:", compare_pca_with_sklearn(X_tr, X_te))
    print("IForest vs sklearn:", compare_iforest_with_sklearn(X_tr, X_te))
    print("Singularity experiment (n < d):", singularity_experiment(n_features=14, n_samples=8))


def main() -> None:
    parser = argparse.ArgumentParser(description="SysWhy: Explainable System Anomaly Detector")
    sub = parser.add_subparsers(dest="command", required=True)

    p_col = sub.add_parser("collect", help="Collect clean baseline telemetry.")
    p_col.add_argument("--duration", type=float, default=120.0)
    p_col.add_argument("--out", type=Path, default=None)

    p_mon = sub.add_parser("monitor", help="Run live anomaly detection & narration.")
    p_mon.add_argument("--baseline", type=Path, required=True)
    p_mon.add_argument("--duration", type=float, default=60.0)

    p_ev = sub.add_parser("eval", help="Evaluate detectors & generate plots on a labeled run.")
    p_ev.add_argument("--baseline", type=Path, required=True)
    p_ev.add_argument("--labeled", type=Path, required=True)

    sub.add_parser("compare", help="Run sklearn comparison and n < d singularity check.")
    sub.add_parser("dashboard", help="Launch the Streamlit dashboard.")

    args = parser.parse_args()
    if args.command == "collect":
        cmd_collect(args.duration, args.out)
    elif args.command == "monitor":
        cmd_monitor(args.baseline, args.duration)
    elif args.command == "eval":
        cmd_eval(args.baseline, args.labeled)
    elif args.command == "compare":
        cmd_compare()
    elif args.command == "dashboard":
        app_path = PROJECT_ROOT / "syswhy" / "dashboard" / "app.py"
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_path)], check=False)


if __name__ == "__main__":
    main()
