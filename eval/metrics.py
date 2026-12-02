"""Precision, recall, F1, time-to-detect, and explanation hit-rate evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from syswhy.collector.platform_adapter import COMMON_FEATURES
from syswhy.collector.storage import load_process_snapshots_jsonl, load_samples_csv
from syswhy.config import PROJECT_ROOT, load_config
from syswhy.explain.contributions import explain_pca_sample
from syswhy.explain.culprit import attribute_culprit_processes
from syswhy.features.windowing import build_windows_from_samples
from syswhy.models.ensemble import SysWhyEnsemble
from syswhy.pipeline import train_ensemble_from_samples


def compute_classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, float]:
    """Compute precision, recall, F1, and confusion counts."""
    yt = np.asarray(y_true, dtype=bool)
    yp = np.asarray(y_pred, dtype=bool)
    tp = int(np.sum(yt & yp))
    fp = int(np.sum(~yt & yp))
    fn = int(np.sum(yt & ~yp))
    tn = int(np.sum(~yt & ~yp))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
    }


def labels_from_intervals(
    timestamps: np.ndarray, intervals: list[dict[str, Any]]
) -> np.ndarray:
    """Return boolean ground-truth vector matching timestamps inside fault intervals."""
    y = np.zeros(timestamps.shape[0], dtype=bool)
    for iv in intervals:
        mask = (timestamps >= float(iv["start_ts"])) & (
            timestamps <= float(iv["end_ts"])
        )
        y |= mask
    return y


def compute_time_to_detect(
    timestamps: np.ndarray,
    y_pred: np.ndarray,
    intervals: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Measure seconds from each fault interval's start to first flagged window."""
    yp = np.asarray(y_pred, dtype=bool)
    results: list[dict[str, Any]] = []
    for iv in intervals:
        t0 = float(iv["start_ts"])
        t1 = float(iv["end_ts"])
        hits = np.flatnonzero(yp & (timestamps >= t0) & (timestamps <= t1))
        ttd = float(timestamps[hits[0]] - t0) if hits.size > 0 else None
        results.append(
            {
                "scenario": iv["scenario"],
                "detected": hits.size > 0,
                "time_to_detect_sec": ttd,
            }
        )
    return results


def evaluate_detector_suite(
    timestamps: np.ndarray,
    X: np.ndarray,
    intervals: list[dict[str, Any]],
    ensemble: SysWhyEnsemble,
    proc_slices: list[list[list[dict[str, Any]]]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate Z-score, PCA-Mahalanobis, Isolation Forest, and 2-of-3 consensus."""
    y_true = labels_from_intervals(timestamps, intervals)
    pred = ensemble.evaluate(X)

    detectors = {
        "zscore": pred.zscore_flags,
        "pca_mahalanobis": pred.pca_flags,
        "iforest": pred.iforest_flags,
        "consensus_2of3": pred.consensus_flags,
    }

    summary_rows: list[dict[str, Any]] = []
    for name, y_pred in detectors.items():
        m = compute_classification_metrics(y_true, y_pred)
        ttd_list = compute_time_to_detect(timestamps, y_pred, intervals)
        valid_ttds = [
            r["time_to_detect_sec"]
            for r in ttd_list
            if r["time_to_detect_sec"] is not None
        ]
        mean_ttd = float(np.mean(valid_ttds)) if valid_ttds else float("nan")
        summary_rows.append(
            {
                "detector": name,
                "precision": round(m["precision"], 4),
                "recall": round(m["recall"], 4),
                "f1": round(m["f1"], 4),
                "mean_ttd_sec": round(mean_ttd, 2) if not np.isnan(mean_ttd) else None,
                "scenarios_detected": f"{len(valid_ttds)}/{len(intervals)}",
            }
        )

    scenario_rows: list[dict[str, Any]] = []
    for iv in intervals:
        t0, t1 = float(iv["start_ts"]), float(iv["end_ts"])
        mask = (timestamps >= t0) & (timestamps <= t1)
        idx_hits = np.flatnonzero(mask & pred.consensus_flags)
        top_feature = None
        feature_hit = False
        culprit_name = None
        if idx_hits.size > 0:
            best_idx = int(idx_hits[np.argmax(pred.pca_scores[idx_hits])])
            expl = explain_pca_sample(
                ensemble.pca, X[best_idx], ensemble.feature_names, top_k=3
            )
            top_feats = expl["top_features"]
            if top_feats:
                top_feature = top_feats[0].feature
                feature_hit = top_feature in iv.get("expected_features", [])
            if proc_slices is not None and top_feature is not None:
                culprits = attribute_culprit_processes(
                    top_feature, proc_slices[best_idx], top_k=1
                )
                if culprits:
                    culprit_name = f"{culprits[0].name} ({culprits[0].pid})"

        ttd_val = float(timestamps[idx_hits[0]] - t0) if idx_hits.size > 0 else None
        scenario_rows.append(
            {
                "scenario": iv["scenario"],
                "consensus_detected": idx_hits.size > 0,
                "time_to_detect_sec": round(ttd_val, 2) if ttd_val is not None else None,
                "top_feature": top_feature,
                "expected_feature_hit": feature_hit,
                "top_culprit": culprit_name,
            }
        )

    return pd.DataFrame(summary_rows), pd.DataFrame(scenario_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SysWhy on a labeled run.")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--labeled", type=Path, required=True)
    args = parser.parse_args()

    cfg = load_config()
    col_cfg = cfg.get("collector", {})
    feature_names = list(cfg.get("features", {}).get("common", COMMON_FEATURES))

    base_samples = load_samples_csv(args.baseline)
    ensemble, _, _ = train_ensemble_from_samples(base_samples, cfg)

    eval_samples = load_samples_csv(args.labeled)
    proc_map = load_process_snapshots_jsonl(args.labeled.with_suffix(".procs.jsonl"))
    for s in eval_samples:
        s.processes = proc_map.get(s.timestamp, [])

    ts, X_eval, _, proc_slices = build_windows_from_samples(
        eval_samples,
        window_size_sec=float(col_cfg.get("window_size_sec", 30.0)),
        step_sec=float(col_cfg.get("window_step_sec", 5.0)),
        feature_names=feature_names,
    )
    with args.labeled.with_suffix(".labels.json").open("r", encoding="utf-8") as fh:
        intervals = json.load(fh)["intervals"]

    summary_df, scenario_df = evaluate_detector_suite(
        ts, X_eval, intervals, ensemble, proc_slices=proc_slices
    )
    out_dir = PROJECT_ROOT / cfg["paths"]["eval_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_dir / "detector_metrics.csv", index=False)
    scenario_df.to_csv(out_dir / "scenario_explanations.csv", index=False)
    print("\n=== Detector Summary ===")
    print(summary_df.to_string(index=False))
    print("\n=== Scenario Explanation Hit Check ===")
    print(scenario_df.to_string(index=False))


if __name__ == "__main__":
    main()
