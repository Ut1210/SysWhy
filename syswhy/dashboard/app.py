"""Streamlit dashboard for live SysWhy monitoring and offline labeled replay."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import streamlit as st

from syswhy.collector.platform_adapter import COMMON_FEATURES
from syswhy.collector.sampler import SystemSampler
from syswhy.collector.storage import (
    load_process_snapshots_jsonl,
    load_samples_csv,
)
from syswhy.config import PROJECT_ROOT, load_config
from syswhy.features.windowing import RollingWindowAggregator, build_windows_from_samples
from syswhy.pipeline import AlertRecord, explain_window, train_ensemble_from_samples


def _render_alert_detail(alert: AlertRecord) -> None:
    st.markdown(f"**{alert.narrative}**")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Consensus Votes", f"{alert.votes}/3")
    c2.metric("Z-Score", f"{alert.zscore_score:.2f}")
    c3.metric("PCA (D2/Q norm)", f"{alert.pca_score:.2f}")
    c4.metric("Isolation Forest", f"{alert.iforest_score:.3f}")

    top_feats = alert.explanation.get("top_features", [])
    if top_feats:
        df_contrib = pd.DataFrame(
            [
                {
                    "Feature": fc.feature,
                    "Share (%)": round(fc.share_pct, 2),
                    "Direction": fc.direction,
                }
                for fc in top_feats
            ]
        ).set_index("Feature")
        st.subheader(f"Feature Contributions ({alert.explanation.get('mode', 'PCA')})")
        st.bar_chart(df_contrib["Share (%)"])

    if alert.culprits:
        df_culp = pd.DataFrame(
            [
                {
                    "PID": c.pid,
                    "Process": c.name,
                    "Metric": c.metric_label,
                    "Delta": round(c.delta_value, 2),
                    "Current": round(c.current_value, 2),
                    "Unit": c.unit,
                }
                for c in alert.culprits
            ]
        )
        st.subheader("Top Culprit Processes")
        st.dataframe(df_culp, use_container_width=True)


def main() -> None:
    st.set_page_config(page_title="SysWhy Anomaly Detector", layout="wide")
    st.title("SysWhy: Explainable System Anomaly Detector")
    config = load_config()
    col_cfg = config.get("collector", {})
    explain_cfg = config.get("explain", {})
    feature_names = list(config.get("features", {}).get("common", COMMON_FEATURES))

    mode = st.sidebar.radio("Mode", ["Replay Recorded Run", "Live Monitor"])

    if mode == "Replay Recorded Run":
        raw_dir = PROJECT_ROOT / config["paths"]["raw_dir"]
        labeled_dir = PROJECT_ROOT / config["paths"]["labeled_dir"]
        baseline_files = sorted(raw_dir.glob("*.csv")) if raw_dir.exists() else []
        labeled_files = sorted(labeled_dir.glob("*.csv")) if labeled_dir.exists() else []

        if not baseline_files or not labeled_files:
            st.info(
                "No baseline or labeled runs found yet. Run `python -m inject.run_scenarios` "
                "or collect baseline CSVs in `data/raw/` first."
            )
            return

        base_choice = st.sidebar.selectbox(
            "Baseline CSV", baseline_files, format_func=lambda p: p.name
        )
        eval_choice = st.sidebar.selectbox(
            "Target Run CSV", labeled_files, format_func=lambda p: p.name
        )

        baseline_samples = load_samples_csv(base_choice)
        ensemble, _, _ = train_ensemble_from_samples(baseline_samples, config)

        target_samples = load_samples_csv(eval_choice)
        proc_jsonl = eval_choice.with_suffix(".procs.jsonl")
        proc_map = load_process_snapshots_jsonl(proc_jsonl)
        for s in target_samples:
            s.processes = proc_map.get(s.timestamp, [])

        ts, X_eval, _, proc_slices = build_windows_from_samples(
            target_samples,
            window_size_sec=float(col_cfg.get("window_size_sec", 30.0)),
            step_sec=float(col_cfg.get("window_step_sec", 5.0)),
            feature_names=feature_names,
        )
        if X_eval.shape[0] == 0:
            st.warning("Selected run has too few samples to form a rolling window.")
            return

        pred = ensemble.evaluate(X_eval)
        rel_t = ts - ts[0]
        timeline_df = pd.DataFrame(
            {
                "t_sec": rel_t,
                "Z-Score (norm)": pred.zscore_scores / max(ensemble.zscore.threshold_ or 1.0, 1e-9),
                "PCA-Mahal (norm)": pred.pca_scores / max(ensemble.pca.threshold_ or 1.0, 1e-9),
                "Isolation Forest (norm)": pred.iforest_scores / max(ensemble.iforest.threshold_ or 1.0, 1e-9),
                "Consensus Alert": pred.consensus_flags.astype(int),
            }
        ).set_index("t_sec")

        st.subheader("Normalized Detector Score Timeline (> 1.0 exceeds 99th-pct baseline)")
        st.line_chart(timeline_df[["Z-Score (norm)", "PCA-Mahal (norm)", "Isolation Forest (norm)"]])

        labels_json = eval_choice.with_suffix(".labels.json")
        if labels_json.exists():
            with labels_json.open("r", encoding="utf-8") as fh:
                meta = json.load(fh)
            st.caption(f"Injected scenarios: {meta.get('intervals', [])}")

        alert_indices = np.flatnonzero(pred.consensus_flags)
        st.subheader(f"Consensus Alerts ({len(alert_indices)} windows flagged)")
        if len(alert_indices) == 0:
            st.success("No consensus anomalies detected in this run.")
            return

        alerts: list[AlertRecord] = [
            explain_window(
                ensemble=ensemble,
                x=X_eval[idx],
                timestamp=float(ts[idx]),
                process_snapshots=proc_slices[idx],
                pred=pred,
                row_idx=int(idx),
                window_sec=float(col_cfg.get("window_size_sec", 30.0)),
                top_k_features=int(explain_cfg.get("top_k_features", 3)),
                top_k_processes=int(explain_cfg.get("top_k_processes", 3)),
            )
            for idx in alert_indices
        ]

        selected = st.selectbox(
            "Inspect Alert",
            range(len(alerts)),
            format_func=lambda i: f"t+{alerts[i].timestamp - ts[0]:.1f}s | {alerts[i].narrative[:80]}",
        )
        _render_alert_detail(alerts[selected])

    else:
        raw_dir = PROJECT_ROOT / config["paths"]["raw_dir"]
        baseline_files = sorted(raw_dir.glob("*.csv")) if raw_dir.exists() else []
        if not baseline_files:
            st.warning("Collect a clean baseline CSV in `data/raw/` before live monitoring.")
            return

        base_choice = st.sidebar.selectbox(
            "Baseline CSV", baseline_files, format_func=lambda p: p.name
        )
        n_ticks = st.sidebar.slider("Live capture ticks", 15, 120, 30)
        if st.button("Start Live Capture"):
            baseline_samples = load_samples_csv(base_choice)
            ensemble, _, _ = train_ensemble_from_samples(baseline_samples, config)
            sampler = SystemSampler(
                top_processes=int(col_cfg.get("top_processes_per_sample", 25))
            )
            agg = RollingWindowAggregator(
                window_size_sec=float(col_cfg.get("window_size_sec", 30.0)),
                feature_names=feature_names,
            )

            chart_placeholder = st.empty()
            alert_placeholder = st.empty()
            rows = []
            alerts: list[AlertRecord] = []
            interval = float(col_cfg.get("sample_interval_sec", 1.0))

            for _ in range(n_ticks):
                sample = sampler.sample_once()
                rec = agg.push(sample)
                if rec is not None:
                    pred = ensemble.evaluate(rec.vector)
                    rows.append(
                        {
                            "Z-Score": float(pred.zscore_scores[0]),
                            "PCA-Mahal": float(pred.pca_scores[0]),
                            "IForest": float(pred.iforest_scores[0]),
                            "Votes": int(pred.votes[0]),
                        }
                    )
                    chart_placeholder.line_chart(pd.DataFrame(rows)[["Z-Score", "PCA-Mahal", "IForest"]])
                    if bool(pred.consensus_flags[0]):
                        alert = explain_window(
                            ensemble=ensemble,
                            x=rec.vector,
                            timestamp=rec.timestamp,
                            process_snapshots=rec.process_snapshots,
                            pred=pred,
                            row_idx=0,
                            window_sec=float(col_cfg.get("window_size_sec", 30.0)),
                        )
                        alerts.append(alert)
                        with alert_placeholder.container():
                            _render_alert_detail(alerts[-1])
                time.sleep(interval)


if __name__ == "__main__":
    main()
