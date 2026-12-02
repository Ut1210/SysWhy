"""Evaluation plots: score timelines with shaded faults and ROC/PR curves."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_curve

from syswhy.models.ensemble import SysWhyEnsemble


def plot_score_timeline(
    timestamps: np.ndarray,
    ensemble: SysWhyEnsemble,
    X: np.ndarray,
    intervals: list[dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Plot normalized detector scores over time with fault windows shaded."""
    pred = ensemble.evaluate(X)
    rel_t = timestamps - timestamps[0]

    fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
    series = [
        ("Z-Score / threshold", pred.zscore_scores / max(ensemble.zscore.threshold_ or 1.0, 1e-9)),
        ("PCA-Mahalanobis / threshold", pred.pca_scores / max(ensemble.pca.threshold_ or 1.0, 1e-9)),
        ("Isolation Forest / threshold", pred.iforest_scores / max(ensemble.iforest.threshold_ or 1.0, 1e-9)),
        ("Consensus Votes (0-3)", pred.votes.astype(float)),
    ]

    for ax, (title, vals) in zip(axes, series):
        ax.plot(rel_t, vals, linewidth=1.4)
        threshold_line = 2.0 if "Votes" in title else 1.0
        ax.axhline(threshold_line, color="red", linestyle="--", linewidth=1.0, label="Threshold")
        for iv in intervals:
            s0 = float(iv["start_ts"]) - timestamps[0]
            s1 = float(iv["end_ts"]) - timestamps[0]
            ax.axvspan(s0, s1, color="orange", alpha=0.22)
        ax.set_ylabel(title, fontsize=9)
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel("Time since start (s)")
    fig.suptitle("SysWhy Detector Scores with Injected Fault Intervals Shaded")
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_roc_and_pr(
    y_true: np.ndarray,
    ensemble: SysWhyEnsemble,
    X: np.ndarray,
    output_path: str | Path,
) -> Path:
    """Plot ROC and Precision-Recall curves for each detector and consensus vote."""
    pred = ensemble.evaluate(X)
    scores_map = {
        "Z-Score": pred.zscore_scores,
        "PCA-Mahalanobis": pred.pca_scores,
        "Isolation Forest": pred.iforest_scores,
        "Consensus Votes": pred.votes.astype(float),
    }

    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11, 4.8))
    for label, s in scores_map.items():
        if len(np.unique(y_true)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_true, s)
        roc_auc = auc(fpr, tpr)
        ax_roc.plot(fpr, tpr, label=f"{label} (AUC={roc_auc:.3f})")

        prec, rec, _ = precision_recall_curve(y_true, s)
        pr_auc = auc(rec, prec)
        ax_pr.plot(rec, prec, label=f"{label} (AUC={pr_auc:.3f})")

    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax_roc.set_title("ROC Curves")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend(fontsize=8)
    ax_roc.grid(alpha=0.3)

    ax_pr.set_title("Precision-Recall Curves")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.legend(fontsize=8)
    ax_pr.grid(alpha=0.3)

    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
