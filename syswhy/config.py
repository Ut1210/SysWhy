"""Configuration loader for SysWhy."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"

COMMON_FEATURES_DEFAULT = [
    "cpu_percent",
    "cpu_user_pct",
    "cpu_system_pct",
    "ctx_switches_s",
    "interrupts_s",
    "mem_used_pct",
    "mem_available_mb",
    "swap_used_pct",
    "disk_read_mb_s",
    "disk_write_mb_s",
    "net_sent_mb_s",
    "net_recv_mb_s",
    "proc_count",
    "thread_count",
]


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration, falling back to safe defaults if missing."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.exists():
        return {
            "collector": {
                "sample_interval_sec": 1.0,
                "window_size_sec": 30.0,
                "window_step_sec": 5.0,
                "top_processes_per_sample": 25,
            },
            "features": {"common": list(COMMON_FEATURES_DEFAULT)},
            "models": {
                "threshold_percentile": 99.0,
                "consensus_min_votes": 2,
                "pca": {"variance_retained": 0.95, "min_eigenvalue": 1.0e-6},
                "isolation_forest": {
                    "n_estimators": 100,
                    "max_samples": 256,
                    "random_state": 42,
                },
            },
            "explain": {"top_k_features": 3, "top_k_processes": 3},
            "paths": {
                "raw_dir": "data/raw",
                "labeled_dir": "data/labeled",
                "eval_dir": "eval/output",
            },
        }
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)
