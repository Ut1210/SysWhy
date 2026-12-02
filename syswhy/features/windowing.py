"""Rolling window feature aggregation and counter-to-rate conversion."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from syswhy.collector.platform_adapter import COMMON_FEATURES
from syswhy.collector.sampler import SystemSample

BYTES_PER_MB = 1024.0 * 1024.0


@dataclass
class WindowedRecord:
    """Feature vector aggregated over one rolling window."""

    timestamp: float
    vector: np.ndarray
    feature_names: list[str]
    process_snapshots: list[list[dict[str, Any]]] = field(default_factory=list)


def compute_counter_rates(
    prev_raw: dict[str, Any], curr_raw: dict[str, Any]
) -> dict[str, float]:
    """Convert raw cumulative counters between two samples into per-second rates."""
    dt = max(float(curr_raw["timestamp"]) - float(prev_raw["timestamp"]), 1.0e-3)

    def rate(key: str, scale: float = 1.0) -> float:
        delta = float(curr_raw.get(key, 0.0)) - float(prev_raw.get(key, 0.0))
        return max(delta, 0.0) / (dt * scale)

    rates: dict[str, float] = {
        "cpu_percent": float(curr_raw.get("cpu_percent", 0.0)),
        "cpu_user_pct": float(curr_raw.get("cpu_user_pct", 0.0)),
        "cpu_system_pct": float(curr_raw.get("cpu_system_pct", 0.0)),
        "ctx_switches_s": rate("ctx_switches"),
        "interrupts_s": rate("interrupts"),
        "mem_used_pct": float(curr_raw.get("mem_used_pct", 0.0)),
        "mem_available_mb": float(curr_raw.get("mem_available_mb", 0.0)),
        "swap_used_pct": float(curr_raw.get("swap_used_pct", 0.0)),
        "disk_read_mb_s": rate("disk_read_bytes", BYTES_PER_MB),
        "disk_write_mb_s": rate("disk_write_bytes", BYTES_PER_MB),
        "net_sent_mb_s": rate("net_sent_bytes", BYTES_PER_MB),
        "net_recv_mb_s": rate("net_recv_bytes", BYTES_PER_MB),
        "proc_count": float(curr_raw.get("proc_count", 0.0)),
        "thread_count": float(curr_raw.get("thread_count", 0.0)),
    }

    if "swap_sin_bytes" in curr_raw and "swap_sin_bytes" in prev_raw:
        rates["swap_sin_mb_s"] = rate("swap_sin_bytes", BYTES_PER_MB)
        rates["swap_sout_mb_s"] = rate("swap_sout_bytes", BYTES_PER_MB)
    if "load_1m" in curr_raw:
        rates["load_1m"] = float(curr_raw["load_1m"])

    return rates


class RollingWindowAggregator:
    """Maintains a rolling window of rate records and emits mean feature vectors."""

    def __init__(
        self,
        window_size_sec: float = 30.0,
        feature_names: list[str] | None = None,
    ) -> None:
        self.window_size_sec = float(window_size_sec)
        self.feature_names = list(feature_names or COMMON_FEATURES)
        self._prev_sample: SystemSample | None = None
        self._buffer: deque[tuple[float, dict[str, float], list[dict[str, Any]]]] = deque()

    def push(self, sample: SystemSample) -> WindowedRecord | None:
        """Ingest a raw sample; return a WindowedRecord once rates are available."""
        if self._prev_sample is None:
            self._prev_sample = sample
            return None

        rates = compute_counter_rates(self._prev_sample.system_raw, sample.system_raw)
        self._prev_sample = sample
        self._buffer.append((sample.timestamp, rates, sample.processes))

        cutoff = sample.timestamp - self.window_size_sec
        while len(self._buffer) > 1 and self._buffer[0][0] < cutoff:
            self._buffer.popleft()

        matrix = np.array(
            [[entry[1].get(name, 0.0) for name in self.feature_names] for entry in self._buffer],
            dtype=np.float64,
        )
        mean_vec = np.mean(matrix, axis=0)
        return WindowedRecord(
            timestamp=sample.timestamp,
            vector=mean_vec,
            feature_names=self.feature_names,
            process_snapshots=[entry[2] for entry in self._buffer],
        )


def build_windows_from_samples(
    samples: list[SystemSample],
    window_size_sec: float = 30.0,
    step_sec: float = 5.0,
    feature_names: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str], list[list[list[dict[str, Any]]]]]:
    """Convert raw samples into an array of rolling-window feature vectors.

    Returns ``(timestamps, X, feature_names, window_process_slices)``.
    """
    names = list(feature_names or COMMON_FEATURES)
    aggregator = RollingWindowAggregator(
        window_size_sec=window_size_sec,
        feature_names=names,
    )

    timestamps: list[float] = []
    vectors: list[np.ndarray] = []
    proc_slices: list[list[list[dict[str, Any]]]] = []
    last_emit_ts: float | None = None

    for sample in samples:
        rec = aggregator.push(sample)
        if rec is None:
            continue
        if last_emit_ts is None or (rec.timestamp - last_emit_ts) >= step_sec - 1.0e-6:
            timestamps.append(rec.timestamp)
            vectors.append(rec.vector)
            proc_slices.append(rec.process_snapshots)
            last_emit_ts = rec.timestamp

    if not vectors:
        return (
            np.empty(0, dtype=np.float64),
            np.empty((0, len(names)), dtype=np.float64),
            names,
            [],
        )

    return (
        np.asarray(timestamps, dtype=np.float64),
        np.vstack(vectors),
        names,
        proc_slices,
    )
