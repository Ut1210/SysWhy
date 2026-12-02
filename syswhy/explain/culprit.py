"""Culprit process attribution from per-process changes over an alert window."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class CulpritProcess:
    """Candidate culprit process ranked by change in the alert's top feature."""

    pid: int
    name: str
    metric_label: str
    delta_value: float
    current_value: float
    unit: str


# Maps system-level feature names to per-process snapshot keys and display units.
FEATURE_TO_PROCESS_METRIC: dict[str, tuple[str, str, str]] = {
    "cpu_percent": ("cpu_percent", "CPU", "%"),
    "cpu_user_pct": ("cpu_percent", "CPU", "%"),
    "cpu_system_pct": ("cpu_percent", "CPU", "%"),
    "ctx_switches_s": ("cpu_percent", "CPU", "%"),
    "interrupts_s": ("cpu_percent", "CPU", "%"),
    "mem_used_pct": ("rss_mb", "RSS memory", "MB"),
    "mem_available_mb": ("rss_mb", "RSS memory", "MB"),
    "swap_used_pct": ("rss_mb", "RSS memory", "MB"),
    "disk_read_mb_s": ("read_bytes", "Disk read", "MB"),
    "disk_write_mb_s": ("write_bytes", "Disk write", "MB"),
    "proc_count": ("num_threads", "process spawn/threads", "count"),
    "thread_count": ("num_threads", "threads", "threads"),
}


def attribute_culprit_processes(
    top_feature: str,
    process_snapshots: list[list[dict[str, Any]]],
    top_k: int = 3,
) -> list[CulpritProcess]:
    """Rank processes by how much the top contributing metric changed over the window.

    ``process_snapshots`` is a chronological list of process snapshot lists
    captured across the alert window.
    """
    if not process_snapshots:
        return []

    non_empty = [snap for snap in process_snapshots if snap]
    if not non_empty:
        return []

    first_snap = {int(p["pid"]): p for p in non_empty[0]}
    last_snap = non_empty[-1]

    proc_key, metric_label, unit = FEATURE_TO_PROCESS_METRIC.get(
        top_feature, ("cpu_percent", "CPU", "%")
    )

    # Special handling when process count bursts: highlight newly appeared / most active names.
    if top_feature == "proc_count":
        first_pids = set(first_snap.keys())
        new_procs = [p for p in last_snap if int(p["pid"]) not in first_pids]
        pool = new_procs if new_procs else last_snap
        ranked_raw = sorted(
            pool,
            key=lambda p: (float(p.get("cpu_percent", 0.0)) + float(p.get("num_threads", 0))),
            reverse=True,
        )[:top_k]
        return [
            CulpritProcess(
                pid=int(p["pid"]),
                name=str(p.get("name", "unknown")),
                metric_label="spawned/active",
                delta_value=float(len(new_procs)) if new_procs else 1.0,
                current_value=float(p.get("cpu_percent", 0.0)),
                unit="procs",
            )
            for p in ranked_raw
        ]

    candidates: list[CulpritProcess] = []
    # Track per-PID first and peak values across all snapshots in the window
    # so short spikes or processes that release resources mid-window are still caught.
    pid_history: dict[int, list[float]] = {}
    for snap in non_empty:
        for p in snap:
            pid = int(p["pid"])
            val = float(p.get(proc_key, 0.0))
            pid_history.setdefault(pid, []).append(val)

    for proc in last_snap:
        pid = int(proc["pid"])
        name = str(proc.get("name", "unknown"))
        curr_raw = float(proc.get(proc_key, 0.0))
        prev_raw = float(first_snap.get(pid, {}).get(proc_key, 0.0))
        hist = pid_history.get(pid, [curr_raw])
        peak_raw = max(hist)

        if proc_key in ("read_bytes", "write_bytes"):
            curr_val = curr_raw / (1024.0 * 1024.0)
            prev_val = prev_raw / (1024.0 * 1024.0)
            peak_val = peak_raw / (1024.0 * 1024.0)
            delta = max(curr_val - prev_val, peak_val - prev_val, 0.0)
        elif proc_key == "cpu_percent":
            curr_val = max(curr_raw, peak_raw)
            delta = max(curr_raw - prev_raw, peak_raw - prev_raw, curr_val)
        else:
            curr_val = curr_raw
            delta = max(curr_raw - prev_raw, peak_raw - prev_raw, peak_raw - min(hist))

        candidates.append(
            CulpritProcess(
                pid=pid,
                name=name,
                metric_label=metric_label,
                delta_value=float(delta),
                current_value=float(curr_val),
                unit=unit,
            )
        )

    candidates.sort(key=lambda c: (c.delta_value, c.current_value), reverse=True)
    return candidates[:top_k]
