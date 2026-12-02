"""Cross-platform adapter normalizing Windows and Linux psutil differences.

Swap-in/swap-out counters (`swap_memory().sin/sout`) are always 0 on Windows,
and load averages (`os.getloadavg`) differ from Windows semantics, so the shared
detector feature vector uses only metrics reliably available on both OSes.
"""

from __future__ import annotations

import os
import platform
import time
from typing import TYPE_CHECKING, Any

try:
    import psutil
except ImportError:  # pragma: no cover - deferred until live collection
    psutil = None  # type: ignore[assignment]

if TYPE_CHECKING:
    import psutil as psutil_types

COMMON_FEATURES: list[str] = [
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

LINUX_EXTRA_FEATURES: list[str] = [
    "swap_sin_mb_s",
    "swap_sout_mb_s",
    "load_1m",
]


def get_os_name() -> str:
    """Return normalized OS identifier ('windows', 'linux', or lowercase sysname)."""
    return platform.system().lower()


def get_swap_rates_supported() -> bool:
    """Return True if psutil swap sin/sout counters are meaningful on this OS."""
    return get_os_name() == "linux"


def _require_psutil():
    if psutil is None:
        raise ImportError(
            "psutil is required for live telemetry collection. Install with `pip install -r requirements.txt`."
        )
    return psutil


def extract_system_counters() -> dict[str, Any]:
    """Read instantaneous and cumulative system metrics from psutil."""
    ps = _require_psutil()
    now = time.time()
    cpu_pct = float(ps.cpu_percent(interval=None))
    cpu_times = ps.cpu_times_percent(interval=None)
    cpu_stats = ps.cpu_stats()
    vm = ps.virtual_memory()
    sm = ps.swap_memory()
    disk = ps.disk_io_counters()
    net = ps.net_io_counters()

    pids = ps.pids()
    thread_total = 0
    for pid in pids:
        try:
            proc = ps.Process(pid)
            thread_total += proc.num_threads()
        except (ps.AccessDenied, ps.NoSuchProcess, ps.ZombieProcess):
            continue

    record: dict[str, Any] = {
        "timestamp": now,
        "cpu_percent": cpu_pct,
        "cpu_user_pct": float(getattr(cpu_times, "user", 0.0)),
        "cpu_system_pct": float(getattr(cpu_times, "system", 0.0)),
        "ctx_switches": float(cpu_stats.ctx_switches),
        "interrupts": float(cpu_stats.interrupts),
        "mem_used_pct": float(vm.percent),
        "mem_available_mb": float(vm.available) / (1024.0 * 1024.0),
        "swap_used_pct": float(sm.percent),
        "disk_read_bytes": float(disk.read_bytes) if disk is not None else 0.0,
        "disk_write_bytes": float(disk.write_bytes) if disk is not None else 0.0,
        "net_sent_bytes": float(net.bytes_sent) if net is not None else 0.0,
        "net_recv_bytes": float(net.bytes_recv) if net is not None else 0.0,
        "proc_count": float(len(pids)),
        "thread_count": float(thread_total),
    }

    if get_swap_rates_supported():
        record["swap_sin_bytes"] = float(sm.sin)
        record["swap_sout_bytes"] = float(sm.sout)
        if hasattr(os, "getloadavg"):
            record["load_1m"] = float(os.getloadavg()[0])

    return record


def extract_process_snapshot(
    limit: int = 25,
    cached_procs: dict[int, Any] | None = None,
) -> list[dict[str, Any]]:
    """Capture per-process resource snapshots, skipping protected processes.

    Passing a persistent ``cached_procs`` map preserves psutil's internal CPU
    delta state across calls so ``cpu_percent`` reflects recent activity.
    """
    ps = _require_psutil()
    rows: list[dict[str, Any]] = []
    seen_pids: set[int] = set()
    cache = cached_procs if cached_procs is not None else {}

    for pid in ps.pids():
        seen_pids.add(pid)
        proc = cache.get(pid)
        if proc is None:
            try:
                proc = ps.Process(pid)
                # Prime CPU measurement; first call returns 0.0.
                proc.cpu_percent(interval=None)
                cache[pid] = proc
            except (ps.AccessDenied, ps.NoSuchProcess, ps.ZombieProcess):
                continue

        try:
            with proc.oneshot():
                name = proc.name()
                cpu_pct = float(proc.cpu_percent(interval=None))
                mem_info = proc.memory_info()
                rss_mb = float(mem_info.rss) / (1024.0 * 1024.0)
                num_threads = int(proc.num_threads())
                create_time = float(proc.create_time())
                try:
                    io = proc.io_counters()
                    read_bytes = float(io.read_bytes)
                    write_bytes = float(io.write_bytes)
                except (ps.AccessDenied, AttributeError, NotImplementedError):
                    read_bytes = 0.0
                    write_bytes = 0.0
        except (ps.AccessDenied, ps.NoSuchProcess, ps.ZombieProcess):
            cache.pop(pid, None)
            continue

        rows.append(
            {
                "pid": int(pid),
                "name": name,
                "cpu_percent": cpu_pct,
                "rss_mb": rss_mb,
                "read_bytes": read_bytes,
                "write_bytes": write_bytes,
                "num_threads": num_threads,
                "create_time": create_time,
            }
        )

    # Prune dead PIDs from cache.
    for stale_pid in list(cache.keys()):
        if stale_pid not in seen_pids:
            cache.pop(stale_pid, None)

    # Keep all processes or top N by composite activity while preserving new spawns.
    if limit > 0 and len(rows) > limit:
        rows.sort(
            key=lambda r: (
                r["cpu_percent"] + r["rss_mb"] * 0.05 + (r["read_bytes"] + r["write_bytes"]) / 1e7
            ),
            reverse=True,
        )
        rows = rows[:limit]
    return rows
