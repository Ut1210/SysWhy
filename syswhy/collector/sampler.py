"""Periodic psutil sampler for system and per-process telemetry."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Callable

from .platform_adapter import (
    _require_psutil,
    extract_process_snapshot,
    extract_system_counters,
)


@dataclass
class SystemSample:
    """Single point-in-time telemetry sample."""

    timestamp: float
    system_raw: dict[str, Any]
    processes: list[dict[str, Any]] = field(default_factory=list)


class SystemSampler:
    """Stateful sampler that preserves psutil CPU delta state across intervals."""

    def __init__(self, top_processes: int = 25, warmup: bool = True) -> None:
        self.top_processes = top_processes
        self._proc_cache: dict[int, Any] = {}
        if warmup:
            ps = _require_psutil()
            ps.cpu_percent(interval=None)
            ps.cpu_times_percent(interval=None)
            extract_process_snapshot(limit=0, cached_procs=self._proc_cache)

    def sample_once(self) -> SystemSample:
        """Capture one system + per-process telemetry sample."""
        sys_raw = extract_system_counters()
        procs = extract_process_snapshot(
            limit=self.top_processes,
            cached_procs=self._proc_cache,
        )
        return SystemSample(
            timestamp=float(sys_raw["timestamp"]),
            system_raw=sys_raw,
            processes=procs,
        )

    def collect(
        self,
        duration_sec: float,
        interval_sec: float = 1.0,
        callback: Callable[[SystemSample], None] | None = None,
    ) -> list[SystemSample]:
        """Collect samples for ``duration_sec`` seconds at ``interval_sec`` cadence."""
        samples: list[SystemSample] = []
        end_time = time.monotonic() + duration_sec
        try:
            while True:
                tick_start = time.monotonic()
                sample = self.sample_once()
                samples.append(sample)
                if callback is not None:
                    callback(sample)
                if time.monotonic() >= end_time:
                    break
                elapsed = time.monotonic() - tick_start
                sleep_for = max(0.0, interval_sec - elapsed)
                remaining = end_time - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(sleep_for, remaining))
        except KeyboardInterrupt:
            pass
        return samples
