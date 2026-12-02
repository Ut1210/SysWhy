"""Fault injector 1: CPU hog across N worker processes."""

from __future__ import annotations

import argparse
import multiprocessing
import time


def _burn_cpu(stop_time: float) -> None:
    x = 1.0001
    while time.monotonic() < stop_time:
        x = (x * 1.000001) % 1e9 + 1.0001


def run_cpu_hog(duration_sec: float = 20.0, workers: int | None = None) -> None:
    """Spawn ``workers`` busy-loop processes for ``duration_sec`` seconds."""
    n_workers = workers or max(1, (multiprocessing.cpu_count() or 2) // 2)
    stop_time = time.monotonic() + duration_sec
    procs = [
        multiprocessing.Process(target=_burn_cpu, args=(stop_time,), daemon=True)
        for _ in range(n_workers)
    ]
    for p in procs:
        p.start()
    try:
        for p in procs:
            p.join(timeout=duration_sec + 5.0)
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()


def main() -> None:
    parser = argparse.ArgumentParser(description="Inject CPU hog anomaly.")
    parser.add_argument("--duration", type=float, default=20.0)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    run_cpu_hog(duration_sec=args.duration, workers=args.workers)


if __name__ == "__main__":
    main()
