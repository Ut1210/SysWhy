"""Fault injector 4: short-lived process burst (spawn on Windows, fork on Linux)."""

from __future__ import annotations

import argparse
import multiprocessing
import platform
import time


def _short_worker(hold_sec: float) -> None:
    time.sleep(hold_sec)


def run_process_burst(
    duration_sec: float = 15.0,
    batch_size: int = 12,
    hold_sec: float = 0.6,
) -> None:
    """Repeatedly spawn short-lived child processes for ``duration_sec`` seconds."""
    method = "fork" if platform.system().lower() == "linux" else "spawn"
    ctx = multiprocessing.get_context(method)
    end_time = time.monotonic() + duration_sec

    while time.monotonic() < end_time:
        children = [
            ctx.Process(target=_short_worker, args=(hold_sec,), daemon=True)
            for _ in range(batch_size)
        ]
        for child in children:
            child.start()
        for child in children:
            child.join(timeout=hold_sec + 2.0)
            if child.is_alive():
                child.terminate()


def main() -> None:
    parser = argparse.ArgumentParser(description="Inject process burst anomaly.")
    parser.add_argument("--duration", type=float, default=15.0)
    parser.add_argument("--batch-size", type=int, default=12)
    args = parser.parse_args()
    run_process_burst(duration_sec=args.duration, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
