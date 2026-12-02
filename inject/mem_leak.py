"""Fault injector 2: gradual memory allocation / leak."""

from __future__ import annotations

import argparse
import time


def run_mem_leak(
    duration_sec: float = 20.0,
    mb_per_sec: float = 32.0,
    max_mb: float = 1024.0,
) -> None:
    """Steadily allocate touched memory chunks up to ``max_mb`` over ``duration_sec``."""
    chunks: list[bytearray] = []
    allocated_mb = 0.0
    step_sec = 0.5
    chunk_mb = mb_per_sec * step_sec
    chunk_bytes = max(int(chunk_mb * 1024 * 1024), 1024 * 1024)
    end_time = time.monotonic() + duration_sec

    try:
        while time.monotonic() < end_time:
            if allocated_mb + chunk_mb <= max_mb:
                buf = bytearray(chunk_bytes)
                # Touch pages so the OS commits physical RSS rather than virtual reservation.
                for offset in range(0, len(buf), 4096):
                    buf[offset] = 1
                chunks.append(buf)
                allocated_mb += chunk_mb
            time.sleep(step_sec)
    finally:
        chunks.clear()


def main() -> None:
    parser = argparse.ArgumentParser(description="Inject memory leak anomaly.")
    parser.add_argument("--duration", type=float, default=20.0)
    parser.add_argument("--mb-per-sec", type=float, default=32.0)
    parser.add_argument("--max-mb", type=float, default=1024.0)
    args = parser.parse_args()
    run_mem_leak(
        duration_sec=args.duration,
        mb_per_sec=args.mb_per_sec,
        max_mb=args.max_mb,
    )


if __name__ == "__main__":
    main()
