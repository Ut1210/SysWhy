"""Fault injector 3: disk I/O storm using temporary sequential reads/writes."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import tempfile
import time


def run_io_storm(duration_sec: float = 20.0, block_mb: int = 32) -> None:
    """Write and read ``block_mb`` temporary blocks repeatedly until ``duration_sec``."""
    payload = os.urandom(1024 * 1024)
    end_time = time.monotonic() + duration_sec
    with tempfile.TemporaryDirectory(prefix="syswhy_io_") as tmpdir:
        target = Path(tmpdir) / "storm.bin"
        while time.monotonic() < end_time:
            with target.open("wb") as fh:
                for _ in range(block_mb):
                    fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            with target.open("rb") as fh:
                while fh.read(1024 * 1024):
                    pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Inject disk I/O storm anomaly.")
    parser.add_argument("--duration", type=float, default=20.0)
    parser.add_argument("--block-mb", type=int, default=32)
    args = parser.parse_args()
    run_io_storm(duration_sec=args.duration, block_mb=args.block_mb)


if __name__ == "__main__":
    main()
