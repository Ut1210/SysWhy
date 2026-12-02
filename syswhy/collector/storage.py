"""Persistence helpers for raw telemetry samples (CSV, JSONL, SQLite)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sqlite3
from typing import Any

from .sampler import SystemSample


def save_samples_csv(samples: list[SystemSample], path: str | Path) -> Path:
    """Write raw system counter samples to CSV."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not samples:
        raise ValueError("Cannot write CSV from empty sample list.")

    fieldnames = list(samples[0].system_raw.keys())
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for sample in samples:
            writer.writerow(sample.system_raw)
    return out


def load_samples_csv(path: str | Path) -> list[SystemSample]:
    """Read raw system counter samples from CSV."""
    src = Path(path)
    samples: list[SystemSample] = []
    with src.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            parsed: dict[str, Any] = {}
            for key, val in row.items():
                if val == "" or val is None:
                    parsed[key] = 0.0
                else:
                    parsed[key] = float(val)
            samples.append(
                SystemSample(timestamp=float(parsed["timestamp"]), system_raw=parsed)
            )
    return samples


def save_process_snapshots_jsonl(samples: list[SystemSample], path: str | Path) -> Path:
    """Save per-sample process snapshots alongside timestamps as JSON Lines."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for sample in samples:
            fh.write(
                json.dumps(
                    {
                        "timestamp": sample.timestamp,
                        "processes": sample.processes,
                    }
                )
                + "\n"
            )
    return out


def load_process_snapshots_jsonl(
    path: str | Path,
) -> dict[float, list[dict[str, Any]]]:
    """Load timestamp -> process list mapping from JSON Lines."""
    src = Path(path)
    mapping: dict[float, list[dict[str, Any]]] = {}
    if not src.exists():
        return mapping
    with src.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            mapping[float(item["timestamp"])] = item["processes"]
    return mapping


class SQLiteStorage:
    """Lightweight SQLite store for system samples and alerts."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _init_schema(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS samples (
                    timestamp REAL PRIMARY KEY,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    votes INTEGER NOT NULL,
                    summary TEXT NOT NULL,
                    details_json TEXT NOT NULL
                )
                """
            )

    def insert_sample(self, sample: SystemSample) -> None:
        """Persist a single SystemSample."""
        payload = {
            "system_raw": sample.system_raw,
            "processes": sample.processes,
        }
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO samples (timestamp, payload_json) VALUES (?, ?)",
                (sample.timestamp, json.dumps(payload)),
            )

    def insert_alert(
        self, timestamp: float, votes: int, summary: str, details: dict[str, Any]
    ) -> None:
        """Persist an anomaly alert record."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO alerts (timestamp, votes, summary, details_json) VALUES (?, ?, ?, ?)",
                (timestamp, votes, summary, json.dumps(details)),
            )
