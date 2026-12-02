"""Scenario runner: collects clean baseline and labeled fault-injection runs."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import threading
import time

from syswhy.collector.sampler import SystemSample, SystemSampler
from syswhy.collector.storage import save_process_snapshots_jsonl, save_samples_csv
from syswhy.config import PROJECT_ROOT, load_config

from .cpu_hog import run_cpu_hog
from .io_storm import run_io_storm
from .mem_leak import run_mem_leak
from .process_burst import run_process_burst


@dataclass
class FaultInterval:
    scenario: str
    start_ts: float
    end_ts: float
    expected_features: list[str]


SCENARIO_EXPECTED_FEATURES: dict[str, list[str]] = {
    "cpu_hog": ["cpu_percent", "cpu_user_pct", "ctx_switches_s"],
    "mem_leak": ["mem_used_pct", "mem_available_mb", "swap_used_pct"],
    "io_storm": ["disk_read_mb_s", "disk_write_mb_s"],
    "process_burst": ["proc_count", "thread_count", "cpu_percent"],
}


def _trigger_scenario(name: str, duration_sec: float) -> None:
    if name == "cpu_hog":
        run_cpu_hog(duration_sec=duration_sec)
    elif name == "mem_leak":
        run_mem_leak(duration_sec=duration_sec)
    elif name == "io_storm":
        run_io_storm(duration_sec=duration_sec)
    elif name == "process_burst":
        run_process_burst(duration_sec=duration_sec)
    else:
        raise ValueError(f"Unknown scenario: {name}")


def run_suite(
    baseline_sec: float = 90.0,
    fault_sec: float = 25.0,
    cooldown_sec: float = 35.0,
    scenarios: list[str] | None = None,
    output_tag: str | None = None,
) -> tuple[Path, Path]:
    """Collect a clean baseline CSV and a labeled multi-fault evaluation CSV."""
    cfg = load_config()
    col_cfg = cfg.get("collector", {})
    interval_sec = float(col_cfg.get("sample_interval_sec", 1.0))
    top_procs = int(col_cfg.get("top_processes_per_sample", 25))
    tag = output_tag or time.strftime("%Y%m%d_%H%M%S")

    raw_dir = PROJECT_ROOT / cfg["paths"]["raw_dir"]
    labeled_dir = PROJECT_ROOT / cfg["paths"]["labeled_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    labeled_dir.mkdir(parents=True, exist_ok=True)

    sampler = SystemSampler(top_processes=top_procs, warmup=True)

    print(f"[SysWhy] Collecting clean baseline for {baseline_sec:.0f}s...")
    baseline_samples = sampler.collect(duration_sec=baseline_sec, interval_sec=interval_sec)
    baseline_csv = raw_dir / f"baseline_{tag}.csv"
    save_samples_csv(baseline_samples, baseline_csv)
    save_process_snapshots_jsonl(baseline_samples, baseline_csv.with_suffix(".procs.jsonl"))

    chosen = scenarios or ["cpu_hog", "mem_leak", "io_storm", "process_burst"]
    eval_samples: list[SystemSample] = []
    intervals: list[FaultInterval] = []

    print("[SysWhy] Starting labeled fault-injection run...")
    # Initial clean lead-in
    eval_samples.extend(sampler.collect(duration_sec=cooldown_sec, interval_sec=interval_sec))

    for name in chosen:
        print(f"[SysWhy] Injecting {name} for {fault_sec:.0f}s...")
        t_start = time.time()
        worker = threading.Thread(target=_trigger_scenario, args=(name, fault_sec), daemon=True)
        worker.start()
        while worker.is_alive():
            tick0 = time.monotonic()
            eval_samples.append(sampler.sample_once())
            sleep_for = max(0.0, interval_sec - (time.monotonic() - tick0))
            time.sleep(sleep_for)
        worker.join()
        t_end = time.time()
        intervals.append(
            FaultInterval(
                scenario=name,
                start_ts=t_start,
                end_ts=t_end,
                expected_features=SCENARIO_EXPECTED_FEATURES[name],
            )
        )
        print(f"[SysWhy] Cooldown for {cooldown_sec:.0f}s...")
        eval_samples.extend(sampler.collect(duration_sec=cooldown_sec, interval_sec=interval_sec))

    eval_csv = labeled_dir / f"run_{tag}.csv"
    save_samples_csv(eval_samples, eval_csv)
    save_process_snapshots_jsonl(eval_samples, eval_csv.with_suffix(".procs.jsonl"))
    with eval_csv.with_suffix(".labels.json").open("w", encoding="utf-8") as fh:
        json.dump(
            {"tag": tag, "intervals": [asdict(iv) for iv in intervals]},
            fh,
            indent=2,
        )

    print(f"[SysWhy] Saved baseline -> {baseline_csv}")
    print(f"[SysWhy] Saved labeled run -> {eval_csv}")
    return baseline_csv, eval_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SysWhy baseline + fault injection suite.")
    parser.add_argument("--baseline-sec", type=float, default=90.0)
    parser.add_argument("--fault-sec", type=float, default=25.0)
    parser.add_argument("--cooldown-sec", type=float, default=35.0)
    parser.add_argument("--scenarios", nargs="+", default=None)
    parser.add_argument("--tag", type=str, default=None)
    args = parser.parse_args()
    run_suite(
        baseline_sec=args.baseline_sec,
        fault_sec=args.fault_sec,
        cooldown_sec=args.cooldown_sec,
        scenarios=args.scenarios,
        output_tag=args.tag,
    )


if __name__ == "__main__":
    main()
