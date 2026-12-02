"""Plain-English template-based alert narrator (no LLM required)."""

from __future__ import annotations

from .contributions import FeatureContribution
from .culprit import CulpritProcess

FEATURE_HEADLINES: dict[str, str] = {
    "cpu_percent": "CPU utilization spiked",
    "cpu_user_pct": "User-space CPU usage spiked",
    "cpu_system_pct": "Kernel/system CPU usage spiked",
    "ctx_switches_s": "Context-switch rate surged",
    "interrupts_s": "Hardware/software interrupt rate surged",
    "mem_used_pct": "Memory pressure spiked",
    "mem_available_mb": "Available memory dropped sharply",
    "swap_used_pct": "Swap utilization rose",
    "disk_read_mb_s": "Disk read throughput surged",
    "disk_write_mb_s": "Disk write throughput surged",
    "net_sent_mb_s": "Outbound network traffic surged",
    "net_recv_mb_s": "Inbound network traffic surged",
    "proc_count": "Process creation burst detected",
    "thread_count": "System thread count surged",
}


def _format_magnitude(value: float, unit: str) -> str:
    if unit == "MB":
        if abs(value) >= 1024.0:
            return f"{value / 1024.0:.2f} GB"
        return f"{value:.1f} MB"
    if unit == "%":
        return f"{value:.1f}%"
    return f"{value:.0f} {unit}"


def narrate_alert(
    explanation: dict[str, object],
    culprits: list[CulpritProcess],
    window_sec: float = 30.0,
    votes: int = 2,
) -> str:
    """Build a concise, human-readable alert explanation from stats + process data."""
    top_features: list[FeatureContribution] = explanation.get("top_features", [])  # type: ignore[assignment]
    if not top_features:
        return f"Anomaly detected ({votes}/3 detectors voted), but no feature contributions were computed."

    primary = top_features[0]
    headline = FEATURE_HEADLINES.get(
        primary.feature, f"{primary.feature} deviated from baseline"
    )

    contrib_summary = ", ".join(
        f"{fc.feature} ({fc.share_pct:.0f}%)" for fc in top_features[:3]
    )

    if culprits:
        lead = culprits[0]
        if lead.unit == "procs":
            proc_clause = (
                f"{lead.name} (PID {lead.pid}) appeared during a burst of "
                f"{int(max(lead.delta_value, 1))} new processes in {int(window_sec)} s"
            )
        elif lead.unit == "%":
            proc_clause = (
                f"{lead.name} (PID {lead.pid}) reached {_format_magnitude(lead.current_value, lead.unit)} {lead.metric_label}"
            )
        else:
            change_word = "grew by" if lead.delta_value >= 0 else "changed by"
            proc_clause = (
                f"{lead.name} (PID {lead.pid}) {change_word} "
                f"{_format_magnitude(abs(lead.delta_value), lead.unit)} in {int(window_sec)} s"
            )
        return (
            f"{headline}: {proc_clause}. "
            f"Top {explanation.get('mode', 'PCA')} drivers: {contrib_summary} "
            f"[{votes}/3 consensus]."
        )

    return (
        f"{headline}. Top {explanation.get('mode', 'PCA')} drivers: "
        f"{contrib_summary} [{votes}/3 consensus]."
    )
