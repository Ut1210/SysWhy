"""Feature engineering: counter rate extraction, rolling windows, scaling."""

from .scaler import StandardScaler
from .windowing import (
    RollingWindowAggregator,
    WindowedRecord,
    build_windows_from_samples,
    compute_counter_rates,
)

__all__ = [
    "RollingWindowAggregator",
    "StandardScaler",
    "WindowedRecord",
    "build_windows_from_samples",
    "compute_counter_rates",
]
