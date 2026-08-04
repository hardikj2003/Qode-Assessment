"""Cross-cutting utilities: logging, retry, timing, metrics, memory, text."""

from src.utils.logging_config import configure_logging, get_logger, log_context
from src.utils.memory import dataframe_memory_report, memory_profile, process_rss_mb
from src.utils.metrics import DEFAULT_METRICS, MetricsRegistry
from src.utils.progress import ProgressReporter, track
from src.utils.retry import RetryExhaustedError, retry
from src.utils.timing import DEFAULT_REGISTRY, TimingRegistry, timed, timer

__all__ = [
    "DEFAULT_METRICS",
    "DEFAULT_REGISTRY",
    "MetricsRegistry",
    "ProgressReporter",
    "RetryExhaustedError",
    "TimingRegistry",
    "configure_logging",
    "dataframe_memory_report",
    "get_logger",
    "log_context",
    "memory_profile",
    "process_rss_mb",
    "retry",
    "timed",
    "timer",
    "track",
]
