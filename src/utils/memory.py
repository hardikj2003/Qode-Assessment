"""Memory profiling helpers.

Three complementary views, because no single number tells the truth:

* **RSS** (via psutil) — what the OS thinks the process costs. This is the
  number that gets you OOM-killed.
* **tracemalloc** — Python-level allocations, attributable to a line of code.
  Excellent for finding a leak, useless for spotting NumPy/Arrow buffers.
* **DataFrame deep size** — pandas ``memory_usage(deep=True)``, the only one
  that counts the Python string objects behind an ``object`` column.

The profiler is opt-in per stage; tracemalloc roughly doubles allocation cost,
so it is never left on for a full production run.
"""

from __future__ import annotations

import gc
import tracemalloc
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.utils.logging_config import get_logger, log_context

if TYPE_CHECKING:  # pragma: no cover - typing only
    import pandas as pd

__all__ = ["MemorySnapshot", "dataframe_memory_report", "memory_profile", "process_rss_mb"]

logger = get_logger(__name__)

_BYTES_PER_MB = 1024 * 1024


def process_rss_mb() -> float:
    """Resident set size in MiB, or ``0.0`` when psutil is unavailable."""
    try:
        import psutil
    except ImportError:  # pragma: no cover - psutil is a declared dependency
        return 0.0
    return psutil.Process().memory_info().rss / _BYTES_PER_MB


@dataclass(slots=True)
class MemorySnapshot:
    """Before/after memory readings for one profiled block."""

    label: str
    rss_before_mb: float
    rss_after_mb: float = 0.0
    python_peak_mb: float = 0.0
    top_allocations: tuple[str, ...] = ()

    @property
    def rss_delta_mb(self) -> float:
        return self.rss_after_mb - self.rss_before_mb

    def as_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "rss_before_mb": round(self.rss_before_mb, 2),
            "rss_after_mb": round(self.rss_after_mb, 2),
            "rss_delta_mb": round(self.rss_delta_mb, 2),
            "python_peak_mb": round(self.python_peak_mb, 2),
            "top_allocations": list(self.top_allocations),
        }


@contextmanager
def memory_profile(
    label: str, *, detailed: bool = False, top_n: int = 5
) -> Iterator[MemorySnapshot]:
    """Measure memory across a block.

    Args:
        label: stage name used in logs and the run report.
        detailed: enable tracemalloc. Costly — reserve it for investigating a
            specific stage, not for every run.
        top_n: how many allocation sites to keep when ``detailed`` is set.
    """
    gc.collect()
    snapshot = MemorySnapshot(label=label, rss_before_mb=process_rss_mb())

    started_here = False
    if detailed and not tracemalloc.is_tracing():
        tracemalloc.start(10)
        started_here = True

    try:
        yield snapshot
    finally:
        if detailed and tracemalloc.is_tracing():
            current, peak = tracemalloc.get_traced_memory()
            snapshot.python_peak_mb = peak / _BYTES_PER_MB
            stats = tracemalloc.take_snapshot().statistics("lineno")[:top_n]
            snapshot.top_allocations = tuple(
                f"{stat.traceback[0].filename}:{stat.traceback[0].lineno} "
                f"{stat.size / _BYTES_PER_MB:.2f} MiB"
                for stat in stats
            )
            if started_here:
                tracemalloc.stop()
            del current

        gc.collect()
        snapshot.rss_after_mb = process_rss_mb()
        logger.debug(
            "memory[%s] rss %.1f -> %.1f MiB (delta %+.1f)",
            label,
            snapshot.rss_before_mb,
            snapshot.rss_after_mb,
            snapshot.rss_delta_mb,
            **log_context(**snapshot.as_dict()),
        )


def dataframe_memory_report(frame: pd.DataFrame, *, top_n: int = 10) -> dict[str, Any]:
    """Per-column deep memory usage for a DataFrame.

    ``deep=True`` is essential: without it, an ``object`` column reports 8 bytes
    per row (the pointer) and hides the actual string payload, which is usually
    the single largest consumer in this dataset.
    """
    usage = frame.memory_usage(deep=True)
    total_bytes = int(usage.sum())
    by_column = (
        usage.drop(labels=["Index"], errors="ignore").sort_values(ascending=False).head(top_n)
    )
    rows = max(len(frame), 1)
    return {
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "total_mb": round(total_bytes / _BYTES_PER_MB, 3),
        "bytes_per_row": round(total_bytes / rows, 1),
        "largest_columns": {
            str(name): round(int(value) / _BYTES_PER_MB, 3) for name, value in by_column.items()
        },
    }
