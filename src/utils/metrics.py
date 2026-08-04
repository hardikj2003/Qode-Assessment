"""Lightweight in-process metrics.

Counters and gauges only — no histogram, because the one distribution we care
about (stage duration) is already covered by :mod:`src.utils.timing`.

This is intentionally not Prometheus: the pipeline is a batch job, and a
dependency-free registry that serialises straight into the run report is worth
more here than a scrape endpoint nobody will poll. The interface mirrors
Prometheus naming so swapping in ``prometheus_client`` later is mechanical.
"""

from __future__ import annotations

import threading
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

__all__ = ["MetricsRegistry", "DEFAULT_METRICS"]


@dataclass(frozen=True, slots=True)
class MetricSnapshot:
    """Point-in-time view of the registry."""

    counters: dict[str, int]
    gauges: dict[str, float]
    labelled: dict[str, dict[str, int]]

    def as_dict(self) -> dict[str, Any]:
        return {
            "counters": dict(sorted(self.counters.items())),
            "gauges": {k: round(v, 6) for k, v in sorted(self.gauges.items())},
            "labelled": {k: dict(sorted(v.items())) for k, v in sorted(self.labelled.items())},
        }


class MetricsRegistry:
    """Thread-safe counters, gauges and label-partitioned counters.

    Worker threads in the scraper and the parse pool all write here, hence the
    lock. Increments are O(1) and the lock is held for a single dict update, so
    contention is negligible next to the work being measured.
    """

    def __init__(self) -> None:
        self._counters: Counter[str] = Counter()
        self._gauges: dict[str, float] = {}
        self._labelled: defaultdict[str, Counter[str]] = defaultdict(Counter)
        self._lock = threading.Lock()

    def increment(self, name: str, value: int = 1) -> None:
        with self._lock:
            self._counters[name] += value

    def increment_labelled(self, name: str, label: str, value: int = 1) -> None:
        """Increment a counter partitioned by a label, e.g. per search query."""
        with self._lock:
            self._labelled[name][label] += value

    def set_gauge(self, name: str, value: float) -> None:
        with self._lock:
            self._gauges[name] = float(value)

    def observe_max(self, name: str, value: float) -> None:
        """Gauge that only moves upward — used for peak memory and peak backoff."""
        with self._lock:
            self._gauges[name] = max(self._gauges.get(name, float("-inf")), float(value))

    def get(self, name: str) -> int:
        with self._lock:
            return self._counters.get(name, 0)

    def get_gauge(self, name: str) -> float | None:
        with self._lock:
            return self._gauges.get(name)

    def snapshot(self) -> MetricSnapshot:
        with self._lock:
            return MetricSnapshot(
                counters=dict(self._counters),
                gauges=dict(self._gauges),
                labelled={k: dict(v) for k, v in self._labelled.items()},
            )

    def clear(self) -> None:
        with self._lock:
            self._counters.clear()
            self._gauges.clear()
            self._labelled.clear()


#: Process-wide registry used by the pipeline. Modules that need isolation
#: (tests, embedded use) construct their own.
DEFAULT_METRICS = MetricsRegistry()


# Canonical metric names, referenced from several modules. Defining them as
# constants avoids the classic "counter incremented under two spellings" bug.
SCRAPE_TWEETS_HARVESTED = "scrape.tweets_harvested"
SCRAPE_TWEETS_ACCEPTED = "scrape.tweets_accepted"
SCRAPE_DUPLICATES_SKIPPED = "scrape.duplicates_skipped"
SCRAPE_OUT_OF_WINDOW = "scrape.out_of_window"
SCRAPE_PARSE_FAILURES = "scrape.parse_failures"
SCRAPE_SCROLLS = "scrape.scrolls"
SCRAPE_STALE_ELEMENTS = "scrape.stale_element_recoveries"
SCRAPE_THROTTLE_EVENTS = "scrape.throttle_events"
SCRAPE_RETRIES = "scrape.retries"
SCRAPE_PAGE_LOADS = "scrape.page_loads"
SCRAPE_QUERY_ROTATIONS = "scrape.query_rotations"
CLEAN_RECORDS_IN = "clean.records_in"
CLEAN_RECORDS_OUT = "clean.records_out"
CLEAN_DROPPED_EMPTY = "clean.dropped_empty"
CLEAN_EXACT_DUPLICATES = "clean.exact_duplicates"
CLEAN_NEAR_DUPLICATES = "clean.near_duplicates"
STORAGE_ROWS_WRITTEN = "storage.rows_written"
STORAGE_BYTES_WRITTEN = "storage.bytes_written"
ANALYSIS_FEATURES_BUILT = "analysis.features_built"
