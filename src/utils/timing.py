"""Execution timing.

Everything measured here uses :func:`time.perf_counter`, which is monotonic and
unaffected by NTP corrections — a real concern for a stage that runs 90 minutes.

The collected timings feed the execution report, so the same instrumentation
serves both live console output and the post-run artefact.
"""

from __future__ import annotations

import functools
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, ParamSpec, TypeVar

from src.utils.logging_config import get_logger, log_context

__all__ = ["StageTiming", "Stopwatch", "TimingRegistry", "timed", "timer"]

logger = get_logger(__name__)

P = ParamSpec("P")
R = TypeVar("R")


@dataclass(slots=True)
class StageTiming:
    """Aggregated timings for one named stage."""

    name: str
    calls: int = 0
    total_seconds: float = 0.0
    min_seconds: float = float("inf")
    max_seconds: float = 0.0

    def record(self, elapsed: float) -> None:
        self.calls += 1
        self.total_seconds += elapsed
        self.min_seconds = min(self.min_seconds, elapsed)
        self.max_seconds = max(self.max_seconds, elapsed)

    @property
    def mean_seconds(self) -> float:
        return self.total_seconds / self.calls if self.calls else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "calls": self.calls,
            "total_seconds": round(self.total_seconds, 4),
            "mean_seconds": round(self.mean_seconds, 4),
            "min_seconds": round(self.min_seconds, 4) if self.calls else 0.0,
            "max_seconds": round(self.max_seconds, 4),
        }


class TimingRegistry:
    """Thread-safe collection of stage timings.

    A single instance is shared by the pipeline; worker threads record into it
    concurrently, so every mutation is under a lock. The lock is uncontended in
    practice (one acquisition per stage completion, not per row).
    """

    def __init__(self) -> None:
        self._stages: dict[str, StageTiming] = {}
        self._lock = threading.Lock()

    def record(self, name: str, elapsed: float) -> None:
        with self._lock:
            self._stages.setdefault(name, StageTiming(name)).record(elapsed)

    def get(self, name: str) -> StageTiming | None:
        with self._lock:
            return self._stages.get(name)

    def snapshot(self) -> dict[str, dict[str, Any]]:
        """Immutable view suitable for serialising into the run report."""
        with self._lock:
            return {name: stage.as_dict() for name, stage in self._stages.items()}

    @property
    def total_seconds(self) -> float:
        with self._lock:
            return sum(stage.total_seconds for stage in self._stages.values())

    def clear(self) -> None:
        with self._lock:
            self._stages.clear()


#: Process-wide default registry. Injecting a private registry is supported
#: everywhere it matters, so tests never depend on this global.
DEFAULT_REGISTRY = TimingRegistry()


@dataclass(slots=True)
class Stopwatch:
    """Mutable holder so ``with timer(...) as sw`` can expose the elapsed time."""

    name: str
    started_at: float = field(default_factory=time.perf_counter)
    elapsed: float = 0.0


@contextmanager
def timer(
    name: str,
    *,
    registry: TimingRegistry | None = None,
    log_level: int = 20,  # logging.INFO without importing logging here
    context: dict[str, Any] | None = None,
) -> Iterator[Stopwatch]:
    """Time a block, record it, and log the duration.

    The elapsed time is recorded even when the block raises, because knowing
    that a stage burned 40 minutes before failing is exactly the datum you need
    during an incident.
    """
    target = registry if registry is not None else DEFAULT_REGISTRY
    watch = Stopwatch(name)
    try:
        yield watch
    finally:
        watch.elapsed = time.perf_counter() - watch.started_at
        target.record(name, watch.elapsed)
        logger.log(
            log_level,
            "%s completed in %.3fs",
            name,
            watch.elapsed,
            **log_context(stage=name, elapsed_seconds=round(watch.elapsed, 4), **(context or {})),
        )


def timed(
    name: str | None = None, *, registry: TimingRegistry | None = None
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator form of :func:`timer`."""

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        stage_name = name or func.__qualname__

        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            with timer(stage_name, registry=registry, log_level=10):
                return func(*args, **kwargs)

        return wrapper

    return decorator
