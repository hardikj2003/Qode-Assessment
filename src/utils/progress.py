"""Progress reporting.

Wraps tqdm behind a tiny interface with two purposes:

1. The pipeline should work when stdout is a log file (CI, cron, nohup). A
   progress bar rendering thousands of carriage returns into a log is noise, so
   non-TTY streams get periodic INFO lines instead.
2. tqdm stays a soft dependency; if it is absent the pipeline degrades to log
   lines rather than crashing.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Iterable, Iterator
from types import TracebackType
from typing import Any

from src.utils.logging_config import get_logger

__all__ = ["ProgressReporter", "track"]

logger = get_logger(__name__)

#: Seconds between log lines when running without a TTY.
_LOG_INTERVAL_SECONDS = 15.0


class ProgressReporter:
    """Incremental progress with a TTY bar or periodic log lines.

    Usable as a context manager or driven manually with :meth:`update`. The
    scraper uses the manual form because its total is a moving target — the
    denominator is the tweet goal, but each scroll contributes an unpredictable
    number of new records.
    """

    def __init__(
        self,
        description: str,
        *,
        total: int | None = None,
        unit: str = "it",
        enabled: bool = True,
        stream: Any = None,
    ) -> None:
        self.description = description
        self.total = total
        self.unit = unit
        self.count = 0
        self._enabled = enabled
        self._stream = stream if stream is not None else sys.stderr
        self._bar: Any = None
        self._last_log = time.monotonic()
        self._started = time.monotonic()

        if not enabled:
            return

        if self._is_interactive():
            try:
                from tqdm import tqdm

                self._bar = tqdm(
                    total=total,
                    desc=description,
                    unit=unit,
                    file=self._stream,
                    dynamic_ncols=True,
                    smoothing=0.15,
                    leave=True,
                )
            except ImportError:  # pragma: no cover - tqdm is a declared dependency
                logger.debug("tqdm unavailable; falling back to log-line progress")

    def _is_interactive(self) -> bool:
        try:
            return bool(self._stream.isatty())
        except (AttributeError, ValueError):
            return False

    def update(self, amount: int = 1, *, postfix: dict[str, Any] | None = None) -> None:
        """Advance progress by ``amount``."""
        self.count += amount
        if not self._enabled:
            return

        if self._bar is not None:
            if postfix:
                self._bar.set_postfix(postfix, refresh=False)
            self._bar.update(amount)
            return

        now = time.monotonic()
        if now - self._last_log >= _LOG_INTERVAL_SECONDS:
            self._last_log = now
            self._emit_log(postfix)

    def set_total(self, total: int) -> None:
        self.total = total
        if self._bar is not None:
            self._bar.total = total
            self._bar.refresh()

    def _emit_log(self, postfix: dict[str, Any] | None = None) -> None:
        elapsed = max(time.monotonic() - self._started, 1e-9)
        rate = self.count / elapsed
        if self.total:
            pct = 100.0 * self.count / self.total
            message = (
                f"{self.description}: {self.count}/{self.total} ({pct:.1f}%) "
                f"at {rate:.1f} {self.unit}/s"
            )
        else:
            message = f"{self.description}: {self.count} {self.unit} at {rate:.1f}/s"
        if postfix:
            message += " | " + ", ".join(f"{k}={v}" for k, v in postfix.items())
        logger.info(message)

    def close(self) -> None:
        if self._bar is not None:
            self._bar.close()
            self._bar = None
        elif self._enabled:
            self._emit_log()

    def __enter__(self) -> ProgressReporter:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def track[T](
    iterable: Iterable[T],
    description: str,
    *,
    total: int | None = None,
    unit: str = "it",
    enabled: bool = True,
) -> Iterator[T]:
    """Iterate while reporting progress.

    Falls back to ``len(iterable)`` for the total when the object supports it,
    so callers rarely need to pass one.
    """
    if total is None:
        try:
            total = len(iterable)  # type: ignore[arg-type]
        except TypeError:
            total = None

    with ProgressReporter(description, total=total, unit=unit, enabled=enabled) as reporter:
        for item in iterable:
            yield item
            reporter.update()
