"""Adaptive rate limiting.

Two mechanisms compose here:

**Token bucket** sets the steady-state pace. It allows a short burst (the
bucket capacity) and then settles to ``refill_per_second``. Bursting matters:
loading a search page and taking the first two screenshots of the timeline in
quick succession looks *more* human than perfectly uniform requests, and a
plain sleep-between-actions limiter cannot express that.

**AIMD backoff** reacts to the server. Additive-increase / multiplicative-
decrease is the same control law TCP congestion control uses, and for the same
reason: it converges on a fair share of an unknown capacity without needing to
know what that capacity is. On a throttle signal the effective rate is cut by
``backoff_multiplier``; on sustained success it recovers gradually. Recovering
slowly is deliberate — X's limiter has a long memory and snapping straight back
to full speed just earns a second block.

The class is thread-safe; the scraper is single-browser today but the parse
pool and any future multi-worker collector share one limiter per host.
"""

from __future__ import annotations

import random
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from src.config.settings import RateLimitConfig
from src.utils.logging_config import get_logger, log_context

__all__ = ["AdaptiveRateLimiter", "RateLimiterStats"]

logger = get_logger(__name__)


@dataclass(slots=True)
class RateLimiterStats:
    """Counters describing how hard the limiter had to work."""

    acquisitions: int = 0
    total_wait_seconds: float = 0.0
    throttle_events: int = 0
    cooldowns: int = 0
    max_backoff_seconds: float = 0.0
    current_rate: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "acquisitions": self.acquisitions,
            "total_wait_seconds": round(self.total_wait_seconds, 2),
            "mean_wait_seconds": round(
                self.total_wait_seconds / self.acquisitions if self.acquisitions else 0.0, 3
            ),
            "throttle_events": self.throttle_events,
            "cooldowns": self.cooldowns,
            "max_backoff_seconds": round(self.max_backoff_seconds, 2),
            "current_rate_per_second": round(self.current_rate, 4),
        }


@dataclass(slots=True)
class AdaptiveRateLimiter:
    """Token bucket whose refill rate adapts to observed throttling.

    Args:
        config: bucket capacity, base refill rate and backoff envelope.
        sleep: injectable sleep so tests do not spend real time.
        monotonic: injectable clock, same reason.
        rng: injectable randomness, so jitter is reproducible under test.
    """

    config: RateLimitConfig
    sleep: Any = time.sleep
    monotonic: Any = time.monotonic
    rng: random.Random = field(default_factory=random.Random)

    _tokens: float = field(init=False, default=0.0)
    _last_refill: float = field(init=False, default=0.0)
    _rate: float = field(init=False, default=0.0)
    _consecutive_throttles: int = field(init=False, default=0)
    _consecutive_successes: int = field(init=False, default=0)
    _lock: threading.Lock = field(init=False, default_factory=threading.Lock)
    stats: RateLimiterStats = field(init=False, default_factory=RateLimiterStats)

    #: Successes required before the limiter nudges its rate back up. Chosen so
    #: recovery takes roughly a minute of clean traffic rather than seconds.
    RECOVERY_STREAK: int = 8

    #: Fraction of the base rate restored per recovery step (additive increase).
    RECOVERY_STEP: float = 0.15

    def __post_init__(self) -> None:
        self._tokens = float(self.config.capacity)
        self._last_refill = self.monotonic()
        self._rate = self.config.refill_per_second
        self.stats.current_rate = self._rate

    # -- internal ---------------------------------------------------------- #
    def _refill_locked(self) -> None:
        now = self.monotonic()
        elapsed = max(now - self._last_refill, 0.0)
        self._last_refill = now
        self._tokens = min(float(self.config.capacity), self._tokens + elapsed * self._rate)

    def _jittered(self, seconds: float) -> float:
        """Apply symmetric jitter so waits never form a detectable cadence."""
        ratio = self.config.jitter_ratio
        if ratio <= 0:
            return seconds
        return max(0.0, seconds * self.rng.uniform(1.0 - ratio, 1.0 + ratio))

    # -- public ------------------------------------------------------------ #
    def acquire(self, tokens: float = 1.0, *, label: str = "") -> float:
        """Block until ``tokens`` are available.

        Returns:
            Seconds actually spent waiting — recorded so the run report can
            show how much of the wall clock went to politeness rather than work.
        """
        if tokens <= 0:
            raise ValueError("tokens must be positive")

        with self._lock:
            self._refill_locked()
            deficit = tokens - self._tokens
            wait = 0.0
            if deficit > 0:
                wait = self._jittered(deficit / self._rate) if self._rate > 0 else 0.0
            self._tokens = max(0.0, self._tokens - tokens)
            self.stats.acquisitions += 1
            self.stats.total_wait_seconds += wait

        if wait > 0:
            logger.debug(
                "rate limiter waiting %.2fs%s", wait, f" before {label}" if label else ""
            )
            self.sleep(wait)
        return wait

    def pace(self) -> float:
        """Sleep a human-plausible interval between two page interactions.

        Distinct from :meth:`acquire`: the token bucket governs *throughput*,
        this governs the *shape* of individual gaps. A log-normal draw matches
        observed human inter-action timing far better than a uniform one — most
        gaps short, occasional long pause — and it is the pattern behavioural
        bot detectors look at.
        """
        base = 1.0 / self._rate if self._rate > 0 else 1.0
        # mu chosen so the median equals `base`; sigma=0.45 gives a realistic
        # long tail without producing absurd multi-minute stalls.
        delay = min(self.rng.lognormvariate(0.0, 0.45) * base, base * 6.0)
        self.sleep(delay)
        return delay

    def report_success(self) -> None:
        """Record a clean interaction and recover rate after a success streak."""
        with self._lock:
            self._consecutive_throttles = 0
            self._consecutive_successes += 1
            if self._consecutive_successes < self.RECOVERY_STREAK:
                return
            self._consecutive_successes = 0
            ceiling = self.config.refill_per_second
            if self._rate >= ceiling:
                return
            self._rate = min(ceiling, self._rate + ceiling * self.RECOVERY_STEP)
            self.stats.current_rate = self._rate
            logger.info(
                "rate limiter recovering to %.3f req/s", self._rate,
                **log_context(rate_per_second=round(self._rate, 4)),
            )

    def report_throttle(self, *, reason: str = "unknown") -> float:
        """Record a throttle signal, cut the rate, and return the penalty wait.

        The caller is expected to sleep for the returned duration (or call
        :meth:`cooldown`), which keeps the blocking decision at the call site
        where the browser state is known.
        """
        with self._lock:
            self._consecutive_successes = 0
            self._consecutive_throttles += 1
            attempt = self._consecutive_throttles
            self._rate = max(
                self.config.refill_per_second / 16.0,
                self._rate / self.config.backoff_multiplier,
            )
            self._tokens = 0.0
            penalty = min(
                self.config.backoff_base_seconds
                * (self.config.backoff_multiplier ** (attempt - 1)),
                self.config.backoff_max_seconds,
            )
            penalty = self._jittered(penalty)
            self.stats.throttle_events += 1
            self.stats.current_rate = self._rate
            self.stats.max_backoff_seconds = max(self.stats.max_backoff_seconds, penalty)

        logger.warning(
            "throttle signal (%s); backing off %.1fs, rate now %.3f req/s",
            reason,
            penalty,
            self._rate,
            **log_context(
                reason=reason,
                consecutive_throttles=attempt,
                penalty_seconds=round(penalty, 2),
                rate_per_second=round(self._rate, 4),
            ),
        )
        return penalty

    def cooldown(self, seconds: float) -> None:
        """Park entirely for ``seconds`` and reset the bucket afterwards.

        Used when repeated backoffs have not helped: continuing to poke a
        rate-limited endpoint extends the block rather than shortening it.
        """
        jittered = self._jittered(seconds)
        with self._lock:
            self.stats.cooldowns += 1
        logger.warning(
            "entering cooldown for %.0fs", jittered, **log_context(cooldown_seconds=round(jittered))
        )
        self.sleep(jittered)
        with self._lock:
            self._tokens = float(self.config.capacity)
            self._last_refill = self.monotonic()
            self._consecutive_throttles = 0

    @property
    def consecutive_throttles(self) -> int:
        with self._lock:
            return self._consecutive_throttles

    @property
    def current_rate(self) -> float:
        with self._lock:
            return self._rate
