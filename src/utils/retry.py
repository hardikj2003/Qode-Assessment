"""Retry decorator with exponential backoff and full jitter.

Why full jitter rather than fixed backoff: when several worker threads hit the
same throttled endpoint they otherwise retry in lockstep and re-create the
thundering herd that caused the throttle. Sampling the delay uniformly from
``[0, computed_delay]`` (AWS's "full jitter") decorrelates them and, in the
published benchmarks, both completes sooner and issues fewer total calls than
equal-jitter or no-jitter variants.

The decorator is deliberately generic — it knows nothing about Selenium — so
the same policy covers browser interaction, disk writes and any future network
client.
"""

from __future__ import annotations

import functools
import random
import time
from collections.abc import Callable, Iterable
from typing import ParamSpec, TypeVar

from src.config.settings import RetryConfig
from src.utils.logging_config import get_logger, log_context

__all__ = ["RetryExhaustedError", "compute_delay", "retry"]

logger = get_logger(__name__)

P = ParamSpec("P")
R = TypeVar("R")


class RetryExhaustedError(RuntimeError):
    """Raised when every attempt failed.

    Chains the final underlying exception via ``__cause__`` so the original
    traceback is never lost.
    """

    def __init__(self, func_name: str, attempts: int, last_error: BaseException) -> None:
        super().__init__(f"{func_name} failed after {attempts} attempt(s): {last_error!r}")
        self.func_name = func_name
        self.attempts = attempts
        self.last_error = last_error


def compute_delay(
    attempt: int,
    *,
    base_delay: float,
    multiplier: float,
    max_delay: float,
    jitter_ratio: float,
    rng: random.Random | None = None,
) -> float:
    """Delay before ``attempt`` (1-indexed), with capped exponential growth.

    ``jitter_ratio`` interpolates between no jitter (0.0) and full jitter (1.0):
    the returned value is uniform in ``[d * (1 - jitter_ratio), d]``.
    """
    if attempt < 1:
        raise ValueError("attempt must be >= 1")
    raw = base_delay * (multiplier ** (attempt - 1))
    capped = min(raw, max_delay)
    if jitter_ratio <= 0:
        return capped
    generator = rng or random
    low = capped * (1.0 - min(jitter_ratio, 1.0))
    return generator.uniform(low, capped)


def retry(
    exceptions: type[BaseException] | tuple[type[BaseException], ...] = Exception,
    *,
    config: RetryConfig | None = None,
    max_attempts: int | None = None,
    base_delay: float | None = None,
    max_delay: float | None = None,
    multiplier: float | None = None,
    jitter_ratio: float | None = None,
    on_retry: Callable[[int, BaseException, float], None] | None = None,
    give_up_on: Iterable[type[BaseException]] = (),
    sleep: Callable[[float], None] = time.sleep,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Retry a callable on transient failure.

    Args:
        exceptions: exception types considered transient.
        config: policy defaults; individual keyword arguments override it.
        on_retry: hook invoked as ``(attempt, error, delay)`` before sleeping —
            used by the scraper to feed its adaptive rate limiter.
        give_up_on: exception types that abort immediately even if they also
            match ``exceptions`` (e.g. an auth failure is not transient).
        sleep: injectable sleep, so tests run instantly.

    Raises:
        RetryExhaustedError: when the final attempt fails.
    """
    policy = config or RetryConfig()
    attempts = max_attempts if max_attempts is not None else policy.max_attempts
    delay_base = base_delay if base_delay is not None else policy.base_delay
    delay_cap = max_delay if max_delay is not None else policy.max_delay
    growth = multiplier if multiplier is not None else policy.multiplier
    jitter = jitter_ratio if jitter_ratio is not None else policy.jitter_ratio
    fatal = tuple(give_up_on)

    if attempts < 1:
        raise ValueError("max_attempts must be >= 1")

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            last_error: BaseException | None = None
            for attempt in range(1, attempts + 1):
                try:
                    return func(*args, **kwargs)
                except fatal:
                    raise
                except exceptions as error:  # noqa: PERF203 - retry needs the loop
                    last_error = error
                    if attempt == attempts:
                        break
                    delay = compute_delay(
                        attempt,
                        base_delay=delay_base,
                        multiplier=growth,
                        max_delay=delay_cap,
                        jitter_ratio=jitter,
                    )
                    logger.warning(
                        "%s failed (attempt %d/%d), retrying in %.2fs",
                        func.__qualname__,
                        attempt,
                        attempts,
                        delay,
                        **log_context(
                            function=func.__qualname__,
                            attempt=attempt,
                            max_attempts=attempts,
                            delay_seconds=round(delay, 3),
                            error_type=type(error).__name__,
                            error=str(error)[:200],
                        ),
                    )
                    if on_retry is not None:
                        on_retry(attempt, error, delay)
                    sleep(delay)

            assert last_error is not None  # loop only breaks after an exception
            logger.error(
                "%s exhausted %d attempt(s)",
                func.__qualname__,
                attempts,
                **log_context(function=func.__qualname__, attempts=attempts),
            )
            raise RetryExhaustedError(func.__qualname__, attempts, last_error) from last_error

        return wrapper

    return decorator
