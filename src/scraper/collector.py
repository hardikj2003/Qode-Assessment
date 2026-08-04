"""Collection orchestrator.

Owns the loop that turns a list of search queries into a stream of
:class:`RawTweet`. Everything it needs is injected — driver, rate limiter,
checkpoint store — so the loop itself can be exercised with fakes.

Design notes worth reading before changing anything here:

**Round-robin over queries, not depth-first.** Draining ``#nifty50`` to
exhaustion before starting ``#sensex`` collects a corpus whose first half is
older than its second half, and spends the longest scroll sessions (the ones
most likely to trip throttling) on a single endpoint. Rotating after a fixed
yield keeps every query's results near the front of its timeline, where they
are freshest and cheapest to reach.

**Parsing runs in a thread pool.** ``lxml`` releases the GIL while parsing, so
this is real parallelism, and it happens *while* the browser is sleeping
between scrolls — the parse cost is almost entirely hidden behind delays the
politeness budget mandates anyway.

**Bounded memory.** Harvested HTML is parsed and discarded batch by batch; the
only unbounded structures are the seen-ID set and the output list, both of which
are O(tweets) with small constants. Callers wanting true streaming can consume
:meth:`iter_tweets` instead of :meth:`collect`.
"""

from __future__ import annotations

import time
import uuid
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import quote_plus

from selenium.common.exceptions import TimeoutException, WebDriverException

from src.config.constants import SEARCH_TAB_LATEST, X_SEARCH_URL
from src.config.settings import ScraperConfig
from src.models.tweet import RawTweet
from src.scraper.checkpoint import CheckpointStore, ScrapeCheckpoint
from src.scraper.parser import parse_many
from src.scraper.rate_limiter import AdaptiveRateLimiter
from src.scraper.scroller import ScrollHarvester
from src.utils import metrics as metric_names
from src.utils.logging_config import get_logger, log_context
from src.utils.metrics import DEFAULT_METRICS, MetricsRegistry
from src.utils.progress import ProgressReporter
from src.utils.retry import retry

if TYPE_CHECKING:  # pragma: no cover - typing only
    from selenium.webdriver.chrome.webdriver import WebDriver

__all__ = ["TweetCollector", "build_search_url"]

logger = get_logger(__name__)

#: Size of the recent-ID window handed to the browser for pre-filtering.
_RECENT_WINDOW = 500


def build_search_url(query: str, *, tab: str = SEARCH_TAB_LATEST) -> str:
    """Build an X search URL.

    ``f=live`` selects the "Latest" tab. This is not cosmetic: the default
    "Top" tab is engagement-ranked and both omits recent low-engagement tweets
    and repeats popular ones, which makes a 24-hour sweep impossible.
    """
    return f"{X_SEARCH_URL}?q={quote_plus(query)}&src=typed_query&f={tab}"


class TweetCollector:
    """Collects tweets for a set of queries, resumably."""

    def __init__(
        self,
        driver: WebDriver,
        config: ScraperConfig,
        *,
        checkpoint_dir: Path | str,
        rate_limiter: AdaptiveRateLimiter | None = None,
        metrics: MetricsRegistry | None = None,
        run_id: str | None = None,
    ) -> None:
        self._driver = driver
        self._config = config
        self._limiter = rate_limiter or AdaptiveRateLimiter(config.rate_limit)
        self._metrics = metrics or DEFAULT_METRICS
        self._store = CheckpointStore(checkpoint_dir)
        self._harvester = ScrollHarvester(driver, config)
        self._run_id = run_id or uuid.uuid4().hex[:12]

        # Single source of truth for deduplication: the store owns the set and
        # the collector holds a reference to it. `_recent` is a bounded FIFO of
        # genuinely recent IDs, used only for browser-side pre-filtering.
        self._recent: deque[str] = deque(maxlen=_RECENT_WINDOW)
        self._checkpoint: ScrapeCheckpoint | None = None
        self._deadline: float = 0.0

    @property
    def _seen(self) -> set[str]:
        return self._store.seen_ids

    # -- lifecycle ---------------------------------------------------------- #
    def _init_checkpoint(self, *, resume: bool) -> ScrapeCheckpoint:
        """Load a resumable checkpoint, or start a new run.

        The checkpoint carries two independent things, and conflating them is a
        trap:

        * **Progress counters** describe *one* collection run. They are only
          meaningful while that run is unfinished.
        * **The seen-ID set** describes everything ever collected. It must
          survive across runs — that is what makes collection incremental
          rather than repeatedly re-harvesting the same timeline.

        So a checkpoint whose target was already met is treated as a *finished*
        run, not a resumable one: progress resets, the seen set is kept. Without
        that distinction a completed run permanently blocks every later one,
        because ``tweets_collected >= target`` is true before the loop starts.
        """
        if resume:
            existing = self._store.load()
            if existing is not None:
                self._store.load_seen()

                if existing.tweets_collected >= self._config.target_tweets:
                    logger.info(
                        "previous run already reached its goal (%d tweets); starting a "
                        "new run and keeping %d seen ids so collection stays incremental",
                        existing.tweets_collected,
                        self._store.seen_count,
                        **log_context(
                            previous_run_id=existing.run_id,
                            previous_collected=existing.tweets_collected,
                            target=self._config.target_tweets,
                            seen_ids_retained=self._store.seen_count,
                        ),
                    )
                else:
                    existing.target_tweets = self._config.target_tweets
                    return existing
        else:
            self._store.clear()

        now = datetime.now(UTC)
        return ScrapeCheckpoint(
            run_id=self._run_id,
            started_at=now,
            updated_at=now,
            target_tweets=self._config.target_tweets,
        )

    @property
    def checkpoint(self) -> ScrapeCheckpoint | None:
        return self._checkpoint

    @property
    def rate_limiter(self) -> AdaptiveRateLimiter:
        return self._limiter

    # -- navigation --------------------------------------------------------- #
    @retry((TimeoutException, WebDriverException), max_attempts=3, base_delay=4.0)
    def _navigate(self, query: str) -> None:
        """Load a query's Latest timeline, retrying transient failures."""
        url = build_search_url(query)
        self._limiter.acquire(label=f"navigate {query}")
        logger.info("loading query %r", query, **log_context(query=query, url=url))
        self._driver.get(url)
        self._metrics.increment(metric_names.SCRAPE_PAGE_LOADS)
        self._harvester.reset()

    # -- main loop ---------------------------------------------------------- #
    def iter_tweets(self, *, resume: bool = True) -> Iterator[RawTweet]:
        """Yield tweets until the target, deadline or query exhaustion.

        Streaming rather than list-returning so a caller can write to storage
        incrementally and keep peak memory flat regardless of target size.
        """
        self._checkpoint = self._init_checkpoint(resume=resume)
        checkpoint = self._checkpoint
        self._deadline = time.monotonic() + self._config.max_runtime_seconds
        cutoff = datetime.now(UTC) - timedelta(hours=self._config.lookback_hours)

        queries = [q for q in self._config.queries if q not in checkpoint.exhausted_queries]
        if not queries:
            logger.warning("every configured query is marked exhausted; nothing to do")
            return

        progress = ProgressReporter(
            "collecting tweets", total=self._config.target_tweets, unit="tweet"
        )
        progress.update(checkpoint.tweets_collected)
        since_checkpoint = 0

        # `lxml` releases the GIL, so threads give real parallelism here, and
        # the work overlaps the mandatory inter-scroll sleeps.
        pool = ThreadPoolExecutor(
            max_workers=self._config.parse_workers, thread_name_prefix="parse"
        )
        try:
            query_index = 0
            while queries and checkpoint.tweets_collected < checkpoint.target_tweets:
                if time.monotonic() >= self._deadline:
                    logger.warning(
                        "runtime budget of %ds exhausted; stopping with %d tweets",
                        self._config.max_runtime_seconds,
                        checkpoint.tweets_collected,
                    )
                    break

                query = queries[query_index % len(queries)]
                produced = 0

                try:
                    self._navigate(query)
                except Exception as error:  # noqa: BLE001 - one bad query must not end the run
                    logger.error(
                        "could not load query %r: %s", query, error,
                        **log_context(query=query, error_type=type(error).__name__),
                    )
                    queries.remove(query)
                    continue

                for tweet in self._harvest_query(query, cutoff, pool):
                    yield tweet
                    produced += 1
                    since_checkpoint += 1
                    checkpoint.tweets_collected += 1
                    checkpoint.query_yield[query] = checkpoint.query_yield.get(query, 0) + 1
                    progress.update(1, postfix={"query": query})

                    if since_checkpoint >= self._config.checkpoint_every:
                        self._store.save(checkpoint)
                        since_checkpoint = 0

                    if checkpoint.tweets_collected >= checkpoint.target_tweets:
                        break
                    if produced >= self._config.rotate_after_new_tweets:
                        break

                if produced == 0:
                    logger.info(
                        "query %r produced nothing new; marking exhausted", query,
                        **log_context(query=query),
                    )
                    checkpoint.exhausted_queries.append(query)
                    queries.remove(query)
                    if not queries:
                        break
                    continue

                self._metrics.increment(metric_names.SCRAPE_QUERY_ROTATIONS)
                query_index += 1
        finally:
            pool.shutdown(wait=True)
            # A run that produced nothing at all did not exhaust its queries —
            # it failed. The usual causes are an unauthenticated session, a
            # network problem or a DOM change, all of which are transient and
            # none of which are a property of the query. Persisting "exhausted"
            # here would poison every later run: the collector would skip
            # straight to "nothing to do" and exit before the operator could
            # even see the browser. Clearing it keeps a transient failure
            # transient.
            if checkpoint.tweets_collected == 0 and checkpoint.exhausted_queries:
                logger.warning(
                    "run collected nothing; clearing %d exhausted-query marks so the "
                    "next run retries them",
                    len(checkpoint.exhausted_queries),
                    **log_context(cleared=list(checkpoint.exhausted_queries)),
                )
                checkpoint.exhausted_queries.clear()

            self._store.save(checkpoint)
            progress.close()
            self._record_final_metrics(checkpoint)

    def _harvest_query(
        self,
        query: str,
        cutoff: datetime,
        pool: ThreadPoolExecutor,
    ) -> Iterator[RawTweet]:
        """Scroll one query's timeline, yielding fresh in-window tweets."""
        if not self._harvester.wait_for_timeline():
            if self._harvester.detect_throttle():
                self._handle_throttle("empty timeline with throttle marker")
            return

        empty_streak = 0
        for scroll_index in range(self._config.max_scrolls_per_query):
            if time.monotonic() >= self._deadline:
                return

            outcome = self._harvester.scroll_step(self._seen, self._recent)
            self._metrics.increment(metric_names.SCRAPE_SCROLLS)
            batch = outcome.batch

            if not batch.fragments:
                empty_streak += 1
                if self._harvester.detect_throttle():
                    self._handle_throttle("no articles after scroll")
                    empty_streak = 0
                    continue
                if empty_streak >= self._config.empty_scroll_patience:
                    logger.info(
                        "query %r: %d consecutive empty scrolls, rotating",
                        query, empty_streak, **log_context(query=query),
                    )
                    return
                if outcome.at_bottom:
                    logger.info("query %r: reached end of timeline", query)
                    return
                # A jiggle often forces X to re-render skipped cells.
                self._harvester.jiggle()
                continue

            empty_streak = 0
            self._limiter.report_success()
            self._metrics.increment(metric_names.SCRAPE_TWEETS_HARVESTED, len(batch.fragments))

            # Parse off the critical path. The browser is idle here anyway.
            future = pool.submit(parse_many, batch.fragments, source_query=query)
            tweets, failures = future.result()
            if failures:
                self._metrics.increment(metric_names.SCRAPE_PARSE_FAILURES, failures)

            stale_at_cutoff = 0
            for tweet in tweets:
                if not self._store.mark_seen(tweet.tweet_id):
                    self._metrics.increment(metric_names.SCRAPE_DUPLICATES_SKIPPED)
                    continue
                self._recent.append(tweet.tweet_id)

                if tweet.timestamp < cutoff:
                    stale_at_cutoff += 1
                    self._metrics.increment(metric_names.SCRAPE_OUT_OF_WINDOW)
                    continue

                self._metrics.increment(metric_names.SCRAPE_TWEETS_ACCEPTED)
                self._metrics.increment_labelled("scrape.accepted_by_query", query)
                yield tweet

            # The Latest tab is chronological, so once a whole screen predates
            # the window there is nothing newer further down. Requiring the
            # entire batch (not just one tweet) guards against a single pinned
            # or out-of-order cell ending the sweep prematurely.
            if tweets and stale_at_cutoff == len(tweets):
                logger.info(
                    "query %r: passed the %dh window at scroll %d",
                    query, self._config.lookback_hours, scroll_index,
                    **log_context(query=query, scroll=scroll_index),
                )
                return

            if outcome.at_bottom:
                logger.info("query %r: reached end of timeline", query)
                return

    def _handle_throttle(self, reason: str) -> None:
        """Back off, escalating to a full cooldown if throttling persists."""
        self._metrics.increment(metric_names.SCRAPE_THROTTLE_EVENTS)
        penalty = self._limiter.report_throttle(reason=reason)

        if self._limiter.consecutive_throttles >= self._config.cooldown_after_throttles:
            self._limiter.cooldown(self._config.cooldown_seconds)
            try:
                self._driver.refresh()
            except WebDriverException as error:  # pragma: no cover - driver dependent
                logger.warning("refresh after cooldown failed: %s", error)
        else:
            time.sleep(penalty)

    def _record_final_metrics(self, checkpoint: ScrapeCheckpoint) -> None:
        self._metrics.set_gauge("scrape.seen_ids", float(self._store.seen_count))
        self._metrics.set_gauge(
            "scrape.seen_ids_memory_mb",
            self._store.estimated_memory_bytes / (1024 * 1024),
        )
        self._metrics.set_gauge("scrape.final_rate_per_second", self._limiter.current_rate)
        logger.info(
            "collection finished: %d tweets across %d queries",
            checkpoint.tweets_collected,
            len(checkpoint.query_yield),
            **log_context(
                run_id=checkpoint.run_id,
                tweets_collected=checkpoint.tweets_collected,
                query_yield=checkpoint.query_yield,
                rate_limiter=self._limiter.stats.as_dict(),
            ),
        )

    def collect(self, *, resume: bool = True) -> list[RawTweet]:
        """Eager wrapper around :meth:`iter_tweets`.

        Convenient for the default 2,000-tweet run, where holding the corpus in
        memory costs a few megabytes. Past roughly 100k tweets, consume
        :meth:`iter_tweets` and write incrementally instead.
        """
        return list(self.iter_tweets(resume=resume))
