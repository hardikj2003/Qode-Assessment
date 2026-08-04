"""Scraper components that can be tested without a browser: parser, rate
limiter, checkpoint store, retry policy and URL construction."""

from __future__ import annotations

import random
from datetime import UTC, datetime

import pytest
from selenium.common.exceptions import NoSuchElementException

from src.config.settings import RateLimitConfig, RetryConfig
from src.scraper.checkpoint import CheckpointStore, ScrapeCheckpoint
from src.scraper.collector import build_search_url
from src.scraper.parser import TweetParseError, parse_article, parse_count, parse_many
from src.scraper.rate_limiter import AdaptiveRateLimiter
from src.utils.retry import RetryExhaustedError, compute_delay, retry


class TestParseCount:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("42", 42),
            ("1,204", 1204),
            ("12.4K", 12_400),
            ("3.1M", 3_100_000),
            ("2B", 2_000_000_000),
            ("2L", 200_000),      # lakh, India locale
            ("1.2Cr", 12_000_000),  # crore
            ("0", 0),
        ],
    )
    def test_parses_abbreviated_counts(self, raw, expected):
        assert parse_count(raw) == expected

    @pytest.mark.parametrize("raw", [None, "", "   ", "abc", "twelve"])
    def test_unparseable_returns_none_not_zero(self, raw):
        # The distinction matters: "not rendered" is not the same as "zero".
        assert parse_count(raw) is None


class TestParseArticle:
    def test_extracts_every_required_field(self, article_html):
        tweet = parse_article(article_html, source_query="#banknifty")

        assert tweet.tweet_id == "1811234567890123456"
        assert tweet.username == "quantdeskindia"
        assert tweet.display_name == "Quant Desk India"
        assert tweet.timestamp == datetime(2025, 7, 11, 6, 42, 13, tzinfo=UTC)
        assert tweet.url.endswith("/status/1811234567890123456")
        assert tweet.source_query == "#banknifty"
        assert tweet.is_verified is True
        assert tweet.lang == "en"

    def test_engagement_read_from_aria_labels(self, article_html):
        # aria-labels carry exact counts; the visible text is abbreviated.
        tweet = parse_article(article_html)
        assert tweet.engagement.replies == 42
        assert tweet.engagement.reposts == 318
        assert tweet.engagement.likes == 1204
        assert tweet.engagement.views == 84512

    def test_emoji_recovered_from_image_alt_text(self, article_html):
        # X renders emoji as <img alt="🚀">; a naive get_text() loses them.
        assert "🚀" in parse_article(article_html).content

    def test_text_spans_are_reassembled_without_welding_words(self, article_html):
        content = parse_article(article_html).content
        assert "Sharp reversal on #BankNifty" in content
        assert "52180 holds" in content

    def test_entities_extracted(self, article_html):
        tweet = parse_article(article_html)
        assert "banknifty" in tweet.hashtags
        assert "nsedeepak" in tweet.mentions
        assert "HDFCBANK" in tweet.cashtags
        assert any("t.co" in url for url in tweet.urls)

    def test_devanagari_and_styled_latin(self, article_html_hindi):
        tweet = parse_article(article_html_hindi)
        assert tweet.username == "bazaarkibaat"
        assert tweet.lang == "hi"
        assert "NIFTY" in tweet.content  # 𝗡𝗜𝗙𝗧𝗬 folded
        assert "तेजी" in tweet.content
        assert "📈" in tweet.content

    def test_views_absent_stays_none(self, article_html_hindi):
        assert parse_article(article_html_hindi).engagement.views is None

    def test_missing_permalink_raises(self):
        with pytest.raises(TweetParseError, match="permalink"):
            parse_article("<article><div>no link here</div></article>")

    def test_missing_timestamp_raises(self):
        html = '<article><a href="/user/status/123">x</a></article>'
        with pytest.raises(TweetParseError, match="timestamp"):
            parse_article(html)

    def test_empty_content_raises(self):
        html = (
            '<article><a href="/u/status/1"><time datetime="2025-07-11T06:00:00Z">1h</time>'
            "</a></article>"
        )
        with pytest.raises(TweetParseError, match="empty content"):
            parse_article(html)

    def test_parse_many_tolerates_bad_fragments(self, article_html):
        tweets, failures = parse_many([article_html, "<article>junk</article>", article_html])
        assert len(tweets) == 2
        assert failures == 1


class TestSearchUrl:
    def test_uses_the_latest_tab(self):
        # The Top tab is engagement-ranked and cannot cover a 24h window.
        assert "f=live" in build_search_url("#nifty50")

    def test_query_is_url_encoded(self):
        url = build_search_url("#nifty50 #banknifty")
        assert "%23nifty50" in url
        assert " " not in url


class TestRateLimiter:
    def _limiter(self, **overrides):
        slept: list[float] = []
        clock = {"t": 0.0}

        def fake_sleep(seconds: float) -> None:
            slept.append(seconds)
            clock["t"] += seconds

        config = RateLimitConfig(
            capacity=3, refill_per_second=1.0, backoff_base_seconds=2.0, **overrides
        )
        limiter = AdaptiveRateLimiter(
            config,
            sleep=fake_sleep,
            monotonic=lambda: clock["t"],
            rng=random.Random(42),
        )
        return limiter, slept, clock

    def test_burst_is_free_then_the_bucket_throttles(self):
        limiter, slept, _ = self._limiter()
        for _ in range(3):
            assert limiter.acquire() == 0.0  # capacity absorbs the burst
        assert limiter.acquire() > 0.0
        assert slept

    def test_tokens_refill_over_time(self):
        limiter, _, clock = self._limiter()
        for _ in range(3):
            limiter.acquire()
        clock["t"] += 10.0  # plenty of refill
        assert limiter.acquire() == 0.0

    def test_throttle_halves_the_rate_and_returns_a_penalty(self):
        limiter, _, _ = self._limiter()
        before = limiter.current_rate
        penalty = limiter.report_throttle(reason="test")
        assert penalty > 0
        assert limiter.current_rate < before
        assert limiter.stats.throttle_events == 1

    def test_backoff_escalates(self):
        limiter, _, _ = self._limiter()
        first = limiter.report_throttle()
        second = limiter.report_throttle()
        assert second > first

    def test_backoff_is_capped(self):
        limiter, _, _ = self._limiter(backoff_max_seconds=10.0)
        for _ in range(12):
            penalty = limiter.report_throttle()
        assert penalty <= 10.0 * 1.5  # cap plus jitter headroom

    def test_rate_never_falls_to_zero(self):
        limiter, _, _ = self._limiter()
        for _ in range(20):
            limiter.report_throttle()
        assert limiter.current_rate > 0

    def test_recovery_requires_a_success_streak(self):
        limiter, _, _ = self._limiter()
        limiter.report_throttle()
        throttled_rate = limiter.current_rate
        for _ in range(limiter.RECOVERY_STREAK):
            limiter.report_success()
        assert limiter.current_rate > throttled_rate

    def test_success_resets_the_throttle_counter(self):
        limiter, _, _ = self._limiter()
        limiter.report_throttle()
        assert limiter.consecutive_throttles == 1
        limiter.report_success()
        assert limiter.consecutive_throttles == 0

    def test_cooldown_refills_the_bucket(self):
        limiter, slept, _ = self._limiter()
        for _ in range(3):
            limiter.acquire()
        limiter.cooldown(60.0)
        assert limiter.stats.cooldowns == 1
        assert any(s > 30 for s in slept)
        assert limiter.acquire() == 0.0

    def test_zero_tokens_rejected(self):
        limiter, _, _ = self._limiter()
        with pytest.raises(ValueError, match="positive"):
            limiter.acquire(0)


class TestRetry:
    def test_succeeds_after_transient_failures(self):
        attempts = {"n": 0}

        @retry(ValueError, max_attempts=3, base_delay=0.0, sleep=lambda _: None)
        def flaky() -> str:
            attempts["n"] += 1
            if attempts["n"] < 3:
                raise ValueError("transient")
            return "ok"

        assert flaky() == "ok"
        assert attempts["n"] == 3

    def test_raises_after_exhaustion_and_chains_the_cause(self):
        @retry(ValueError, max_attempts=2, base_delay=0.0, sleep=lambda _: None)
        def always_fails() -> None:
            raise ValueError("nope")

        with pytest.raises(RetryExhaustedError) as info:
            always_fails()
        assert isinstance(info.value.__cause__, ValueError)
        assert info.value.attempts == 2

    def test_unlisted_exceptions_propagate_immediately(self):
        calls = {"n": 0}

        @retry(ValueError, max_attempts=3, base_delay=0.0, sleep=lambda _: None)
        def wrong_error() -> None:
            calls["n"] += 1
            raise TypeError("not retryable")

        with pytest.raises(TypeError):
            wrong_error()
        assert calls["n"] == 1

    def test_give_up_on_skips_retries(self):
        calls = {"n": 0}

        @retry(
            Exception, max_attempts=5, base_delay=0.0, give_up_on=(KeyError,),
            sleep=lambda _: None,
        )
        def fatal() -> None:
            calls["n"] += 1
            raise KeyError("permanent")

        with pytest.raises(KeyError):
            fatal()
        assert calls["n"] == 1

    def test_on_retry_hook_is_called(self):
        seen: list[int] = []

        @retry(
            ValueError, max_attempts=3, base_delay=0.0,
            on_retry=lambda attempt, _error, _delay: seen.append(attempt),
            sleep=lambda _: None,
        )
        def flaky() -> None:
            raise ValueError("x")

        with pytest.raises(RetryExhaustedError):
            flaky()
        assert seen == [1, 2]

    def test_delay_grows_and_is_capped(self):
        kwargs = {"base_delay": 1.0, "multiplier": 2.0, "max_delay": 8.0, "jitter_ratio": 0.0}
        delays = [compute_delay(a, **kwargs) for a in range(1, 6)]
        assert delays == [1.0, 2.0, 4.0, 8.0, 8.0]

    def test_jitter_stays_within_bounds(self):
        rng = random.Random(1)
        for _ in range(50):
            delay = compute_delay(
                3, base_delay=1.0, multiplier=2.0, max_delay=100.0,
                jitter_ratio=0.5, rng=rng,
            )
            assert 2.0 <= delay <= 4.0

    def test_preserves_function_metadata(self):
        @retry(ValueError, config=RetryConfig())
        def documented() -> None:
            """Docstring."""

        assert documented.__name__ == "documented"
        assert documented.__doc__ == "Docstring."


class TestCheckpointStore:
    def test_round_trips_progress(self, tmp_path):
        store = CheckpointStore(tmp_path)
        now = datetime.now(UTC)
        checkpoint = ScrapeCheckpoint(
            run_id="abc123", started_at=now, updated_at=now, target_tweets=2000,
            tweets_collected=450, query_yield={"#nifty50": 450},
        )
        store.save(checkpoint)

        restored = CheckpointStore(tmp_path).load()
        assert restored is not None
        assert restored.run_id == "abc123"
        assert restored.tweets_collected == 450
        assert restored.query_yield == {"#nifty50": 450}

    def test_no_checkpoint_returns_none(self, tmp_path):
        assert CheckpointStore(tmp_path).load() is None

    def test_corrupt_state_degrades_to_a_fresh_run(self, tmp_path):
        (tmp_path / "scrape_state.json").write_text("{ broken", encoding="utf-8")
        assert CheckpointStore(tmp_path).load() is None

    def test_unsupported_version_is_rejected(self, tmp_path):
        (tmp_path / "scrape_state.json").write_text(
            '{"version": 99, "run_id": "x", "started_at": "2025-01-01T00:00:00+00:00",'
            '"updated_at": "2025-01-01T00:00:00+00:00", "target_tweets": 10}',
            encoding="utf-8",
        )
        assert CheckpointStore(tmp_path).load() is None

    def test_seen_ids_persist_across_instances(self, tmp_path):
        store = CheckpointStore(tmp_path)
        assert store.mark_seen("111") is True
        assert store.mark_seen("111") is False  # already known
        store.mark_seen("222")
        store.flush_seen()

        reloaded = CheckpointStore(tmp_path)
        seen = reloaded.load_seen()
        assert seen == {"111", "222"}
        assert reloaded.has_seen("111")

    def test_truncated_final_line_is_discarded(self, tmp_path):
        store = CheckpointStore(tmp_path)
        store.mark_seen("111")
        store.flush_seen()
        # Simulate a crash mid-append.
        with (tmp_path / "seen_ids.txt").open("a", encoding="utf-8") as handle:
            handle.write("22partial")

        seen = CheckpointStore(tmp_path).load_seen()
        assert seen == {"111"}

    def test_seen_set_is_shared_by_reference(self, tmp_path):
        store = CheckpointStore(tmp_path)
        alias = store.seen_ids
        store.mark_seen("999")
        # The collector relies on this aliasing to avoid copying the set.
        assert "999" in alias

    def test_clear_removes_everything(self, tmp_path):
        store = CheckpointStore(tmp_path)
        store.mark_seen("1")
        store.save(
            ScrapeCheckpoint(
                run_id="r", started_at=datetime.now(UTC), updated_at=datetime.now(UTC),
                target_tweets=10,
            )
        )
        store.clear()
        assert CheckpointStore(tmp_path).load() is None
        assert CheckpointStore(tmp_path).load_seen() == set()

    def test_zero_yield_run_does_not_persist_exhausted_queries(self, tmp_path):
        """A run that collects nothing must not poison later runs.

        Regression guard. An unauthenticated run marked every query exhausted;
        that state persisted, and every subsequent run then exited immediately
        with "nothing to do" — opening and closing the browser before the
        operator could even log in. A transient failure must stay transient.
        """
        from src.config.settings import ScraperConfig
        from src.scraper.collector import TweetCollector

        config = ScraperConfig(
            queries=("#nifty50", "#sensex"),
            target_tweets=10,
            max_runtime_seconds=5,
            element_timeout=1,
            scroll_pause_range=(0.0, 0.0),
            rate_limit=RateLimitConfig(capacity=10, refill_per_second=1000.0),
        )

        class DeadDriver:
            """A driver that renders nothing, as X does for a logged-out client."""

            def get(self, url): return None
            def execute_script(self, script, *args): return [] if "querySelector" in script else [0, 0, 0]
            def find_elements(self, by, value): return []
            def find_element(self, by, value): raise NoSuchElementException(value)
            def refresh(self): return None

        collector = TweetCollector(
            DeadDriver(), config, checkpoint_dir=tmp_path, run_id="zero-yield"
        )
        assert collector.collect(resume=False) == []

        restored = CheckpointStore(tmp_path).load()
        assert restored is not None
        assert restored.tweets_collected == 0
        assert restored.exhausted_queries == []

    def test_completed_run_does_not_block_the_next_one(self, tmp_path):
        """A finished run must not permanently disable collection.

        Regression guard. `tweets_collected` is per-run but was persisted and
        compared against the *new* run's target, so once a run met its goal
        every later `collect` exited before the loop started — the browser
        opened and closed having done nothing.
        """
        from src.config.settings import ScraperConfig
        from src.scraper.collector import TweetCollector

        store = CheckpointStore(tmp_path)
        now = datetime.now(UTC)
        store.save(
            ScrapeCheckpoint(
                run_id="finished", started_at=now, updated_at=now,
                target_tweets=10, tweets_collected=231,
            )
        )
        for tweet_id in ("111", "222"):
            store.mark_seen(tweet_id)
        store.flush_seen()

        collector = TweetCollector(
            object(), ScraperConfig(target_tweets=100), checkpoint_dir=tmp_path
        )
        checkpoint = collector._init_checkpoint(resume=True)

        # A fresh run...
        assert checkpoint.tweets_collected == 0
        assert checkpoint.target_tweets == 100
        assert checkpoint.run_id != "finished"
        # ...but the seen set survives, so collection stays incremental.
        assert collector._seen == {"111", "222"}

    def test_genuinely_interrupted_run_still_resumes(self, tmp_path):
        """The complement: an unfinished run must keep its progress."""
        from src.config.settings import ScraperConfig
        from src.scraper.collector import TweetCollector

        store = CheckpointStore(tmp_path)
        now = datetime.now(UTC)
        store.save(
            ScrapeCheckpoint(
                run_id="interrupted", started_at=now, updated_at=now,
                target_tweets=2000, tweets_collected=450,
                query_yield={"#nifty50": 450},
            )
        )

        collector = TweetCollector(
            object(), ScraperConfig(target_tweets=2000), checkpoint_dir=tmp_path
        )
        checkpoint = collector._init_checkpoint(resume=True)

        assert checkpoint.run_id == "interrupted"
        assert checkpoint.tweets_collected == 450

    def test_memory_estimate_scales(self, tmp_path):
        store = CheckpointStore(tmp_path)
        for i in range(1000):
            store.mark_seen(str(i))
        assert store.estimated_memory_bytes > 0
        assert store.seen_count == 1000
