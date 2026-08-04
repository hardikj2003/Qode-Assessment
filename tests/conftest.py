"""Shared fixtures.

Every fixture is deterministic: fixed seeds, a pinned reference time, and
``tmp_path`` for anything touching disk. A test suite that depends on wall-clock
time or on the machine's filesystem state is a test suite that fails on Fridays.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from src.config.settings import AppConfig, load_config
from src.models.tweet import EngagementMetrics, RawTweet

FIXTURE_DIR = Path(__file__).parent / "fixtures"

#: Pinned "now". Chosen as a Friday inside NSE market hours (14:30 IST) so that
#: market-hours and weekday logic are exercised on the happy path by default.
REFERENCE_TIME = datetime(2025, 7, 11, 9, 0, 0, tzinfo=UTC)


@pytest.fixture
def reference_time() -> datetime:
    return REFERENCE_TIME


@pytest.fixture
def config(tmp_path: Path) -> AppConfig:
    """Application config redirected entirely into ``tmp_path``."""
    base = load_config()
    return dataclasses.replace(
        base,
        storage=dataclasses.replace(base.storage, root=str(tmp_path / "data")),
        visualization=dataclasses.replace(
            base.visualization,
            output_dir=str(tmp_path / "figures"),
            export_html=False,
            export_png=False,
        ),
        logging=dataclasses.replace(base.logging, dir=str(tmp_path / "logs"), console=False),
        pipeline=dataclasses.replace(base.pipeline, output_dir=str(tmp_path / "output")),
    )


def make_tweet(
    tweet_id: str = "1811234567890123456",
    *,
    username: str = "trader_one",
    content: str = "#nifty50 strong breakout above 24000, bullish momentum 🚀",
    minutes_ago: int = 30,
    likes: int | None = 120,
    reposts: int | None = 30,
    replies: int | None = 8,
    views: int | None = 4500,
    is_verified: bool = False,
    is_retweet: bool = False,
    source_query: str = "#nifty50",
    timestamp: datetime | None = None,
) -> RawTweet:
    """Build a :class:`RawTweet` with sensible defaults.

    Keyword-only overrides so a test states exactly the one property it cares
    about, and the rest stays boring.
    """
    return RawTweet(
        tweet_id=tweet_id,
        username=username,
        display_name=username.replace("_", " ").title(),
        timestamp=timestamp or (REFERENCE_TIME - timedelta(minutes=minutes_ago)),
        content=content,
        url=f"https://x.com/{username}/status/{tweet_id}",
        engagement=EngagementMetrics(
            replies=replies, reposts=reposts, likes=likes, quotes=0, views=views
        ),
        is_verified=is_verified,
        is_retweet=is_retweet,
        source_query=source_query,
        collected_at=REFERENCE_TIME,
    )


@pytest.fixture
def raw_tweet() -> RawTweet:
    return make_tweet()


@pytest.fixture
def raw_tweets() -> list[RawTweet]:
    """A small, varied corpus covering the interesting cases."""
    bodies = [
        "#nifty50 strong breakout above 24000, bullish momentum building 🚀",
        "#banknifty breakdown below 52000, bearish. Short buildup visible 📉",
        "Buy RELIANCE above 2950 SL 2900 target 3050 #intraday",
        "Buy TCS above 3900 SL 3850 target 4000 #intraday",
        "#sensex flat session, no clear direction today",
        "𝗡𝗜𝗙𝗧𝗬 में तेजी, 24500 के ऊपर बंद #nifty50",
        "Join our telegram for free tips, guaranteed profit! #banknifty",
        "not bullish on #nifty50 at all, avoid longs here",
    ]
    return [
        make_tweet(
            tweet_id=str(1811234567890123456 + index),
            username=f"trader_{index % 4}",
            content=body,
            minutes_ago=15 * (index + 1),
            likes=10 * (index + 1),
            is_verified=index == 0,
        )
        for index, body in enumerate(bodies)
    ]


@pytest.fixture
def clean_frame(raw_tweets: list[RawTweet], config: AppConfig) -> pd.DataFrame:
    """Cleaned tweets as a DataFrame, ready for the analysis layer."""
    from src.preprocessing.cleaner import TweetCleaner

    cleaner = TweetCleaner(config.preprocessing, reference_time=REFERENCE_TIME)
    cleaned = cleaner.clean_batch(raw_tweets)
    return pd.DataFrame([tweet.to_dict() for tweet in cleaned])


@pytest.fixture
def pipeline(config):
    """A Pipeline pinned to the fixture reference time.

    Without pinning, the fixture tweets (dated relative to REFERENCE_TIME) fall
    outside the cleaner's 24-hour window and every stage sees an empty frame.
    """
    from src.pipeline.orchestrator import Pipeline

    return Pipeline(config, run_id="test-run", reference_time=REFERENCE_TIME)


@pytest.fixture
def article_html() -> str:
    return (FIXTURE_DIR / "tweet_article.html").read_text(encoding="utf-8")


@pytest.fixture
def article_html_hindi() -> str:
    return (FIXTURE_DIR / "tweet_article_hindi.html").read_text(encoding="utf-8")


@pytest.fixture(autouse=True)
def isolated_metrics() -> Iterator[None]:
    """Reset the process-wide registries between tests.

    Without this, counters accumulate across the suite and any assertion on a
    metric value becomes order-dependent — a classic source of tests that pass
    alone and fail together.
    """
    from src.utils.metrics import DEFAULT_METRICS
    from src.utils.timing import DEFAULT_REGISTRY

    DEFAULT_METRICS.clear()
    DEFAULT_REGISTRY.clear()
    yield
    DEFAULT_METRICS.clear()
    DEFAULT_REGISTRY.clear()
