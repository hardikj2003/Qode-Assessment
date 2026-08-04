"""Core domain objects.

Two record types exist on purpose:

``RawTweet``
    What the parser can honestly extract from one ``<article>`` element. Fields
    that X did not render are ``None``, never zero — the distinction between
    "0 likes" and "like count not rendered" matters when the number feeds an
    engagement score.

``CleanTweet``
    The post-normalisation record that reaches storage and analysis. Every
    field is non-null, typed, and canonicalised.

Both use ``slots=True``. At 20k+ records the per-object saving over a plain
class is roughly 100 bytes each, and it also makes typos on attribute
assignment raise instead of silently creating a new attribute.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

from src.config.constants import ENGAGEMENT_WEIGHTS, SCHEMA_VERSION

__all__ = ["CleanTweet", "EngagementMetrics", "RawTweet"]


@dataclass(frozen=True, slots=True)
class EngagementMetrics:
    """Public interaction counts for a tweet.

    ``None`` means "X did not render this number" (common for views on older
    tweets, and for every metric when the timeline is in a degraded state).
    """

    replies: int | None = None
    reposts: int | None = None
    likes: int | None = None
    quotes: int | None = None
    views: int | None = None

    def filled(self) -> EngagementMetrics:
        """Return a copy with missing counts coerced to zero."""
        return EngagementMetrics(
            replies=self.replies or 0,
            reposts=self.reposts or 0,
            likes=self.likes or 0,
            quotes=self.quotes or 0,
            views=self.views or 0,
        )

    def weighted_total(self) -> float:
        """Single scalar combining the counts using :data:`ENGAGEMENT_WEIGHTS`.

        Reposts outweigh likes because sharing costs the sharer reputation;
        views are heavily discounted because they measure reach, not assent.
        """
        f = self.filled()
        return (
            ENGAGEMENT_WEIGHTS["likes"] * (f.likes or 0)
            + ENGAGEMENT_WEIGHTS["reposts"] * (f.reposts or 0)
            + ENGAGEMENT_WEIGHTS["replies"] * (f.replies or 0)
            + ENGAGEMENT_WEIGHTS["quotes"] * (f.quotes or 0)
            + ENGAGEMENT_WEIGHTS["views"] * (f.views or 0)
        )


@dataclass(slots=True)
class RawTweet:
    """A tweet exactly as harvested, before cleaning.

    Mutable because the collector enriches it with provenance (``source_query``,
    ``collected_at``) after the parser returns.
    """

    tweet_id: str
    username: str
    display_name: str
    timestamp: datetime
    content: str
    url: str
    engagement: EngagementMetrics = field(default_factory=EngagementMetrics)
    hashtags: tuple[str, ...] = ()
    mentions: tuple[str, ...] = ()
    cashtags: tuple[str, ...] = ()
    urls: tuple[str, ...] = ()
    is_retweet: bool = False
    is_reply: bool = False
    is_verified: bool = False
    lang: str | None = None
    source_query: str = ""
    collected_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __post_init__(self) -> None:
        if not self.tweet_id:
            raise ValueError("tweet_id is required")
        if self.timestamp.tzinfo is None:
            raise ValueError(f"timestamp for {self.tweet_id} must be timezone-aware")

    @property
    def content_hash(self) -> str:
        """Stable 16-hex-char digest of the content, used for exact dedup.

        BLAKE2b at a 8-byte digest is ~2x faster than SHA-256 here and the
        collision probability over 10^7 documents is ~3e-4, which is far below
        the near-duplicate noise floor the SimHash stage already tolerates.
        """
        return hashlib.blake2b(self.content.encode("utf-8"), digest_size=8).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        """Flatten to a storage-friendly mapping (engagement is inlined)."""
        payload = asdict(self)
        engagement = payload.pop("engagement")
        payload.update(
            {
                "replies": engagement["replies"],
                "reposts": engagement["reposts"],
                "likes": engagement["likes"],
                "quotes": engagement["quotes"],
                "views": engagement["views"],
            }
        )
        payload["hashtags"] = list(self.hashtags)
        payload["mentions"] = list(self.mentions)
        payload["cashtags"] = list(self.cashtags)
        payload["urls"] = list(self.urls)
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RawTweet:
        """Rebuild from :meth:`to_dict` output (used when resuming a run)."""
        data = dict(payload)
        engagement = EngagementMetrics(
            replies=data.pop("replies", None),
            reposts=data.pop("reposts", None),
            likes=data.pop("likes", None),
            quotes=data.pop("quotes", None),
            views=data.pop("views", None),
        )
        for key in ("timestamp", "collected_at"):
            value = data.get(key)
            if isinstance(value, str):
                data[key] = datetime.fromisoformat(value)
        for key in ("hashtags", "mentions", "cashtags", "urls"):
            if key in data and data[key] is not None:
                data[key] = tuple(data[key])
        data.pop("engagement", None)
        return cls(engagement=engagement, **data)


@dataclass(slots=True)
class CleanTweet:
    """Normalised tweet ready for storage and feature extraction."""

    tweet_id: str
    username: str
    display_name: str
    timestamp: datetime
    timestamp_ist: datetime
    content: str
    content_clean: str
    content_hash: str
    simhash: int
    url: str
    replies: int
    reposts: int
    likes: int
    quotes: int
    views: int
    engagement_total: float
    hashtags: tuple[str, ...]
    mentions: tuple[str, ...]
    cashtags: tuple[str, ...]
    tickers: tuple[str, ...]
    indices: tuple[str, ...]
    emoji_count: int
    char_count: int
    word_count: int
    has_devanagari: bool
    is_retweet: bool
    is_reply: bool
    is_verified: bool
    is_promotional: bool
    during_market_hours: bool
    lang: str
    source_query: str
    collected_at: datetime
    collection_date: str
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for key in ("hashtags", "mentions", "cashtags", "tickers", "indices"):
            payload[key] = list(getattr(self, key))
        return payload
