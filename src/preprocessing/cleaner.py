"""Cleaning and normalisation: :class:`RawTweet` to :class:`CleanTweet`.

Two text fields survive cleaning, on purpose:

``content``
    Unicode-normalised but otherwise faithful. This is what a human reads when
    auditing a signal, and it keeps emoji, casing and punctuation — all of which
    carry sentiment.

``content_clean``
    Aggressively stripped: no URLs, no emoji, no ``@handles``, lower-cased,
    whitespace collapsed. This is what feeds TF-IDF and the keyword lexicon.
    Vectorising the raw text would let ``t.co`` shortlinks and handles dominate
    the vocabulary while adding nothing about market direction.

Discarding one for the other is the common mistake — they answer different
questions and the storage cost of keeping both is a few MB per 20k tweets.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

from src.config.constants import (
    INDEX_ALIASES,
    IST_OFFSET_MINUTES,
    MARKET_CLOSE_IST,
    MARKET_OPEN_IST,
    NSE_TICKERS,
    PROMOTIONAL_TERMS,
)
from src.config.settings import PreprocessingConfig
from src.models.tweet import CleanTweet, RawTweet
from src.preprocessing.deduplicator import Deduplicator
from src.utils import metrics as metric_names
from src.utils.logging_config import get_logger, log_context
from src.utils.metrics import DEFAULT_METRICS, MetricsRegistry
from src.utils.text import (
    collapse_whitespace,
    count_emoji,
    extract_cashtags,
    extract_hashtags,
    extract_mentions,
    has_devanagari,
    normalize_unicode,
    simhash,
    strip_emoji,
    strip_retweet_prefix,
    strip_urls,
    tokenize,
)

__all__ = ["CleaningStats", "TweetCleaner"]

logger = get_logger(__name__)

IST = timezone(timedelta(minutes=IST_OFFSET_MINUTES), name="IST")

#: Alias keys sorted longest-first so "bank nifty" is matched before "nifty"
#: and the two-word form is not shadowed by its own substring.
_SORTED_INDEX_ALIASES: tuple[tuple[str, str], ...] = tuple(
    sorted(INDEX_ALIASES.items(), key=lambda item: -len(item[0]))
)


@dataclass(slots=True)
class CleaningStats:
    """Outcome counters for a cleaning pass."""

    received: int = 0
    emitted: int = 0
    dropped_empty: int = 0
    dropped_short: int = 0
    dropped_future: int = 0
    dropped_out_of_window: int = 0
    duplicates: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "received": self.received,
            "emitted": self.emitted,
            "dropped_empty": self.dropped_empty,
            "dropped_short": self.dropped_short,
            "dropped_future": self.dropped_future,
            "dropped_out_of_window": self.dropped_out_of_window,
            "duplicates": self.duplicates,
            "retention_rate": round(self.emitted / self.received, 4) if self.received else 0.0,
        }


def to_ist(moment: datetime) -> datetime:
    """Convert an aware datetime to IST.

    Indian market analysis is done in IST — a "10:15 spike" means the first
    hour of trading, and expressing it in UTC makes every time-of-day feature
    unreadable. UTC is retained alongside for correct interval arithmetic.
    """
    if moment.tzinfo is None:
        raise ValueError("naive datetime cannot be converted to IST")
    return moment.astimezone(IST)


def is_market_hours(moment_ist: datetime) -> bool:
    """Whether an IST timestamp falls inside the NSE regular session.

    Weekends are excluded. Trading holidays are not: the NSE holiday calendar
    changes annually and hard-coding it would rot silently. The feature is used
    as a soft weight, so a handful of misclassified holiday tweets per year is
    immaterial — and the alternative, a stale calendar, is worse.
    """
    if moment_ist.weekday() >= 5:
        return False
    open_minutes = MARKET_OPEN_IST[0] * 60 + MARKET_OPEN_IST[1]
    close_minutes = MARKET_CLOSE_IST[0] * 60 + MARKET_CLOSE_IST[1]
    current = moment_ist.hour * 60 + moment_ist.minute
    return open_minutes <= current <= close_minutes


def extract_tickers(text: str, cashtags: Iterable[str]) -> tuple[str, ...]:
    """Find NSE tickers mentioned as cashtags or as bare upper-case words.

    Bare-word matching is restricted to tokens already in :data:`NSE_TICKERS`,
    which avoids the obvious false positives ("BUY", "CE") that a generic
    all-caps heuristic would produce.
    """
    found: dict[str, None] = {}
    for tag in cashtags:
        upper = tag.upper()
        if upper in NSE_TICKERS:
            found.setdefault(upper, None)
    for token in text.split():
        candidate = token.strip("#$@.,!?:;()[]{}\"'").upper()
        if candidate in NSE_TICKERS:
            found.setdefault(candidate, None)
    return tuple(found)


def extract_indices(text_lower: str, hashtags: Iterable[str]) -> tuple[str, ...]:
    """Map index aliases in the text and hashtags to canonical symbols.

    Matched spans are consumed as they are found. Without that, "bank nifty"
    matches the two-word alias *and* then matches "nifty" in its own remainder,
    reporting a tweet about BANKNIFTY as also being about NIFTY50 — which
    corrupts every per-instrument aggregate downstream. Aliases are tried
    longest-first so the most specific one claims the span.
    """
    found: dict[str, None] = {}
    haystack = text_lower + " " + " ".join(hashtags)
    for alias, canonical in _SORTED_INDEX_ALIASES:
        if alias in haystack:
            found.setdefault(canonical, None)
            # Blank out the span so shorter aliases cannot re-match inside it.
            haystack = haystack.replace(alias, " ")
    return tuple(found)


def is_promotional(text_lower: str) -> bool:
    """Flag tip-selling spam.

    Flagged rather than dropped: promotional tweets are real market chatter and
    their volume is itself informative, but they should not carry full weight
    in a directional signal. The signal layer discounts them.
    """
    return any(term in text_lower for term in PROMOTIONAL_TERMS)


class TweetCleaner:
    """Normalises raw tweets and removes duplicates in one streaming pass."""

    def __init__(
        self,
        config: PreprocessingConfig,
        *,
        deduplicator: Deduplicator | None = None,
        metrics: MetricsRegistry | None = None,
        reference_time: datetime | None = None,
    ) -> None:
        """Args:
            config: preprocessing settings.
            deduplicator: injectable, so a caller can share one across batches.
            metrics: injectable registry.
            reference_time: "now" for the window and future-timestamp checks.
                Pinning it makes a replay over stored data reproducible instead
                of drifting with the wall clock.
        """
        self._config = config
        self._reference_time = reference_time
        self._metrics = metrics or DEFAULT_METRICS
        self._dedup = deduplicator or Deduplicator(
            simhash_bits=config.simhash_bits,
            threshold=config.near_duplicate_threshold,
            shingle_size=config.simhash_shingle_size,
        )
        self.stats = CleaningStats()

    @property
    def deduplicator(self) -> Deduplicator:
        return self._dedup

    def clean_one(self, raw: RawTweet) -> CleanTweet | None:
        """Normalise one tweet, or return ``None`` if it should be dropped.

        Returning ``None`` rather than raising: rejection is the expected
        outcome for a meaningful fraction of input, and exceptions for control
        flow would make the batch path both slower and harder to read.
        """
        self.stats.received += 1
        self._metrics.increment(metric_names.CLEAN_RECORDS_IN)

        content = normalize_unicode(raw.content)
        if self._config.drop_retweet_prefix:
            content = strip_retweet_prefix(content)
        content = collapse_whitespace(content)

        if not content:
            self.stats.dropped_empty += 1
            self._metrics.increment(metric_names.CLEAN_DROPPED_EMPTY)
            return None

        # Entities are re-extracted from the *normalised* text rather than
        # reused from the parser: normalisation reveals tags and handles that
        # were written in styled Unicode, and the parser's lists may be empty
        # for records that arrived from the journal or an external importer.
        hashtags = extract_hashtags(content) or raw.hashtags
        mentions = extract_mentions(content) or raw.mentions
        cashtags = extract_cashtags(content) or raw.cashtags

        # Analysis text: URLs and handles first (they add vocabulary noise but
        # no directional information), then emoji, then case folding.
        analysis_text = collapse_whitespace(strip_emoji(strip_urls(content))).lower()
        for handle in mentions:
            analysis_text = analysis_text.replace(f"@{handle.lower()}", " ")
        analysis_text = collapse_whitespace(analysis_text)

        if len(analysis_text) < self._config.min_content_chars:
            self.stats.dropped_short += 1
            return None

        # A timestamp in the future means a parse or clock problem; such rows
        # would silently corrupt every recency weight, so they are dropped.
        now = self._reference_time or datetime.now(UTC)
        if raw.timestamp > now + timedelta(minutes=5):
            self.stats.dropped_future += 1
            logger.debug("dropping tweet %s with future timestamp", raw.tweet_id)
            return None

        # Enforce the analysis window here as well as at harvest: the collector
        # only filters what it scrolls past, so replayed or imported data would
        # otherwise silently widen the dataset beyond the stated 24 hours.
        if self._config.enforce_lookback_window:
            cutoff = now - timedelta(hours=self._config.lookback_hours)
            if raw.timestamp < cutoff:
                self.stats.dropped_out_of_window += 1
                return None

        # Instruments double as the deduplicator's blocking key — see
        # `is_duplicate(block_key=...)`.
        tickers = extract_tickers(content, cashtags)
        indices = extract_indices(analysis_text, hashtags)

        fingerprint = simhash(
            analysis_text,
            bits=self._config.simhash_bits,
            shingle_size=self._config.simhash_shingle_size,
        )
        content_hash = _hash_text(analysis_text)
        duplicate, reason = self._dedup.is_duplicate(
            tweet_id=raw.tweet_id,
            content_hash=content_hash,
            text=analysis_text,
            fingerprint=fingerprint,
            block_key=_instrument_block(tickers, indices),
        )
        if duplicate:
            self.stats.duplicates += 1
            if reason == "exact":
                self._metrics.increment(metric_names.CLEAN_EXACT_DUPLICATES)
            elif reason == "near":
                self._metrics.increment(metric_names.CLEAN_NEAR_DUPLICATES)
            return None

        timestamp_ist = to_ist(raw.timestamp)
        engagement = raw.engagement.filled()
        tokens = tokenize(analysis_text)

        # int16 columns in the Arrow schema; clamp rather than overflow.
        char_count = min(len(content), 32_767)
        word_count = min(len(tokens), 32_767)
        emoji_total = min(count_emoji(content), 32_767)

        clean = CleanTweet(
            tweet_id=raw.tweet_id,
            username=raw.username.lower(),
            display_name=raw.display_name or raw.username,
            timestamp=raw.timestamp.astimezone(UTC),
            timestamp_ist=timestamp_ist,
            content=content,
            content_clean=analysis_text,
            content_hash=content_hash,
            simhash=_to_signed_64(fingerprint),
            url=raw.url,
            replies=engagement.replies or 0,
            reposts=engagement.reposts or 0,
            likes=engagement.likes or 0,
            quotes=engagement.quotes or 0,
            views=engagement.views or 0,
            engagement_total=float(engagement.weighted_total()),
            hashtags=hashtags,
            mentions=mentions,
            cashtags=cashtags,
            tickers=tickers,
            indices=indices,
            emoji_count=emoji_total,
            char_count=char_count,
            word_count=word_count,
            has_devanagari=has_devanagari(content),
            is_retweet=raw.is_retweet,
            is_reply=raw.is_reply,
            is_verified=raw.is_verified,
            is_promotional=is_promotional(analysis_text),
            during_market_hours=is_market_hours(timestamp_ist),
            lang=raw.lang or ("hi" if has_devanagari(content) else "en"),
            source_query=raw.source_query or "unknown",
            collected_at=raw.collected_at.astimezone(UTC),
            collection_date=raw.collected_at.astimezone(UTC).strftime("%Y-%m-%d"),
        )

        self.stats.emitted += 1
        self._metrics.increment(metric_names.CLEAN_RECORDS_OUT)
        return clean

    def clean_stream(self, raws: Iterable[RawTweet]) -> Iterator[CleanTweet]:
        """Clean a stream lazily, so peak memory stays independent of corpus size."""
        for raw in raws:
            cleaned = self.clean_one(raw)
            if cleaned is not None:
                yield cleaned

    def clean_batch(self, raws: Iterable[RawTweet]) -> list[CleanTweet]:
        """Eager wrapper around :meth:`clean_stream`."""
        result = list(self.clean_stream(raws))
        self.finalize()
        return result

    def finalize(self) -> CleaningStats:
        self._dedup.finalize()
        logger.info(
            "cleaning: %d/%d retained (%d empty, %d short, %d future, "
            "%d outside window, %d duplicate)",
            self.stats.emitted,
            self.stats.received,
            self.stats.dropped_empty,
            self.stats.dropped_short,
            self.stats.dropped_future,
            self.stats.dropped_out_of_window,
            self.stats.duplicates,
            **log_context(**self.stats.as_dict()),
        )
        return self.stats


def _instrument_block(tickers: tuple[str, ...], indices: tuple[str, ...]) -> str:
    """Blocking key for near-duplicate detection.

    Two tweets are only ever compared when they reference the same set of
    instruments. Templated tip tweets are structurally near-identical across
    different stocks ("Buy X above A, SL B, target C"), and without this guard
    SimHash merges them — silently deleting genuinely distinct trade calls.
    Tweets naming no instrument fall into a shared empty block, where the
    fingerprint alone decides.
    """
    return "|".join(sorted(set(tickers) | set(indices)))


def _hash_text(text: str) -> str:
    """16-hex-char BLAKE2b digest used for exact-duplicate lookup."""
    return hashlib.blake2b(text.encode("utf-8"), digest_size=8).hexdigest()


def _to_signed_64(value: int) -> int:
    """Reinterpret an unsigned 64-bit fingerprint as signed.

    Parquet and pandas both use signed int64; storing the raw unsigned value
    overflows silently. The bit pattern is preserved, so Hamming distances
    computed on the stored value are unchanged.
    """
    return value - (1 << 64) if value >= (1 << 63) else value
