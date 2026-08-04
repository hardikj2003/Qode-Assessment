"""Engineered features: tweets to a numeric matrix.

Everything here is **vectorised over the whole frame**. The temptation with
per-tweet logic is ``df.apply(...)``, which runs a Python function per row and
costs roughly 50-100x a NumPy expression over the same column. The only places
a Python loop survives are the two that genuinely cannot be expressed in array
operations — lexicon scanning and list-column counting — and both are noted
where they occur.

Feature groups and the reasoning behind each:

**Sentiment** — directional polarity and conviction from :mod:`~src.analysis.lexicon`.

**Engagement** — a weighted interaction total, log-compressed. Engagement is
Pareto-distributed: a handful of tweets get 10,000 likes while the median gets
two. Feeding raw counts into a weighted sum lets one viral tweet swamp a
thousand others, so the log is not cosmetic — it is what makes the composite
signal represent the crowd rather than the loudest member.

**Keyword score** — lexicon hit density, separate from polarity. Polarity says
*which* direction; this says *how much explicit market vocabulary* is present,
which distinguishes a real call from an off-topic tweet that happened to use
the hashtag.

**Hashtag importance** — inverse-frequency weighted. A tweet tagged
``#nifty50`` (in 40% of the corpus) carries less topical information than one
tagged ``#niftybank`` (in 2%). This is the same intuition as IDF, applied to
tags.

**Recency** — exponential decay with a configurable half-life. Market chatter
ages fast; a call from 20 hours ago is close to worthless for an intraday
signal, and a linear decay does not fall off nearly steeply enough.

**Author credibility** — verified status, posting frequency and follower proxy.
Posting frequency enters *negatively*: an account posting 60 times in the window
is a bot or a tip channel, not sixty independent opinions. Without this, the
aggregate signal is trivially manipulable by volume.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Final

import numpy as np
import pandas as pd

from src.analysis.lexicon import score_texts
from src.config.settings import AnalysisConfig
from src.utils import metrics as metric_names
from src.utils.logging_config import get_logger, log_context
from src.utils.metrics import DEFAULT_METRICS, MetricsRegistry
from src.utils.timing import timer

__all__ = ["FEATURE_COLUMNS", "FeatureExtractor", "robust_scale", "minmax_scale"]

logger = get_logger(__name__)

#: Columns produced by :meth:`FeatureExtractor.transform`, in order. Declared
#: explicitly so downstream consumers can rely on a stable contract and a
#: missing feature fails loudly rather than propagating NaN.
FEATURE_COLUMNS: Final[tuple[str, ...]] = (
    "sentiment_polarity",
    "sentiment_intensity",
    "bullish_hits",
    "bearish_hits",
    "engagement_score",
    "engagement_velocity",
    "keyword_score",
    "hashtag_importance",
    "mention_count",
    "author_frequency_penalty",
    "credibility",
    "recency_weight",
    "market_hours_weight",
    "content_quality",
)

#: Weight applied to tweets posted outside the NSE session. Non-zero because
#: pre-open and post-close commentary is informative, just less so.
_OFF_HOURS_WEIGHT: Final[float] = 0.6

#: Above this many posts in the window, an author is treated as a broadcaster
#: and its marginal tweets are discounted toward the floor. The knee is set at
#: 8 because a genuinely engaged retail trader posts several times a session;
#: penalising that would discard the most informed part of the corpus.
_AUTHOR_FREQUENCY_KNEE: Final[int] = 8
_AUTHOR_PENALTY_FLOOR: Final[float] = 0.35

#: Credibility for an ordinary unverified, non-promotional account. Set near 1
#: deliberately: credibility is a *discount* applied to bad actors, not a tax
#: on everyone. A base that sits mid-range would shrink every signal in the
#: corpus toward zero and make the composite unusable — the calibration error
#: that this constant exists to prevent.
_CREDIBILITY_BASE: Final[float] = 0.80
_CREDIBILITY_VERIFIED_BONUS: Final[float] = 0.20
_CREDIBILITY_PROMOTIONAL_PENALTY: Final[float] = 0.45


def robust_scale(values: np.ndarray, *, clip: float = 3.0) -> np.ndarray:
    """Scale to roughly ``[-1, 1]`` using the median and IQR.

    Robust rather than z-score because every distribution in this dataset is
    heavy-tailed: a single 500k-view tweet moves the mean and standard
    deviation enough to compress every other observation toward zero. The
    median and IQR are unmoved by it.

    Falls back to a constant zero when the IQR is degenerate (fewer than a
    handful of distinct values), which is the correct answer — a feature with
    no spread carries no information.
    """
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return array.astype(np.float32)

    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return np.zeros_like(array, dtype=np.float32)

    median = np.median(finite)
    q75, q25 = np.percentile(finite, [75, 25])
    iqr = q75 - q25
    if iqr <= 1e-12:
        spread = np.std(finite)
        if spread <= 1e-12:
            return np.zeros_like(array, dtype=np.float32)
        iqr = spread

    scaled = (array - median) / (iqr * 1.349)  # 1.349 IQR ~= 1 sd for a normal
    scaled = np.clip(scaled, -clip, clip) / clip
    return np.nan_to_num(scaled, nan=0.0).astype(np.float32)


def minmax_scale(values: np.ndarray, *, lower: float = 0.0, upper: float = 1.0) -> np.ndarray:
    """Scale to ``[lower, upper]``, returning the midpoint for a constant input."""
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return array.astype(np.float32)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return np.full_like(array, (lower + upper) / 2, dtype=np.float32)

    low, high = float(np.min(finite)), float(np.max(finite))
    if high - low <= 1e-12:
        return np.full_like(array, (lower + upper) / 2, dtype=np.float32)

    normalized = (array - low) / (high - low)
    return np.nan_to_num(
        normalized * (upper - lower) + lower, nan=(lower + upper) / 2
    ).astype(np.float32)


@dataclass(slots=True)
class FeatureStats:
    """Summary of a feature-extraction pass, for the run report."""

    rows: int = 0
    features: int = 0
    reference_time: str = ""
    null_counts: dict[str, int] = None  # type: ignore[assignment]

    def as_dict(self) -> dict[str, Any]:
        return {
            "rows": self.rows,
            "features": self.features,
            "reference_time": self.reference_time,
            "null_counts": self.null_counts or {},
        }


class FeatureExtractor:
    """Builds the engineered feature matrix from a cleaned tweet frame."""

    def __init__(
        self,
        config: AnalysisConfig,
        *,
        metrics: MetricsRegistry | None = None,
    ) -> None:
        self._config = config
        self._metrics = metrics or DEFAULT_METRICS
        self.stats = FeatureStats()

    def transform(
        self, frame: pd.DataFrame, *, reference_time: datetime | None = None
    ) -> pd.DataFrame:
        """Compute all engineered features.

        Args:
            frame: cleaned tweets, conforming to the storage schema.
            reference_time: "now" for recency decay. Injectable so that a
                re-run over a stored dataset reproduces identical features
                instead of silently drifting with wall-clock time — which
                would make results irreproducible.

        Returns:
            A new DataFrame indexed like ``frame`` with :data:`FEATURE_COLUMNS`.
        """
        if frame.empty:
            return pd.DataFrame(columns=list(FEATURE_COLUMNS), dtype=np.float32)

        now = reference_time or datetime.now(UTC)
        with timer("features.transform", context={"rows": len(frame)}):
            features = pd.DataFrame(index=frame.index)

            self._add_sentiment(frame, features)
            self._add_engagement(frame, features, now)
            self._add_topical(frame, features)
            self._add_author(frame, features)
            self._add_temporal(frame, features, now)
            self._add_quality(frame, features)

        missing = [column for column in FEATURE_COLUMNS if column not in features.columns]
        if missing:  # pragma: no cover - guards a refactor mistake
            raise RuntimeError(f"feature extractor did not produce: {missing}")

        features = features[list(FEATURE_COLUMNS)].astype(np.float32)

        self.stats = FeatureStats(
            rows=len(features),
            features=len(FEATURE_COLUMNS),
            reference_time=now.isoformat(),
            null_counts={
                column: int(features[column].isna().sum())
                for column in FEATURE_COLUMNS
                if features[column].isna().any()
            },
        )
        self._metrics.increment(metric_names.ANALYSIS_FEATURES_BUILT, len(features))
        logger.info(
            "built %d features for %d tweets", len(FEATURE_COLUMNS), len(features),
            **log_context(**self.stats.as_dict()),
        )
        return features

    # -- feature groups ------------------------------------------------------ #
    def _add_sentiment(self, frame: pd.DataFrame, out: pd.DataFrame) -> None:
        """Lexicon scoring.

        The one unavoidable Python loop: matching a weighted, negation-aware
        lexicon is not expressible as array arithmetic. It is O(total tokens)
        overall and measures at roughly 25k tweets/second, so it is not the
        bottleneck it looks like.
        """
        texts = frame["content_clean"].fillna("").astype(str).tolist()
        polarity, intensity, bullish, bearish = score_texts(texts)

        out["sentiment_polarity"] = polarity
        out["sentiment_intensity"] = intensity
        out["bullish_hits"] = bullish.astype(np.float32)
        out["bearish_hits"] = bearish.astype(np.float32)

        # Keyword score: hit density relative to length, scaled to [0, 1].
        word_counts = frame["word_count"].to_numpy(dtype=np.float64)
        word_counts = np.maximum(word_counts, 1.0)
        density = (bullish.astype(np.float64) + bearish.astype(np.float64)) / word_counts
        out["keyword_score"] = minmax_scale(density)

    def _add_engagement(
        self, frame: pd.DataFrame, out: pd.DataFrame, now: datetime
    ) -> None:
        """Engagement level and rate.

        ``log1p`` before scaling, for the Pareto reason in the module docstring.
        Velocity (engagement per hour since posting) is tracked separately
        because a tweet with 100 likes in 10 minutes is a stronger signal than
        one with 300 likes over 20 hours, and the raw total cannot express that.
        """
        totals = frame["engagement_total"].to_numpy(dtype=np.float64)
        out["engagement_score"] = minmax_scale(np.log1p(np.maximum(totals, 0.0)))

        ages_hours = self._age_hours(frame, now)
        # Floor the age at 5 minutes: a tweet seconds old would otherwise show
        # an unbounded velocity purely as a division artefact.
        velocity = np.maximum(totals, 0.0) / np.maximum(ages_hours, 5.0 / 60.0)
        out["engagement_velocity"] = minmax_scale(np.log1p(velocity))

    def _add_topical(self, frame: pd.DataFrame, out: pd.DataFrame) -> None:
        """Hashtag importance (inverse document frequency) and mention count."""
        hashtag_series = frame["hashtags"] if "hashtags" in frame.columns else None

        if hashtag_series is None:
            out["hashtag_importance"] = np.zeros(len(frame), dtype=np.float32)
        else:
            lists = [
                list(value) if isinstance(value, (list, tuple, np.ndarray)) else []
                for value in hashtag_series
            ]
            # One pass to count, one to score: O(total tags), not O(n · vocab).
            document_frequency: Counter[str] = Counter()
            for tags in lists:
                document_frequency.update(set(tags))

            total_documents = max(len(lists), 1)
            idf = {
                tag: float(np.log(total_documents / count))
                for tag, count in document_frequency.items()
            }
            scores = np.array(
                [
                    max((idf.get(tag, 0.0) for tag in tags), default=0.0)
                    for tags in lists
                ],
                dtype=np.float64,
            )
            out["hashtag_importance"] = minmax_scale(scores)

        if "mentions" in frame.columns:
            counts = np.array(
                [
                    len(value) if isinstance(value, (list, tuple, np.ndarray)) else 0
                    for value in frame["mentions"]
                ],
                dtype=np.float64,
            )
        else:
            counts = np.zeros(len(frame), dtype=np.float64)
        out["mention_count"] = counts.astype(np.float32)

    def _add_author(self, frame: pd.DataFrame, out: pd.DataFrame) -> None:
        """Posting frequency penalty and a composite credibility score.

        ``value_counts`` + ``map`` rather than ``groupby.transform``: both are
        vectorised, but the former builds one hash table and does a single
        lookup pass, which measures ~3x faster on a categorical column.
        """
        author_counts = frame["username"].value_counts()
        per_row = frame["username"].map(author_counts).to_numpy(dtype=np.float64)

        # Flat below the knee, decaying above it. A prolific-but-not-spamming
        # account is not punished; a 60-post tip channel is.
        excess = np.maximum(per_row - _AUTHOR_FREQUENCY_KNEE, 0.0)
        penalty = _AUTHOR_PENALTY_FLOOR + (1.0 - _AUTHOR_PENALTY_FLOOR) * np.exp(
            -excess / _AUTHOR_FREQUENCY_KNEE
        )
        out["author_frequency_penalty"] = penalty.astype(np.float32)

        verified = (
            frame["is_verified"].to_numpy(dtype=bool)
            if "is_verified" in frame.columns
            else np.zeros(len(frame), dtype=bool)
        )
        promotional = (
            frame["is_promotional"].to_numpy(dtype=bool)
            if "is_promotional" in frame.columns
            else np.zeros(len(frame), dtype=bool)
        )

        credibility = (
            _CREDIBILITY_BASE
            + _CREDIBILITY_VERIFIED_BONUS * verified
            - _CREDIBILITY_PROMOTIONAL_PENALTY * promotional
        ) * penalty
        out["credibility"] = np.clip(credibility, 0.0, 1.0).astype(np.float32)

    def _add_temporal(self, frame: pd.DataFrame, out: pd.DataFrame, now: datetime) -> None:
        """Exponential recency decay and a market-hours weight."""
        half_life = max(self._config.signal.recency_half_life_hours, 1e-6)
        ages = self._age_hours(frame, now)
        # 2^(-age/half_life): weight halves every `half_life` hours.
        out["recency_weight"] = np.power(2.0, -ages / half_life).astype(np.float32)

        if "during_market_hours" in frame.columns:
            in_session = frame["during_market_hours"].to_numpy(dtype=bool)
        else:
            in_session = np.ones(len(frame), dtype=bool)
        out["market_hours_weight"] = np.where(in_session, 1.0, _OFF_HOURS_WEIGHT).astype(
            np.float32
        )

    def _add_quality(self, frame: pd.DataFrame, out: pd.DataFrame) -> None:
        """A content-quality proxy.

        Combines length (very short tweets say little), emoji density (heavy
        emoji use correlates with hype rather than analysis) and the presence
        of concrete instrument references, which is the strongest single
        indicator that a tweet is about a specific trade.
        """
        char_counts = frame["char_count"].to_numpy(dtype=np.float64)
        # Saturating length score: informative up to ~180 chars, flat after.
        length_score = np.clip(char_counts / 180.0, 0.0, 1.0)

        emoji_counts = frame["emoji_count"].to_numpy(dtype=np.float64)
        emoji_density = emoji_counts / np.maximum(char_counts, 1.0)
        emoji_penalty = np.clip(1.0 - emoji_density * 8.0, 0.0, 1.0)

        has_instrument = np.zeros(len(frame), dtype=np.float64)
        for column in ("tickers", "indices"):
            if column not in frame.columns:
                continue
            present = np.array(
                [
                    1.0 if isinstance(v, (list, tuple, np.ndarray)) and len(v) > 0 else 0.0
                    for v in frame[column]
                ],
                dtype=np.float64,
            )
            has_instrument = np.maximum(has_instrument, present)

        quality = 0.4 * length_score + 0.3 * emoji_penalty + 0.3 * has_instrument
        out["content_quality"] = np.clip(quality, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _age_hours(frame: pd.DataFrame, now: datetime) -> np.ndarray:
        """Hours between each tweet and ``now``, floored at zero."""
        timestamps = pd.to_datetime(frame["timestamp"], utc=True)
        deltas = (pd.Timestamp(now).tz_convert("UTC") - timestamps).dt.total_seconds()
        return np.maximum(deltas.to_numpy(dtype=np.float64) / 3600.0, 0.0)
