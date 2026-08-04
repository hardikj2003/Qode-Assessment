"""Composite trading signal and confidence intervals.

The composite is the weighted blend the brief specifies::

    signal = 0.4·sentiment + 0.3·engagement + 0.2·keyword + 0.1·recency

with every component normalised to a common range first. Normalisation is not
optional: engagement is unbounded and heavy-tailed while sentiment is bounded
in [-1, 1], so blending the raw values would make the "0.3 engagement" weight
mean something like 0.98 in practice.

**Why credibility multiplies rather than adds.** Author credibility and content
quality gate the whole blend instead of contributing a term. A tweet from a
volume-spamming tip channel should have its *entire* view discounted, not have
a low credibility score partially offset by high engagement — engagement is
exactly what such an account manufactures.

**Confidence intervals.** Bootstrap percentile intervals rather than a normal
approximation. The per-tweet signal distribution inside a time bucket is
skewed, bimodal (a genuinely divided market) and small-sampled, so the
±1.96·SE interval is wrong in both width and position. Bootstrapping makes no
distributional assumption. The resample is vectorised — one ``(B, n)`` index
matrix and a single mean along an axis — so 2,000 replicates over 100 buckets
costs milliseconds rather than the seconds a Python loop would take.

**Interpretation.** A composite in [-1, 1]: positive is net bullish. The
interval width is the honest part — a bucket whose interval straddles zero has
no directional information, and :func:`aggregate_signals` labels it "neutral"
regardless of its point estimate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.analysis.features import FEATURE_COLUMNS, robust_scale
from src.config.settings import SignalConfig, SignalWeights
from src.utils.logging_config import get_logger, log_context
from src.utils.timing import timer

__all__ = [
    "SignalResult",
    "aggregate_signals",
    "bootstrap_ci",
    "compute_composite_signal",
]

logger = get_logger(__name__)

#: Point estimates inside ±this are called neutral even when the interval
#: excludes zero — a statistically significant but economically trivial tilt.
_NEUTRAL_BAND = 0.05


@dataclass(slots=True)
class SignalResult:
    """Per-tweet signal plus corpus-level summary."""

    per_tweet: pd.DataFrame
    aggregated: pd.DataFrame
    summary: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return self.summary


def bootstrap_ci(
    values: np.ndarray,
    *,
    samples: int = 2000,
    confidence: float = 0.95,
    rng: np.random.Generator | None = None,
) -> tuple[float, float, float]:
    """Bootstrap percentile CI for the mean.

    Args:
        values: observations. NaNs are dropped.
        samples: bootstrap replicates. 2,000 is comfortably past the point
            where percentile estimates stabilise; 10,000 changes the third
            decimal at 5x the cost.
        confidence: e.g. 0.95 for a 95% interval.
        rng: injectable generator, so the reported intervals are reproducible.

    Returns:
        ``(point_estimate, lower, upper)``. For fewer than 2 observations the
        bounds equal the point estimate — an interval cannot be estimated from
        one number, and returning a fake one would be worse than returning none.

    Complexity:
        O(samples · n) time, O(samples · n) peak memory for the index matrix.
        At the guarded sizes here (n ≤ a few thousand per bucket) that is a few
        MB; :func:`aggregate_signals` caps ``n`` per bucket for this reason.
    """
    clean = np.asarray(values, dtype=np.float64)
    clean = clean[np.isfinite(clean)]
    if clean.size == 0:
        return float("nan"), float("nan"), float("nan")

    point = float(np.mean(clean))
    if clean.size < 2:
        return point, point, point

    generator = rng or np.random.default_rng(42)
    # Vectorised resample: one (samples, n) integer matrix, one mean per row.
    indices = generator.integers(0, clean.size, size=(samples, clean.size))
    means = clean[indices].mean(axis=1)

    alpha = (1.0 - confidence) / 2.0
    lower, upper = np.percentile(means, [100 * alpha, 100 * (1 - alpha)])
    return point, float(lower), float(upper)


def compute_composite_signal(
    features: pd.DataFrame,
    weights: SignalWeights,
    *,
    apply_credibility: bool = True,
) -> pd.Series:
    """Blend engineered features into one signal per tweet.

    Args:
        features: output of :class:`~src.analysis.features.FeatureExtractor`.
        weights: mixing weights; validated to sum to 1 at construction.
        apply_credibility: gate the blend on credibility and content quality.

    Returns:
        A float32 Series in ``[-1, 1]`` aligned to ``features.index``.
    """
    missing = [column for column in FEATURE_COLUMNS if column not in features.columns]
    if missing:
        raise ValueError(f"features frame is missing columns: {missing}")
    if features.empty:
        return pd.Series(dtype=np.float32, name="composite_signal")

    # Each component is mapped to [-1, 1] so the weights mean what they say.
    # Sentiment is already signed; the rest are magnitudes in [0, 1] and are
    # re-centred, then given the sentiment's sign where direction is implied.
    sentiment = features["sentiment_polarity"].to_numpy(dtype=np.float64)
    conviction = features["sentiment_intensity"].to_numpy(dtype=np.float64)

    # Sentiment component: polarity scaled by conviction. A confident call
    # counts more than an offhand one with the same direction.
    sentiment_component = sentiment * (0.5 + 0.5 * conviction)

    # Engagement is direction-free — it amplifies whatever view the tweet
    # expresses, so it takes the sign of the sentiment. An engagement-heavy
    # tweet with no directional content contributes ~0, which is correct.
    engagement = robust_scale(features["engagement_score"].to_numpy(dtype=np.float64))
    velocity = robust_scale(features["engagement_velocity"].to_numpy(dtype=np.float64))
    engagement_magnitude = 0.65 * engagement + 0.35 * velocity
    engagement_component = engagement_magnitude * np.sign(sentiment)

    # Keyword density, likewise directional only through sentiment.
    keyword = features["keyword_score"].to_numpy(dtype=np.float64)
    topical = features["hashtag_importance"].to_numpy(dtype=np.float64)
    keyword_component = (0.7 * keyword + 0.3 * topical) * np.sign(sentiment)

    # Recency is a pure weight in [0, 1]; centring it at zero would make old
    # tweets contribute negatively, which is meaningless.
    recency = features["recency_weight"].to_numpy(dtype=np.float64)
    recency_component = (2.0 * recency - 1.0) * np.sign(sentiment)

    blend = (
        weights.sentiment * sentiment_component
        + weights.engagement * engagement_component
        + weights.keyword * keyword_component
        + weights.recency * recency_component
    )

    if apply_credibility:
        credibility = features["credibility"].to_numpy(dtype=np.float64)
        quality = features["content_quality"].to_numpy(dtype=np.float64)
        market_hours = features["market_hours_weight"].to_numpy(dtype=np.float64)
        # Multiplicative gate, floored so a low-credibility tweet is discounted
        # rather than erased — it still carries some information. Calibrated so
        # an ordinary tweet passes at ~0.9 and only spam is meaningfully cut:
        # a gate that shrinks the median tweet would compress the whole signal
        # distribution toward zero and make every bucket read "neutral".
        gate = np.clip(0.35 + 0.65 * credibility * (0.6 + 0.4 * quality), 0.0, 1.0)
        blend = blend * gate * market_hours

    signal = np.clip(np.nan_to_num(blend, nan=0.0), -1.0, 1.0)
    return pd.Series(signal.astype(np.float32), index=features.index, name="composite_signal")


def aggregate_signals(
    frame: pd.DataFrame,
    features: pd.DataFrame,
    signal: pd.Series,
    config: SignalConfig,
    *,
    rng: np.random.Generator | None = None,
    max_bucket_sample: int = 5000,
) -> pd.DataFrame:
    """Aggregate per-tweet signals into time buckets with confidence intervals.

    Args:
        frame: cleaned tweets (needs ``timestamp``, ``timestamp_ist``, ``username``).
        features: engineered features aligned to ``frame``.
        signal: per-tweet composite aligned to ``frame``.
        config: bucket frequency, bootstrap settings, minimum bucket size.
        rng: injectable generator for reproducible intervals.
        max_bucket_sample: cap on observations bootstrapped per bucket. Bounds
            the ``(samples, n)`` resample matrix; a subsample of 5,000 estimates
            the mean's sampling distribution indistinguishably from 50,000.

    Returns:
        One row per time bucket, matching ``SIGNAL_ARROW_SCHEMA``.
    """
    if frame.empty:
        return pd.DataFrame(columns=_AGGREGATE_COLUMNS)

    generator = rng or np.random.default_rng(42)

    working = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(frame["timestamp"], utc=True),
            "username": frame["username"].astype(str),
            "signal": signal.to_numpy(dtype=np.float64),
            "sentiment": features["sentiment_polarity"].to_numpy(dtype=np.float64),
            "engagement": features["engagement_score"].to_numpy(dtype=np.float64),
            "keyword": features["keyword_score"].to_numpy(dtype=np.float64),
            "recency": features["recency_weight"].to_numpy(dtype=np.float64),
        }
    )
    working["bucket"] = working["timestamp"].dt.floor(config.aggregation_freq)

    rows: list[dict[str, Any]] = []
    with timer("signals.aggregate", context={"rows": len(working)}):
        for bucket, group in working.groupby("bucket", sort=True, observed=True):
            count = len(group)
            values = group["signal"].to_numpy(dtype=np.float64)

            if count > max_bucket_sample:
                values = generator.choice(values, size=max_bucket_sample, replace=False)

            if count >= config.min_bucket_size:
                point, lower, upper = bootstrap_ci(
                    values,
                    samples=config.bootstrap_samples,
                    confidence=config.confidence_level,
                    rng=generator,
                )
            else:
                # Too few observations for an honest interval. The point
                # estimate is reported; the interval is NaN rather than a
                # fabricated one, and the direction is forced to neutral.
                point = float(np.mean(values)) if values.size else float("nan")
                lower = upper = float("nan")

            direction, confidence = _classify(point, lower, upper, count, config.min_bucket_size)

            rows.append(
                {
                    "bucket_start": bucket,
                    "tweet_count": count,
                    "composite_signal": point,
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "ci_width": upper - lower if np.isfinite(upper - lower) else float("nan"),
                    "sentiment_mean": float(group["sentiment"].mean()),
                    "engagement_mean": float(group["engagement"].mean()),
                    "keyword_mean": float(group["keyword"].mean()),
                    "recency_mean": float(group["recency"].mean()),
                    "bullish_share": float((group["sentiment"] > 0.15).mean()),
                    "bearish_share": float((group["sentiment"] < -0.15).mean()),
                    "unique_users": int(group["username"].nunique()),
                    "direction": direction,
                    "confidence": confidence,
                }
            )

    result = pd.DataFrame(rows, columns=_AGGREGATE_COLUMNS)
    if result.empty:
        return result

    result["bucket_start"] = pd.to_datetime(result["bucket_start"], utc=True)
    result["bucket_start_ist"] = result["bucket_start"].dt.tz_convert("Asia/Kolkata")
    result = result[
        ["bucket_start", "bucket_start_ist"]
        + [c for c in _AGGREGATE_COLUMNS if c != "bucket_start"]
    ]

    for column in (
        "composite_signal", "ci_lower", "ci_upper", "ci_width", "sentiment_mean",
        "engagement_mean", "keyword_mean", "recency_mean", "bullish_share",
        "bearish_share", "confidence",
    ):
        result[column] = result[column].astype(np.float32)
    result["tweet_count"] = result["tweet_count"].astype(np.int32)
    result["unique_users"] = result["unique_users"].astype(np.int32)

    logger.info(
        "aggregated %d tweets into %d %s buckets",
        len(working), len(result), config.aggregation_freq,
        **log_context(
            buckets=len(result),
            frequency=config.aggregation_freq,
            directional_buckets=int((result["direction"] != "neutral").sum()),
        ),
    )
    return result


_AGGREGATE_COLUMNS: list[str] = [
    "bucket_start",
    "tweet_count",
    "composite_signal",
    "ci_lower",
    "ci_upper",
    "ci_width",
    "sentiment_mean",
    "engagement_mean",
    "keyword_mean",
    "recency_mean",
    "bullish_share",
    "bearish_share",
    "unique_users",
    "direction",
    "confidence",
]


def _classify(
    point: float, lower: float, upper: float, count: int, min_count: int
) -> tuple[str, float]:
    """Label a bucket's direction and attach a confidence in ``[0, 1]``.

    A bucket is directional only when the whole interval sits on one side of
    zero. This is the discipline that stops the pipeline from reporting a
    confident view built on four tweets: sparse buckets produce wide intervals,
    wide intervals straddle zero, and straddling zero means neutral.
    """
    if not np.isfinite(point) or count < min_count:
        return "neutral", 0.0
    if not (np.isfinite(lower) and np.isfinite(upper)):
        return "neutral", 0.0

    if abs(point) < _NEUTRAL_BAND:
        return "neutral", 0.0
    if lower > 0:
        direction = "bullish"
    elif upper < 0:
        direction = "bearish"
    else:
        return "neutral", 0.0

    # Confidence combines effect size with interval tightness: a large estimate
    # with a narrow interval is the only thing that should score near 1.
    width = max(upper - lower, 1e-9)
    tightness = float(np.clip(1.0 - width / 2.0, 0.0, 1.0))
    magnitude = float(np.clip(abs(point), 0.0, 1.0))
    return direction, round(float(np.sqrt(tightness * magnitude)), 4)


def summarize(
    signal: pd.Series, aggregated: pd.DataFrame, features: pd.DataFrame
) -> dict[str, Any]:
    """Corpus-level summary for the run report."""
    values = signal.to_numpy(dtype=np.float64)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {"tweets": 0}

    point, lower, upper = bootstrap_ci(finite, samples=2000)
    directional = aggregated[aggregated["direction"] != "neutral"] if not aggregated.empty else aggregated

    return {
        "tweets": int(finite.size),
        "overall_signal": round(point, 4),
        "overall_ci": [round(lower, 4), round(upper, 4)],
        "overall_direction": (
            "bullish" if lower > 0 else "bearish" if upper < 0 else "neutral"
        ),
        "signal_std": round(float(np.std(finite)), 4),
        "bullish_tweets": int((finite > _NEUTRAL_BAND).sum()),
        "bearish_tweets": int((finite < -_NEUTRAL_BAND).sum()),
        "neutral_tweets": int((np.abs(finite) <= _NEUTRAL_BAND).sum()),
        "mean_sentiment": round(float(features["sentiment_polarity"].mean()), 4),
        "buckets": int(len(aggregated)),
        "directional_buckets": int(len(directional)),
        "mean_ci_width": (
            round(float(aggregated["ci_width"].mean(skipna=True)), 4)
            if not aggregated.empty
            else None
        ),
    }
