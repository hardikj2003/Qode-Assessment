"""Composite signal generation, bootstrap intervals and aggregation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analysis.features import FEATURE_COLUMNS, FeatureExtractor
from src.analysis.signals import (
    aggregate_signals,
    bootstrap_ci,
    compute_composite_signal,
    summarize,
)
from src.config.settings import SignalWeights
from tests.conftest import REFERENCE_TIME


def _features(**overrides) -> pd.DataFrame:
    """A one-row feature frame with every column present."""
    base = dict.fromkeys(FEATURE_COLUMNS, 0.0)
    base.update(
        {
            "credibility": 1.0,
            "content_quality": 1.0,
            "market_hours_weight": 1.0,
            "recency_weight": 1.0,
            "author_frequency_penalty": 1.0,
        }
    )
    base.update(overrides)
    return pd.DataFrame([base], dtype=np.float32)


class TestSignalWeights:
    def test_weights_must_sum_to_one(self):
        with pytest.raises(ValueError, match="sum to 1"):
            SignalWeights(sentiment=0.5, engagement=0.5, keyword=0.5, recency=0.5)

    def test_default_weights_match_the_specification(self):
        weights = SignalWeights()
        assert weights.as_dict() == {
            "sentiment": 0.4,
            "engagement": 0.3,
            "keyword": 0.2,
            "recency": 0.1,
        }


class TestBootstrapCI:
    def test_interval_brackets_the_mean(self):
        rng = np.random.default_rng(7)
        values = rng.normal(0.4, 0.1, size=500)
        point, lower, upper = bootstrap_ci(values, samples=500, rng=rng)
        assert lower < point < upper
        assert point == pytest.approx(values.mean(), abs=1e-9)

    def test_wider_interval_for_smaller_samples(self):
        rng = np.random.default_rng(7)
        big = rng.normal(0, 1, size=2000)
        small = big[:20]
        _, low_big, high_big = bootstrap_ci(big, samples=500, rng=np.random.default_rng(1))
        _, low_small, high_small = bootstrap_ci(small, samples=500, rng=np.random.default_rng(1))
        assert (high_small - low_small) > (high_big - low_big)

    def test_single_observation_yields_a_degenerate_interval(self):
        point, lower, upper = bootstrap_ci(np.array([0.5]))
        assert point == lower == upper == 0.5

    def test_empty_input_is_nan(self):
        point, lower, upper = bootstrap_ci(np.array([]))
        assert all(np.isnan(v) for v in (point, lower, upper))

    def test_nans_are_ignored(self):
        point, _, _ = bootstrap_ci(np.array([1.0, np.nan, 3.0]), samples=200)
        assert point == pytest.approx(2.0)

    def test_reproducible_with_a_seeded_generator(self):
        values = np.random.default_rng(3).normal(size=200)
        first = bootstrap_ci(values, samples=300, rng=np.random.default_rng(11))
        second = bootstrap_ci(values, samples=300, rng=np.random.default_rng(11))
        assert first == second

    def test_confidence_level_widens_the_interval(self):
        values = np.random.default_rng(5).normal(size=300)
        _, l95, u95 = bootstrap_ci(values, samples=400, confidence=0.95, rng=np.random.default_rng(2))
        _, l99, u99 = bootstrap_ci(values, samples=400, confidence=0.99, rng=np.random.default_rng(2))
        assert (u99 - l99) >= (u95 - l95)


class TestCompositeSignal:
    def test_bullish_sentiment_gives_a_positive_signal(self):
        signal = compute_composite_signal(
            _features(sentiment_polarity=0.9, sentiment_intensity=0.8), SignalWeights()
        )
        assert signal.iloc[0] > 0

    def test_bearish_sentiment_gives_a_negative_signal(self):
        signal = compute_composite_signal(
            _features(sentiment_polarity=-0.9, sentiment_intensity=0.8), SignalWeights()
        )
        assert signal.iloc[0] < 0

    def test_neutral_sentiment_gives_no_signal(self):
        # Engagement without a direction must contribute nothing.
        signal = compute_composite_signal(
            _features(sentiment_polarity=0.0, engagement_score=1.0), SignalWeights()
        )
        assert signal.iloc[0] == pytest.approx(0.0, abs=1e-6)

    def test_output_is_bounded(self):
        signal = compute_composite_signal(
            _features(
                sentiment_polarity=1.0,
                sentiment_intensity=1.0,
                engagement_score=1.0,
                engagement_velocity=1.0,
                keyword_score=1.0,
                hashtag_importance=1.0,
            ),
            SignalWeights(),
        )
        assert -1.0 <= signal.iloc[0] <= 1.0

    def test_credibility_gate_reduces_magnitude(self):
        strong = compute_composite_signal(
            _features(sentiment_polarity=0.9, sentiment_intensity=0.9, credibility=1.0),
            SignalWeights(),
        )
        weak = compute_composite_signal(
            _features(sentiment_polarity=0.9, sentiment_intensity=0.9, credibility=0.1),
            SignalWeights(),
        )
        assert abs(weak.iloc[0]) < abs(strong.iloc[0])

    def test_gate_can_be_disabled(self):
        features = _features(sentiment_polarity=0.9, sentiment_intensity=0.9, credibility=0.1)
        gated = compute_composite_signal(features, SignalWeights())
        ungated = compute_composite_signal(features, SignalWeights(), apply_credibility=False)
        assert abs(ungated.iloc[0]) > abs(gated.iloc[0])

    def test_missing_columns_raise(self):
        with pytest.raises(ValueError, match="missing columns"):
            compute_composite_signal(pd.DataFrame({"sentiment_polarity": [0.5]}), SignalWeights())

    def test_empty_features_give_an_empty_signal(self):
        signal = compute_composite_signal(
            pd.DataFrame(columns=list(FEATURE_COLUMNS)), SignalWeights()
        )
        assert signal.empty

    def test_weights_actually_change_the_result(self):
        features = _features(
            sentiment_polarity=0.8, sentiment_intensity=0.5, engagement_score=1.0
        )
        sentiment_heavy = compute_composite_signal(
            features, SignalWeights(sentiment=0.9, engagement=0.1, keyword=0.0, recency=0.0)
        )
        engagement_heavy = compute_composite_signal(
            features, SignalWeights(sentiment=0.1, engagement=0.9, keyword=0.0, recency=0.0)
        )
        assert sentiment_heavy.iloc[0] != engagement_heavy.iloc[0]


class TestAggregation:
    @pytest.fixture
    def scored(self, config, clean_frame):
        features = FeatureExtractor(config.analysis).transform(
            clean_frame, reference_time=REFERENCE_TIME
        )
        signal = compute_composite_signal(features, config.analysis.signal.weights)
        return clean_frame, features, signal

    def test_produces_one_row_per_bucket(self, config, scored):
        frame, features, signal = scored
        aggregated = aggregate_signals(frame, features, signal, config.analysis.signal)
        assert not aggregated.empty
        assert aggregated["tweet_count"].sum() == len(frame)

    def test_schema_columns_present(self, config, scored):
        frame, features, signal = scored
        aggregated = aggregate_signals(frame, features, signal, config.analysis.signal)
        for column in (
            "bucket_start", "bucket_start_ist", "composite_signal", "ci_lower",
            "ci_upper", "direction", "confidence", "unique_users",
        ):
            assert column in aggregated.columns

    def test_thin_buckets_get_no_interval_and_stay_neutral(self, config, scored):
        frame, features, signal = scored
        aggregated = aggregate_signals(frame, features, signal, config.analysis.signal)
        thin = aggregated[aggregated["tweet_count"] < config.analysis.signal.min_bucket_size]
        assert thin["ci_lower"].isna().all()
        assert (thin["direction"] == "neutral").all()

    def test_a_bucket_straddling_zero_is_neutral(self, config, scored):
        frame, features, signal = scored
        aggregated = aggregate_signals(frame, features, signal, config.analysis.signal)
        usable = aggregated.dropna(subset=["ci_lower", "ci_upper"])
        straddling = usable[(usable["ci_lower"] < 0) & (usable["ci_upper"] > 0)]
        assert (straddling["direction"] == "neutral").all()

    def test_directional_buckets_have_intervals_excluding_zero(self, config, scored):
        frame, features, signal = scored
        aggregated = aggregate_signals(frame, features, signal, config.analysis.signal)
        directional = aggregated[aggregated["direction"] != "neutral"]
        for _, row in directional.iterrows():
            assert row["ci_lower"] > 0 or row["ci_upper"] < 0

    def test_empty_frame(self, config):
        aggregated = aggregate_signals(
            pd.DataFrame(), pd.DataFrame(), pd.Series(dtype=float), config.analysis.signal
        )
        assert aggregated.empty

    def test_reproducible_with_a_seeded_generator(self, config, scored):
        frame, features, signal = scored
        first = aggregate_signals(
            frame, features, signal, config.analysis.signal, rng=np.random.default_rng(9)
        )
        second = aggregate_signals(
            frame, features, signal, config.analysis.signal, rng=np.random.default_rng(9)
        )
        pd.testing.assert_frame_equal(first, second)

    def test_summary_reports_totals(self, config, scored):
        frame, features, signal = scored
        aggregated = aggregate_signals(frame, features, signal, config.analysis.signal)
        summary = summarize(signal, aggregated, features)
        assert summary["tweets"] == len(frame)
        assert summary["overall_direction"] in {"bullish", "bearish", "neutral"}
        assert (
            summary["bullish_tweets"] + summary["bearish_tweets"] + summary["neutral_tweets"]
            == len(frame)
        )
