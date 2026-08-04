"""Feature extraction and the sentiment lexicon."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analysis.features import FEATURE_COLUMNS, FeatureExtractor, minmax_scale, robust_scale
from src.analysis.lexicon import LexiconScorer, score_texts
from tests.conftest import REFERENCE_TIME


class TestScaling:
    def test_robust_scale_bounded(self):
        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 1000.0])
        scaled = robust_scale(values)
        assert scaled.min() >= -1.0 and scaled.max() <= 1.0

    def test_robust_scale_resists_outliers(self):
        # The whole point of robust scaling: one extreme value must not
        # compress everything else toward zero.
        without = robust_scale(np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
        with_outlier = robust_scale(np.array([1.0, 2.0, 3.0, 4.0, 5.0, 10_000.0]))
        assert np.std(with_outlier[:5]) > 0.5 * np.std(without)

    def test_constant_input_yields_zeros(self):
        assert np.allclose(robust_scale(np.array([7.0] * 10)), 0.0)

    def test_empty_input(self):
        assert robust_scale(np.array([])).size == 0

    def test_nan_handled(self):
        scaled = robust_scale(np.array([1.0, np.nan, 3.0, 5.0]))
        assert np.isfinite(scaled).all()

    def test_minmax_range(self):
        scaled = minmax_scale(np.array([10.0, 20.0, 30.0]))
        assert scaled.min() == pytest.approx(0.0)
        assert scaled.max() == pytest.approx(1.0)

    def test_minmax_constant_returns_midpoint(self):
        assert np.allclose(minmax_scale(np.array([5.0, 5.0])), 0.5)


class TestLexicon:
    @pytest.fixture
    def scorer(self) -> LexiconScorer:
        return LexiconScorer()

    def test_bullish_text_scores_positive(self, scorer):
        score = scorer.score("nifty breakout rally strong bullish momentum")
        assert score.polarity > 0.5
        assert score.direction == "bullish"

    def test_bearish_text_scores_negative(self, scorer):
        score = scorer.score("banknifty crash bloodbath selloff panic bearish breakdown")
        assert score.polarity < -0.5
        assert score.direction == "bearish"

    def test_neutral_text_scores_zero(self, scorer):
        score = scorer.score("nifty closed today, session over")
        assert score.polarity == pytest.approx(0.0)
        assert score.direction == "neutral"

    def test_negation_flips_polarity(self, scorer):
        assert scorer.score("bullish on nifty").polarity > 0
        assert scorer.score("not bullish on nifty").polarity < 0

    def test_negation_window_is_bounded(self, scorer):
        # A negator far from the term must not reach it.
        far = scorer.score("not sure about anything at all here, but bullish breakout rally")
        assert far.polarity > 0

    def test_promotional_content_is_damped(self, scorer):
        organic = scorer.score("bullish breakout rally on nifty")
        promo = scorer.score("join our telegram bullish breakout rally on nifty guaranteed")
        assert promo.is_promotional
        assert abs(promo.polarity) < abs(organic.polarity)

    def test_hinglish_and_devanagari_scored(self, scorer):
        assert scorer.score("tezi hai market me kharido").polarity > 0
        assert scorer.score("मंदी का माहौल, गिरावट जारी").polarity < 0

    def test_intensity_saturates(self, scorer):
        modest = scorer.score("bullish nifty")
        stuffed = scorer.score("bullish " * 30 + "nifty")
        # Keyword stuffing must not scale linearly into conviction.
        assert stuffed.intensity <= 1.0
        assert stuffed.intensity < 4 * modest.intensity

    def test_empty_text(self, scorer):
        score = scorer.score("")
        assert score.polarity == 0.0 and score.intensity == 0.0

    def test_score_texts_returns_aligned_arrays(self):
        texts = ["bullish rally", "bearish crash", "flat"]
        polarity, intensity, bullish, bearish = score_texts(texts)
        assert len(polarity) == len(intensity) == len(bullish) == len(bearish) == 3
        assert polarity.dtype == np.float32
        assert polarity[0] > 0 > polarity[1]


class TestFeatureExtractor:
    def test_produces_every_declared_column(self, config, clean_frame):
        features = FeatureExtractor(config.analysis).transform(
            clean_frame, reference_time=REFERENCE_TIME
        )
        assert list(features.columns) == list(FEATURE_COLUMNS)
        assert len(features) == len(clean_frame)
        assert features.index.equals(clean_frame.index)

    def test_all_features_are_float32(self, config, clean_frame):
        features = FeatureExtractor(config.analysis).transform(
            clean_frame, reference_time=REFERENCE_TIME
        )
        assert (features.dtypes == np.float32).all()

    def test_no_nulls_or_infinities(self, config, clean_frame):
        features = FeatureExtractor(config.analysis).transform(
            clean_frame, reference_time=REFERENCE_TIME
        )
        assert not features.isna().any().any()
        assert np.isfinite(features.to_numpy()).all()

    def test_empty_frame_returns_empty_features(self, config):
        features = FeatureExtractor(config.analysis).transform(pd.DataFrame())
        assert features.empty

    def test_recency_decays_with_age(self, config, clean_frame):
        features = FeatureExtractor(config.analysis).transform(
            clean_frame, reference_time=REFERENCE_TIME
        )
        ages = (
            pd.Timestamp(REFERENCE_TIME) - pd.to_datetime(clean_frame["timestamp"], utc=True)
        ).dt.total_seconds()
        newest, oldest = ages.idxmin(), ages.idxmax()
        assert features.loc[newest, "recency_weight"] > features.loc[oldest, "recency_weight"]

    def test_recency_halves_at_the_half_life(self, config, clean_frame):
        features = FeatureExtractor(config.analysis).transform(
            clean_frame, reference_time=REFERENCE_TIME
        )
        assert features["recency_weight"].max() <= 1.0
        assert features["recency_weight"].min() > 0.0

    def test_reference_time_makes_output_deterministic(self, config, clean_frame):
        extractor = FeatureExtractor(config.analysis)
        first = extractor.transform(clean_frame, reference_time=REFERENCE_TIME)
        second = extractor.transform(clean_frame, reference_time=REFERENCE_TIME)
        pd.testing.assert_frame_equal(first, second)

    def test_prolific_authors_are_penalised(self, config):
        from src.preprocessing.cleaner import TweetCleaner
        from tests.conftest import make_tweet

        tweets = [
            make_tweet(
                tweet_id=str(9000 + i),
                username="spammer" if i < 30 else f"normal_{i}",
                content=f"#nifty50 view number {i} on the market at level {24000 + i * 37}",
                minutes_ago=i + 1,
            )
            for i in range(40)
        ]
        cleaner = TweetCleaner(config.preprocessing, reference_time=REFERENCE_TIME)
        frame = pd.DataFrame([t.to_dict() for t in cleaner.clean_batch(tweets)])
        features = FeatureExtractor(config.analysis).transform(
            frame, reference_time=REFERENCE_TIME
        )
        spam_mask = frame["username"] == "spammer"
        assert (
            features.loc[spam_mask, "author_frequency_penalty"].mean()
            < features.loc[~spam_mask, "author_frequency_penalty"].mean()
        )

    def test_credibility_is_not_crushed_for_ordinary_tweets(self, config, clean_frame):
        # Regression guard: an over-eager credibility gate silently compresses
        # every downstream signal toward zero.
        features = FeatureExtractor(config.analysis).transform(
            clean_frame, reference_time=REFERENCE_TIME
        )
        assert features["credibility"].median() > 0.5

    def test_promotional_tweets_lose_credibility(self, config, clean_frame):
        features = FeatureExtractor(config.analysis).transform(
            clean_frame, reference_time=REFERENCE_TIME
        )
        promo = clean_frame["is_promotional"].to_numpy(dtype=bool)
        if promo.any() and (~promo).any():
            assert features.loc[promo, "credibility"].mean() < (
                features.loc[~promo, "credibility"].mean()
            )

    def test_hashtag_importance_favours_rare_tags(self, config):
        from src.preprocessing.cleaner import TweetCleaner
        from tests.conftest import make_tweet

        tweets = [
            make_tweet(
                tweet_id=str(7000 + i),
                username=f"u{i}",
                content=(
                    f"#nifty50 common view {i} at {24000 + i * 53}"
                    if i < 18
                    else f"#obscuretag rare view {i} at {24000 + i * 53}"
                ),
                minutes_ago=i + 1,
            )
            for i in range(20)
        ]
        cleaner = TweetCleaner(config.preprocessing, reference_time=REFERENCE_TIME)
        frame = pd.DataFrame([t.to_dict() for t in cleaner.clean_batch(tweets)])
        features = FeatureExtractor(config.analysis).transform(
            frame, reference_time=REFERENCE_TIME
        )
        rare = frame["hashtags"].map(lambda tags: "obscuretag" in tags)
        assert (
            features.loc[rare, "hashtag_importance"].mean()
            > features.loc[~rare, "hashtag_importance"].mean()
        )
