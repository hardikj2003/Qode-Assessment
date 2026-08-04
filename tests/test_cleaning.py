"""Cleaning and text normalisation."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from src.preprocessing.cleaner import (
    TweetCleaner,
    extract_indices,
    extract_tickers,
    is_market_hours,
    is_promotional,
    to_ist,
)
from src.utils.text import (
    collapse_whitespace,
    count_emoji,
    extract_cashtags,
    extract_hashtags,
    extract_mentions,
    has_devanagari,
    normalize_unicode,
    strip_emoji,
    strip_retweet_prefix,
    strip_urls,
    tokenize,
)
from tests.conftest import REFERENCE_TIME, make_tweet


class TestUnicodeNormalisation:
    def test_styled_latin_folds_to_ascii(self):
        # Styled Unicode is common emphasis on X; if it survives normalisation
        # the keyword lexicon silently stops matching.
        assert normalize_unicode("𝗕𝗨𝗬 𝗡𝗜𝗙𝗧𝗬") == "BUY NIFTY"
        assert normalize_unicode("𝟮𝟰𝟬𝟬𝟬") == "24000"

    def test_zero_width_characters_removed(self):
        assert normalize_unicode("ni​fty‍50") == "nifty50"

    def test_devanagari_is_preserved(self):
        text = "निफ्टी में तेजी"
        assert normalize_unicode(text) == text
        assert has_devanagari(text)

    def test_nfkc_folds_compatibility_forms(self):
        assert normalize_unicode("ｎｉｆｔｙ") == "nifty"

    def test_empty_input(self):
        assert normalize_unicode("") == ""

    def test_whitespace_collapse_handles_newlines_and_tabs(self):
        assert collapse_whitespace("  nifty\n\n bank\tnifty  ") == "nifty bank nifty"


class TestEntityExtraction:
    def test_hashtags_lowercased_and_deduplicated(self):
        assert extract_hashtags("#Nifty50 #NIFTY50 #banknifty") == ("nifty50", "banknifty")

    def test_hashtag_requires_a_letter(self):
        # "#24000" is a price, not a topic.
        assert extract_hashtags("#24000 #nifty50") == ("nifty50",)

    def test_devanagari_hashtags(self):
        assert "निफ्टी" in extract_hashtags("#निफ्टी की तेजी")

    def test_mentions(self):
        assert extract_mentions("cc @nsedeepak and @MarketGuru") == ("nsedeepak", "marketguru")

    def test_email_is_not_a_mention(self):
        assert extract_mentions("mail me at foo@example.com") == ()

    def test_cashtags_uppercased(self):
        assert extract_cashtags("$reliance and $TCS") == ("RELIANCE", "TCS")

    def test_urls_stripped_leaving_the_prose(self):
        text = "see https://t.co/abc123 and www.nse.com"
        assert strip_urls(text).split() == ["see", "and"]

    def test_retweet_prefix_stripped_body_kept(self):
        assert strip_retweet_prefix("RT @guru: nifty bullish") == "nifty bullish"

    def test_emoji_counted_and_strippable(self):
        text = "nifty up 🚀📈"
        assert count_emoji(text) == 2
        assert "🚀" not in strip_emoji(text)

    def test_tokenizer_keeps_numbers_and_drops_punctuation(self):
        assert tokenize("Buy NIFTY at 24,000!") == ["buy", "nifty", "at", "24", "000"]


class TestMarketDomain:
    def test_tickers_from_cashtags_and_bare_words(self):
        assert "RELIANCE" in extract_tickers("buy RELIANCE now", ())
        assert "TCS" in extract_tickers("bullish", ("tcs",))

    def test_non_ticker_capitals_are_ignored(self):
        assert extract_tickers("BUY CE NOW", ()) == ()

    def test_index_aliases_collapse_to_canonical(self):
        assert extract_indices("bnf breakout", ()) == ("BANKNIFTY",)
        assert extract_indices("", ("nifty50",)) == ("NIFTY50",)
        assert extract_indices("sensex closed higher", ()) == ("SENSEX",)

    def test_longest_alias_consumes_its_span(self):
        # "bank nifty" must not also report NIFTY50 via its own substring —
        # that would double-count the tweet across two instruments.
        assert extract_indices("bank nifty looks strong", ()) == ("BANKNIFTY",)
        assert extract_indices("bank nifty", ()) == ("BANKNIFTY",)

    def test_two_genuine_instruments_are_both_reported(self):
        found = extract_indices("banknifty outperforming sensex today", ())
        assert set(found) == {"BANKNIFTY", "SENSEX"}

    def test_promotional_detection(self):
        assert is_promotional("join our telegram for free tips")
        assert not is_promotional("nifty broke 24000 today")

    def test_ist_conversion(self):
        ist = to_ist(datetime(2025, 7, 11, 4, 0, tzinfo=UTC))
        assert (ist.hour, ist.minute) == (9, 30)

    def test_naive_datetime_rejected(self):
        with pytest.raises(ValueError, match="naive"):
            to_ist(datetime(2025, 7, 11, 4, 0))

    @pytest.mark.parametrize(
        ("hour", "minute", "expected"),
        [(9, 14, False), (9, 15, True), (12, 0, True), (15, 30, True), (15, 31, False)],
    )
    def test_market_hours_boundaries(self, hour, minute, expected):
        moment = to_ist(datetime(2025, 7, 11, 0, 0, tzinfo=UTC)).replace(
            hour=hour, minute=minute
        )
        assert is_market_hours(moment) is expected

    def test_weekend_is_never_market_hours(self):
        saturday = to_ist(datetime(2025, 7, 12, 6, 0, tzinfo=UTC))  # Sat 11:30 IST
        assert saturday.weekday() == 5
        assert is_market_hours(saturday) is False


class TestTweetCleaner:
    def test_produces_a_complete_record(self, config):
        cleaner = TweetCleaner(config.preprocessing, reference_time=REFERENCE_TIME)
        clean = cleaner.clean_one(make_tweet())

        assert clean is not None
        assert clean.tweet_id == "1811234567890123456"
        assert clean.username == "trader_one"
        assert "nifty50" in clean.hashtags
        assert clean.indices == ("NIFTY50",)
        assert clean.timestamp.tzinfo is not None
        assert clean.engagement_total > 0
        assert clean.content_clean == clean.content_clean.lower()

    def test_analysis_text_strips_urls_emoji_and_handles(self, config):
        cleaner = TweetCleaner(config.preprocessing, reference_time=REFERENCE_TIME)
        clean = cleaner.clean_one(
            make_tweet(content="nifty up 🚀 https://t.co/abc cc @guru #nifty50")
        )
        assert clean is not None
        assert "🚀" not in clean.content_clean
        assert "https" not in clean.content_clean
        assert "guru" not in clean.content_clean
        # The readable field keeps everything.
        assert "🚀" in clean.content

    def test_empty_content_is_dropped(self, config):
        cleaner = TweetCleaner(config.preprocessing, reference_time=REFERENCE_TIME)
        assert cleaner.clean_one(make_tweet(content="   ​  ")) is None
        assert cleaner.stats.dropped_empty == 1

    def test_future_timestamp_is_dropped(self, config):
        cleaner = TweetCleaner(config.preprocessing, reference_time=REFERENCE_TIME)
        future = make_tweet(timestamp=REFERENCE_TIME + timedelta(hours=2))
        assert cleaner.clean_one(future) is None
        assert cleaner.stats.dropped_future == 1

    def test_out_of_window_tweet_is_dropped(self, config):
        cleaner = TweetCleaner(config.preprocessing, reference_time=REFERENCE_TIME)
        stale = make_tweet(timestamp=REFERENCE_TIME - timedelta(hours=30))
        assert cleaner.clean_one(stale) is None
        assert cleaner.stats.dropped_out_of_window == 1

    def test_window_enforcement_can_be_disabled(self, config):
        import dataclasses

        relaxed = dataclasses.replace(config.preprocessing, enforce_lookback_window=False)
        cleaner = TweetCleaner(relaxed, reference_time=REFERENCE_TIME)
        stale = make_tweet(timestamp=REFERENCE_TIME - timedelta(hours=30))
        assert cleaner.clean_one(stale) is not None

    def test_missing_engagement_becomes_zero_not_null(self, config):
        cleaner = TweetCleaner(config.preprocessing, reference_time=REFERENCE_TIME)
        clean = cleaner.clean_one(
            make_tweet(likes=None, reposts=None, replies=None, views=None)
        )
        assert clean is not None
        assert (clean.likes, clean.reposts, clean.replies, clean.views) == (0, 0, 0, 0)

    def test_devanagari_tweet_survives_and_is_flagged(self, config):
        cleaner = TweetCleaner(config.preprocessing, reference_time=REFERENCE_TIME)
        clean = cleaner.clean_one(
            make_tweet(content="𝗡𝗜𝗙𝗧𝗬 में जबरदस्त तेजी 📈 #nifty50")
        )
        assert clean is not None
        assert clean.has_devanagari
        assert "NIFTY" in clean.content  # styled Latin folded
        assert "तेजी" in clean.content

    def test_counts_are_clamped_to_int16(self, config):
        cleaner = TweetCleaner(config.preprocessing, reference_time=REFERENCE_TIME)
        clean = cleaner.clean_one(make_tweet(content="nifty " * 20000))
        assert clean is not None
        assert clean.char_count <= 32_767
        assert clean.word_count <= 32_767

    def test_batch_retains_distinct_tweets(self, config, raw_tweets):
        cleaner = TweetCleaner(config.preprocessing, reference_time=REFERENCE_TIME)
        cleaned = cleaner.clean_batch(raw_tweets)
        # The RELIANCE and TCS calls are structurally similar but distinct
        # trades, and must both survive.
        contents = " ".join(t.content_clean for t in cleaned)
        assert "reliance" in contents
        assert "tcs" in contents
        assert cleaner.stats.emitted == len(cleaned)

    def test_stream_is_lazy(self, config):
        cleaner = TweetCleaner(config.preprocessing, reference_time=REFERENCE_TIME)
        stream = cleaner.clean_stream(make_tweet(tweet_id=str(i)) for i in range(5))
        assert cleaner.stats.received == 0  # nothing consumed yet
        next(stream)
        assert cleaner.stats.received == 1
