"""Deduplication: SimHash, the LSH index, and the three-tier deduplicator."""

from __future__ import annotations

import pytest

from src.preprocessing.deduplicator import Deduplicator, SimHashIndex
from src.utils.text import hamming_distance, simhash


class TestSimHash:
    def test_identical_text_gives_identical_fingerprint(self):
        text = "nifty50 breakout above 24000"
        assert simhash(text) == simhash(text)

    def test_empty_text_is_zero(self):
        assert simhash("") == 0

    def test_near_duplicates_are_close(self):
        a = simhash("nifty50 strong breakout above 24000 buy call target 24200")
        b = simhash("nifty50 strong breakout above 24000 buy call target 24200 sure shot")
        assert hamming_distance(a, b) <= 10

    def test_short_texts_are_inherently_noisier(self):
        # Documented limitation: with few tokens, a single added word moves a
        # large fraction of the bits. Near-duplicate detection on very short
        # tweets is therefore weak by construction, not by accident.
        a = simhash("nifty breakout bullish")
        b = simhash("nifty breakout bullish now")
        assert hamming_distance(a, b) > 6

    def test_different_topics_are_far_apart(self):
        a = simhash("nifty50 strong breakout above 24000 buy call")
        b = simhash("banknifty crashing hard put buying aggressive bearish")
        assert hamming_distance(a, b) > 20

    def test_price_levels_keep_tweets_distinct(self):
        # The regression this guards: two different trades must not merge just
        # because they share a template.
        a = simhash("nifty50 strong breakout above 24000 buy call target 24200")
        b = simhash("nifty50 strong breakout above 24500 buy call target 24700")
        assert hamming_distance(a, b) > 6

    def test_fingerprint_fits_the_requested_width(self):
        assert 0 <= simhash("nifty bullish", bits=64) < (1 << 64)
        assert 0 <= simhash("nifty bullish", bits=32) < (1 << 32)

    def test_invalid_width_rejected(self):
        with pytest.raises(ValueError, match="multiple of 8"):
            simhash("nifty", bits=13)

    def test_shingles_make_the_hash_order_sensitive(self):
        a = simhash("nifty above 24000", shingle_size=2)
        b = simhash("24000 above nifty", shingle_size=2)
        assert hamming_distance(a, b) > 6


class TestSimHashIndex:
    def test_finds_a_near_duplicate(self):
        index = SimHashIndex(threshold=6)
        base = "nifty50 breakout above 24000 bullish momentum building strongly today for traders"
        index.add("first", simhash(base))
        assert index.query(simhash(base + " indeed")) == "first"

    def test_returns_none_for_unrelated_text(self):
        index = SimHashIndex(threshold=6)
        index.add("first", simhash("nifty50 breakout bullish"))
        assert index.query(simhash("banknifty crash bearish selloff panic")) is None

    def test_blocking_prevents_cross_instrument_matches(self):
        index = SimHashIndex(threshold=6)
        fingerprint = simhash("buy above 2950 sl 2900 target 3050")
        index.add("reliance", fingerprint, "RELIANCE")
        # An identical fingerprint in a different block must not match.
        assert index.query(fingerprint, "TCS") is None
        assert index.query(fingerprint, "RELIANCE") == "reliance"

    def test_bits_must_divide_into_bands(self):
        with pytest.raises(ValueError, match="divisible"):
            SimHashIndex(bits=64, bands=7)

    def test_negative_threshold_rejected(self):
        with pytest.raises(ValueError, match="non-negative"):
            SimHashIndex(threshold=-1)

    def test_repeated_key_is_ignored(self):
        index = SimHashIndex()
        index.add("a", 123)
        index.add("a", 456)
        assert len(index) == 1

    def test_bucket_stats_reported(self):
        index = SimHashIndex()
        for i in range(20):
            index.add(f"doc{i}", simhash(f"nifty level {i * 137} unique text here"))
        stats = index.bucket_stats
        assert stats["buckets"] > 0
        assert stats["max_size"] >= 1


class TestDeduplicator:
    def _check(self, dedup: Deduplicator, tweet_id: str, text: str, block: str = ""):
        import hashlib

        digest = hashlib.blake2b(text.encode(), digest_size=8).hexdigest()
        return dedup.is_duplicate(
            tweet_id=tweet_id, content_hash=digest, text=text, block_key=block
        )

    def test_first_occurrence_is_unique(self):
        dedup = Deduplicator()
        duplicate, reason = self._check(dedup, "1", "nifty bullish breakout")
        assert duplicate is False
        assert reason is None
        assert dedup.stats.unique == 1

    def test_same_tweet_id_caught_first(self):
        dedup = Deduplicator()
        self._check(dedup, "1", "nifty bullish")
        duplicate, reason = self._check(dedup, "1", "completely different text here")
        assert (duplicate, reason) == (True, "tweet_id")
        assert dedup.stats.duplicate_ids == 1

    def test_identical_text_from_another_account(self):
        dedup = Deduplicator()
        self._check(dedup, "1", "nifty bullish breakout above 24000")
        duplicate, reason = self._check(dedup, "2", "nifty bullish breakout above 24000")
        assert (duplicate, reason) == (True, "exact")
        assert dedup.stats.exact_duplicates == 1

    def test_near_duplicate_spam_detected(self):
        # The canonical evasion: repost the same boilerplate with a word
        # inflected so the exact hash no longer matches.
        dedup = Deduplicator()
        boilerplate = (
            "join our telegram channel now for free nifty banknifty intraday "
            "tips with guaranteed profit and sure shot targets every single day"
        )
        self._check(dedup, "1", boilerplate)
        duplicate, reason = self._check(dedup, "2", boilerplate.replace("profit", "profits"))
        assert (duplicate, reason) == (True, "near")
        assert dedup.stats.near_duplicates == 1

    def test_punctuation_and_emoji_do_not_defeat_dedup(self):
        dedup = Deduplicator()
        text = "banknifty support at 52000 hold long positions target 52500 today"
        self._check(dedup, "1", text)
        # The tokenizer drops these, so the fingerprints are identical.
        duplicate, _ = self._check(dedup, "2", text + " !!")
        assert duplicate is True

    def test_substantial_additions_are_kept_by_design(self):
        # Documented precision-first behaviour: appending real content moves a
        # tweet outside the threshold and it is retained. Wrongly deleting a
        # genuine tweet is the more costly error.
        dedup = Deduplicator()
        boilerplate = (
            "join our telegram channel now for free nifty banknifty intraday "
            "tips with guaranteed profit and sure shot targets every single day"
        )
        self._check(dedup, "1", boilerplate)
        duplicate, _ = self._check(dedup, "2", boilerplate + " limited seats available")
        assert duplicate is False

    def test_distinct_instruments_are_not_merged(self):
        # The false merge this guards against: templated tip tweets are almost
        # identical across different stocks, but they are different trades.
        dedup = Deduplicator()
        self._check(dedup, "1", "buy reliance above 2950 sl 2900 target 3050", "RELIANCE")
        duplicate, _ = self._check(dedup, "2", "buy tcs above 3900 sl 3850 target 4000", "TCS")
        assert duplicate is False
        assert dedup.stats.unique == 2

    def test_identical_text_in_different_blocks_stays_separate(self):
        dedup = Deduplicator()
        self._check(dedup, "1", "buy above 2950 sl 2900 target 3050", "RELIANCE")
        duplicate, _ = self._check(dedup, "2", "buy above 2950 sl 2900 target 3050", "TCS")
        assert duplicate is False

    def test_stats_and_rate(self):
        dedup = Deduplicator()
        self._check(dedup, "1", "nifty bullish breakout above 24000 strong")
        self._check(dedup, "2", "nifty bullish breakout above 24000 strong")
        self._check(dedup, "3", "banknifty bearish breakdown below 52000 weak")
        stats = dedup.finalize()
        assert stats.total == 3
        assert stats.unique == 2
        assert stats.duplicate_rate == pytest.approx(1 / 3)
        assert "mean_size" in stats.index_stats

    def test_precomputed_fingerprint_is_used(self):
        dedup = Deduplicator()
        text = "nifty bullish"
        # A deliberately wrong fingerprint proves the argument is honoured
        # rather than silently recomputed.
        dedup.is_duplicate(tweet_id="1", content_hash="aaa", text=text, fingerprint=0)
        duplicate, reason = dedup.is_duplicate(
            tweet_id="2", content_hash="bbb", text="totally different", fingerprint=0
        )
        assert (duplicate, reason) == (True, "near")
