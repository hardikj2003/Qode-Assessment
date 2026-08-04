"""Three-tier deduplication.

Retail FinTwit is heavily duplicated: the same tip is reposted by dozens of
accounts, often with a word or hashtag changed to defeat naive matching. Left
in, duplicates inflate every frequency count and let one coordinated group
dominate the aggregate signal — which is exactly the failure mode a trading
signal must not have.

Tiers, cheapest first:

============  ==============================  ===========  ==============
Tier          Catches                         Lookup       Cost per doc
============  ==============================  ===========  ==============
1. Tweet ID   the same tweet seen twice        set          O(1)
2. Hash       byte-identical normalised text   dict         O(1)
3. SimHash    near-identical text              LSH buckets  O(1) expected
============  ==============================  ===========  ==============

**Why LSH rather than pairwise comparison.** Comparing every new document
against all previous ones is O(n²) — 200 million comparisons at 20k documents.
The LSH index splits each 64-bit fingerprint into 8 bands of 8 bits and indexes
each band separately; two documents within a small Hamming distance must, with
high probability, agree exactly on at least one band, so only documents sharing
a band are ever compared. That makes the expected cost per document O(bands ×
bucket size), i.e. constant.

**Recall.** Simulated over 40,000 random bit-flip patterns at 64 bits with 8
bands of 8 bits:

===================  ======
True Hamming dist.   Recall
===================  ======
2                    1.000
4                    1.000
6                    1.000
8                    0.996
12                   0.856
===================  ======

The default threshold of 6 therefore sits comfortably inside the region of
effectively perfect recall. Raising it past ~8 starts trading recall away, and
the configuration comment says so.

**Where the threshold came from.** Measured on hand-built pairs from this
domain (``scripts/calibrate_dedup.py``):

* 45 pairs of genuinely distinct market tweets sharing heavy boilerplate —
  minimum observed distance **9**, median 30. That includes the hard case of
  two tweets differing only in their price levels ("above 24000 target 24200"
  vs "above 24500 target 24700"), which measures 9 and must *not* be merged:
  those are different trades.
* 3 pairs of true spam reposts with cosmetic edits — distances 4, 6, 9.

A threshold of 6 therefore produced zero false merges across all 45 distinct
pairs while catching the tighter reposts. The gap between 6 and 9 is the entire
safety margin, which is why the value is not raised casually: the failure mode
of over-merging is silent deletion of real data.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from src.utils.logging_config import get_logger, log_context
from src.utils.text import simhash

__all__ = ["DeduplicationStats", "Deduplicator", "SimHashIndex"]

logger = get_logger(__name__)

#: Bands the fingerprint is split into. 8 × 8 bits keeps ~100% recall at the
#: default threshold while leaving 256 buckets per band, so bucket occupancy
#: stays low enough that candidate lists remain short.
DEFAULT_BANDS = 8


class SimHashIndex:
    """Banded LSH index over SimHash fingerprints.

    Args:
        bits: fingerprint width; must be divisible by ``bands``.
        bands: number of bands. More bands means higher recall and larger
            candidate lists.
        threshold: maximum Hamming distance treated as a match.
    """

    __slots__ = ("_bands", "_bits", "_band_bits", "_buckets", "_fingerprints", "_threshold")

    def __init__(self, *, bits: int = 64, bands: int = DEFAULT_BANDS, threshold: int = 6) -> None:
        if bits % bands != 0:
            raise ValueError(f"bits ({bits}) must be divisible by bands ({bands})")
        if threshold < 0:
            raise ValueError("threshold must be non-negative")

        self._bits = bits
        self._bands = bands
        self._band_bits = bits // bands
        self._threshold = threshold
        # band index -> (block, band value) -> list of document keys
        self._buckets: list[defaultdict[tuple[str, int], list[str]]] = [
            defaultdict(list) for _ in range(bands)
        ]
        self._fingerprints: dict[str, int] = {}

    def _band_values(self, fingerprint: int, block: str) -> list[tuple[str, int]]:
        """Band keys for a fingerprint, namespaced by its blocking key.

        Folding the block into the bucket key is what makes blocking free: two
        documents in different blocks land in different buckets and are never
        even proposed as candidates, so the guard costs one string concatenation
        rather than a post-filter pass.
        """
        mask = (1 << self._band_bits) - 1
        return [
            (block, (fingerprint >> (band * self._band_bits)) & mask)
            for band in range(self._bands)
        ]

    def query(self, fingerprint: int, block: str = "") -> str | None:
        """Return the key of an indexed near-duplicate, or ``None``.

        Candidates are gathered from every band the fingerprint touches, then
        verified with an exact Hamming distance — the bands only propose, they
        never decide, so there are no false positives from the LSH itself.
        """
        checked: set[str] = set()
        for band, value in enumerate(self._band_values(fingerprint, block)):
            for key in self._buckets[band].get(value, ()):
                if key in checked:
                    continue
                checked.add(key)
                if (self._fingerprints[key] ^ fingerprint).bit_count() <= self._threshold:
                    return key
        return None

    def add(self, key: str, fingerprint: int, block: str = "") -> None:
        """Index a document. Silently ignores a repeated key."""
        if key in self._fingerprints:
            return
        self._fingerprints[key] = fingerprint
        for band, value in enumerate(self._band_values(fingerprint, block)):
            self._buckets[band][value].append(key)

    def __len__(self) -> int:
        return len(self._fingerprints)

    @property
    def bucket_stats(self) -> dict[str, float]:
        """Occupancy statistics — the health metric for the index.

        A mean bucket size that climbs toward the corpus size means the bands
        have stopped discriminating and lookups have degraded to linear scans.
        """
        sizes = [len(keys) for band in self._buckets for keys in band.values()]
        if not sizes:
            return {"buckets": 0, "mean_size": 0.0, "max_size": 0}
        return {
            "buckets": len(sizes),
            "mean_size": round(sum(sizes) / len(sizes), 2),
            "max_size": max(sizes),
        }


@dataclass(slots=True)
class DeduplicationStats:
    """Counts for each tier, reported in the run summary."""

    total: int = 0
    unique: int = 0
    duplicate_ids: int = 0
    exact_duplicates: int = 0
    near_duplicates: int = 0
    index_stats: dict[str, float] = field(default_factory=dict)

    @property
    def duplicate_rate(self) -> float:
        return (self.total - self.unique) / self.total if self.total else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "unique": self.unique,
            "duplicate_ids": self.duplicate_ids,
            "exact_duplicates": self.exact_duplicates,
            "near_duplicates": self.near_duplicates,
            "duplicate_rate": round(self.duplicate_rate, 4),
            "index": self.index_stats,
        }


class Deduplicator:
    """Streaming three-tier deduplicator.

    Streaming by design: :meth:`is_duplicate` decides on one document at a time
    with no lookahead, so it works identically inside the scrape loop and in a
    batch pass over a stored dataset, and memory stays O(unique documents).
    """

    def __init__(
        self,
        *,
        simhash_bits: int = 64,
        threshold: int = 6,
        shingle_size: int = 1,
        bands: int = DEFAULT_BANDS,
    ) -> None:
        self._bits = simhash_bits
        self._shingle_size = shingle_size
        self._seen_ids: set[str] = set()
        self._hashes: dict[str, str] = {}
        self._index = SimHashIndex(bits=simhash_bits, bands=bands, threshold=threshold)
        self.stats = DeduplicationStats()

    def fingerprint(self, text: str) -> int:
        return simhash(text, bits=self._bits, shingle_size=self._shingle_size)

    def is_duplicate(
        self,
        *,
        tweet_id: str,
        content_hash: str,
        text: str,
        fingerprint: int | None = None,
        block_key: str = "",
    ) -> tuple[bool, str | None]:
        """Test a document and register it if it is new.

        Args:
            tweet_id: unique post identifier.
            content_hash: digest of the normalised text.
            text: normalised text, used only if ``fingerprint`` is not given.
            fingerprint: precomputed SimHash; pass it when the value is already
                stored to avoid recomputing.
            block_key: domain blocking key. Documents in different blocks are
                never compared. Callers pass the set of instruments a tweet
                references, which prevents the single most damaging false
                merge in this domain — "Buy RELIANCE above 2950 SL 2900" and
                "Buy TCS above 3900 SL 3850" are structurally near-identical
                but are different trades on different stocks.

        Returns:
            ``(is_duplicate, reason)`` where reason is one of ``"tweet_id"``,
            ``"exact"``, ``"near"`` or ``None``.
        """
        self.stats.total += 1

        if tweet_id in self._seen_ids:
            self.stats.duplicate_ids += 1
            return True, "tweet_id"

        # The exact tier is namespaced by the same block as the LSH tier, so
        # the two agree on what "a different instrument" means. In practice
        # identical text implies identical instruments, but keeping the tiers
        # consistent means a caller can reason about blocking once.
        hash_key = f"{block_key}\x00{content_hash}"
        if hash_key in self._hashes:
            self._seen_ids.add(tweet_id)
            self.stats.exact_duplicates += 1
            return True, "exact"

        value = fingerprint if fingerprint is not None else self.fingerprint(text)
        match = self._index.query(value, block_key)
        if match is not None:
            self._seen_ids.add(tweet_id)
            self.stats.near_duplicates += 1
            logger.debug("near-duplicate: %s matches %s", tweet_id, match)
            return True, "near"

        self._seen_ids.add(tweet_id)
        self._hashes[hash_key] = tweet_id
        self._index.add(tweet_id, value, block_key)
        self.stats.unique += 1
        return False, None

    def finalize(self) -> DeduplicationStats:
        """Freeze index statistics and log a summary."""
        self.stats.index_stats = self._index.bucket_stats
        logger.info(
            "deduplication: %d/%d unique (%.1f%% removed; %d id, %d exact, %d near)",
            self.stats.unique,
            self.stats.total,
            100.0 * self.stats.duplicate_rate,
            self.stats.duplicate_ids,
            self.stats.exact_duplicates,
            self.stats.near_duplicates,
            **log_context(**self.stats.as_dict()),
        )
        return self.stats

    def __len__(self) -> int:
        return len(self._seen_ids)
