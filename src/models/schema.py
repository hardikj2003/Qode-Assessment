"""Arrow/pandas schema definitions.

The schema is declared once, here, and everything downstream conforms to it.
Two properties drive the choices:

* **Dictionary encoding for low-cardinality strings.** ``username``,
  ``source_query`` and ``lang`` repeat heavily. Dictionary encoding stores the
  distinct values once and an int32 index per row, which on a 20k-row sample
  cuts the username column from ~1.1 MB to ~90 KB and makes group-bys operate
  on integers.
* **Smallest integer that cannot overflow.** Reply/quote counts fit in int32
  comfortably; ``views`` can reach nine figures on a viral post, so it stays
  int64. Getting this wrong is a silent data-corruption bug, so the widths are
  documented next to the fields.

Nested list columns (``hashtags``, ``mentions``, ...) are kept as Arrow lists
rather than exploded into a join table: the cardinality per row is tiny (median
2-3), Parquet stores them with run-length encoding, and it keeps a tweet a
single row, which is what every downstream consumer wants.
"""

from __future__ import annotations

from typing import Final

import pyarrow as pa

from src.config.constants import SCHEMA_VERSION

__all__ = [
    "ARROW_SCHEMA",
    "PANDAS_DTYPES",
    "CATEGORICAL_COLUMNS",
    "LIST_COLUMNS",
    "SIGNAL_ARROW_SCHEMA",
    "estimate_row_bytes",
]

_UTC_TS = pa.timestamp("us", tz="UTC")
_IST_TS = pa.timestamp("us", tz="Asia/Kolkata")
_DICT_STR = pa.dictionary(pa.int32(), pa.string())

ARROW_SCHEMA: Final[pa.Schema] = pa.schema(
    [
        # --- identity -------------------------------------------------------
        pa.field("tweet_id", pa.string(), nullable=False),
        pa.field("username", _DICT_STR, nullable=False),
        pa.field("display_name", pa.string(), nullable=True),
        pa.field("url", pa.string(), nullable=False),
        # --- time -----------------------------------------------------------
        # Microsecond precision: X only exposes second resolution, and us is the
        # widest unit pandas round-trips without silently upcasting to ns.
        pa.field("timestamp", _UTC_TS, nullable=False),
        pa.field("timestamp_ist", _IST_TS, nullable=False),
        pa.field("collected_at", _UTC_TS, nullable=False),
        pa.field("collection_date", pa.string(), nullable=False),
        # --- content --------------------------------------------------------
        pa.field("content", pa.string(), nullable=False),
        pa.field("content_clean", pa.string(), nullable=False),
        pa.field("content_hash", pa.string(), nullable=False),
        # SimHash is a 64-bit unsigned fingerprint; stored signed because
        # Parquet readers in the wider ecosystem handle int64 more uniformly.
        pa.field("simhash", pa.int64(), nullable=False),
        # --- engagement -----------------------------------------------------
        pa.field("replies", pa.int32(), nullable=False),
        pa.field("reposts", pa.int32(), nullable=False),
        pa.field("likes", pa.int32(), nullable=False),
        pa.field("quotes", pa.int32(), nullable=False),
        pa.field("views", pa.int64(), nullable=False),  # can exceed 2^31 on viral posts
        pa.field("engagement_total", pa.float32(), nullable=False),
        # --- extracted entities ---------------------------------------------
        pa.field("hashtags", pa.list_(pa.string()), nullable=False),
        pa.field("mentions", pa.list_(pa.string()), nullable=False),
        pa.field("cashtags", pa.list_(pa.string()), nullable=False),
        pa.field("tickers", pa.list_(pa.string()), nullable=False),
        pa.field("indices", pa.list_(pa.string()), nullable=False),
        # --- cheap derived features -----------------------------------------
        pa.field("emoji_count", pa.int16(), nullable=False),
        pa.field("char_count", pa.int16(), nullable=False),
        pa.field("word_count", pa.int16(), nullable=False),
        pa.field("has_devanagari", pa.bool_(), nullable=False),
        pa.field("is_retweet", pa.bool_(), nullable=False),
        pa.field("is_reply", pa.bool_(), nullable=False),
        pa.field("is_verified", pa.bool_(), nullable=False),
        pa.field("is_promotional", pa.bool_(), nullable=False),
        pa.field("during_market_hours", pa.bool_(), nullable=False),
        # --- provenance -----------------------------------------------------
        pa.field("lang", _DICT_STR, nullable=False),
        pa.field("source_query", _DICT_STR, nullable=False),
        pa.field("schema_version", _DICT_STR, nullable=False),
    ],
    metadata={
        b"schema_version": SCHEMA_VERSION.encode(),
        b"description": b"Indian equity market Twitter/X chatter, cleaned and deduplicated",
    },
)

#: Columns that pandas should hold as ``category``. Chosen by the same
#: low-cardinality argument as the Arrow dictionary encoding.
CATEGORICAL_COLUMNS: Final[tuple[str, ...]] = (
    "username",
    "lang",
    "source_query",
    "schema_version",
    "collection_date",
)

LIST_COLUMNS: Final[tuple[str, ...]] = (
    "hashtags",
    "mentions",
    "cashtags",
    "tickers",
    "indices",
)

#: Explicit pandas dtypes. Passing these to ``astype`` after construction is
#: what prevents pandas from defaulting every integer column to int64 and every
#: float to float64, which roughly doubles in-memory size for no benefit.
PANDAS_DTYPES: Final[dict[str, str]] = {
    "tweet_id": "string",
    "username": "category",
    "display_name": "string",
    "url": "string",
    "content": "string",
    "content_clean": "string",
    "content_hash": "string",
    "simhash": "int64",
    "replies": "int32",
    "reposts": "int32",
    "likes": "int32",
    "quotes": "int32",
    "views": "int64",
    "engagement_total": "float32",
    "emoji_count": "int16",
    "char_count": "int16",
    "word_count": "int16",
    "has_devanagari": "bool",
    "is_retweet": "bool",
    "is_reply": "bool",
    "is_verified": "bool",
    "is_promotional": "bool",
    "during_market_hours": "bool",
    "lang": "category",
    "source_query": "category",
    "schema_version": "category",
    "collection_date": "category",
}

#: Schema for the aggregated signal table written alongside the tweet dataset.
SIGNAL_ARROW_SCHEMA: Final[pa.Schema] = pa.schema(
    [
        pa.field("bucket_start", _UTC_TS, nullable=False),
        pa.field("bucket_start_ist", _IST_TS, nullable=False),
        pa.field("tweet_count", pa.int32(), nullable=False),
        pa.field("composite_signal", pa.float32(), nullable=True),
        pa.field("ci_lower", pa.float32(), nullable=True),
        pa.field("ci_upper", pa.float32(), nullable=True),
        pa.field("ci_width", pa.float32(), nullable=True),
        pa.field("sentiment_mean", pa.float32(), nullable=True),
        pa.field("engagement_mean", pa.float32(), nullable=True),
        pa.field("keyword_mean", pa.float32(), nullable=True),
        pa.field("recency_mean", pa.float32(), nullable=True),
        pa.field("bullish_share", pa.float32(), nullable=True),
        pa.field("bearish_share", pa.float32(), nullable=True),
        pa.field("unique_users", pa.int32(), nullable=False),
        pa.field("direction", _DICT_STR, nullable=False),
        pa.field("confidence", pa.float32(), nullable=True),
    ]
)


def estimate_row_bytes(avg_content_chars: int = 160, avg_list_items: int = 6) -> int:
    """Rough in-memory footprint of one row, for capacity planning.

    Used by the storage layer to choose batch sizes and by the README's
    scalability section. Deliberately an estimate rather than a measurement:
    the point is to size buffers, not to be exact.

    Args:
        avg_content_chars: mean length of ``content``; ``content_clean`` is
            assumed similar.
        avg_list_items: total elements across all five list columns.

    Returns:
        Approximate bytes per row held in a pandas frame.
    """
    fixed_numeric = 4 * 4 + 8 + 8 + 4 + 2 * 3 + 1 * 6  # ints, floats, bools
    timestamps = 8 * 3
    strings = avg_content_chars * 2 * 1  # UTF-8, mostly ASCII, x2 content columns
    ids_and_urls = 19 + 60 + 16  # tweet_id, url, content_hash
    lists = avg_list_items * 12  # pointer + short string overhead
    categoricals = 4 * 5  # int32 dictionary codes
    return fixed_numeric + timestamps + strings + ids_and_urls + lists + categoricals
