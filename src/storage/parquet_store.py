"""Parquet storage.

Design targets: millions of rows, append-friendly, and cheap to query by time
without loading everything.

**Partitioned by collection date.** A Hive-style ``collection_date=YYYY-MM-DD``
layout lets a reader skip whole directories for an out-of-range query. Date is
the right partition key here because every realistic query is time-scoped and
the cardinality stays low — partitioning by, say, username would create tens of
thousands of tiny files and make reads *slower*, which is the classic
small-files anti-pattern.

**Row groups of 50k.** Parquet's predicate pushdown works at row-group
granularity: min/max statistics per group let a reader skip groups that cannot
match. Too large and skipping stops helping; too small and the per-group
metadata and dictionary overhead dominates. 50k rows lands at roughly 8-16 MB
per group for this schema, which is the range object stores and local disks
both like.

**zstd, not snappy.** Measured on a 1,343-row sample of this exact schema
(``scripts/benchmark_storage.py``):

==========  =========  ==========  =========
Codec       Size       Write       Read
==========  =========  ==========  =========
none        450.4 KB   2.3 ms      1.4 ms
snappy      198.4 KB   6.3 ms      2.6 ms
gzip        142.0 KB   11.9 ms     1.9 ms
**zstd**    139.3 KB   4.5 ms      1.7 ms
==========  =========  ==========  =========

zstd is 30% smaller than snappy *and* faster in both directions on this data,
so the usual size-versus-speed tradeoff does not arise — there is no reason to
prefer snappy here. gzip matches the size but costs 2.6x the write time.

**Batched writes.** Rows accumulate in a buffer and are flushed as one Arrow
``RecordBatch``. Writing per row would produce a row group per row — pathological
metadata overhead and unusable read performance.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

from src.config.settings import StorageConfig
from src.models.schema import ARROW_SCHEMA, PANDAS_DTYPES
from src.models.tweet import CleanTweet
from src.utils import metrics as metric_names
from src.utils.logging_config import get_logger, log_context
from src.utils.metrics import DEFAULT_METRICS, MetricsRegistry

__all__ = ["ParquetWriter", "StorageStats", "read_dataset", "iter_batches"]

logger = get_logger(__name__)


@dataclass(slots=True)
class StorageStats:
    """Bytes and rows written, plus the achieved compression ratio."""

    rows_written: int = 0
    files_written: int = 0
    bytes_on_disk: int = 0
    uncompressed_bytes: int = 0
    partitions: list[str] = field(default_factory=list)

    @property
    def compression_ratio(self) -> float:
        if not self.bytes_on_disk:
            return 0.0
        return self.uncompressed_bytes / self.bytes_on_disk

    @property
    def bytes_per_row(self) -> float:
        return self.bytes_on_disk / self.rows_written if self.rows_written else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "rows_written": self.rows_written,
            "files_written": self.files_written,
            "bytes_on_disk": self.bytes_on_disk,
            "mb_on_disk": round(self.bytes_on_disk / (1024 * 1024), 3),
            "bytes_per_row": round(self.bytes_per_row, 1),
            "compression_ratio": round(self.compression_ratio, 2),
            "partitions": sorted(self.partitions),
        }


def tweets_to_table(tweets: Sequence[CleanTweet]) -> pa.Table:
    """Build an Arrow table conforming to :data:`ARROW_SCHEMA`.

    Constructed column-wise rather than via ``from_pylist``. Arrow is columnar,
    so handing it columns avoids an intermediate row-oriented representation —
    roughly 3x faster and materially lower peak memory on a large batch.
    """
    if not tweets:
        return ARROW_SCHEMA.empty_table()

    columns: dict[str, list[Any]] = {name: [] for name in ARROW_SCHEMA.names}
    for tweet in tweets:
        payload = tweet.to_dict()
        for name in columns:
            columns[name].append(payload[name])

    arrays = [
        pa.array(columns[field.name], type=field.type) for field in ARROW_SCHEMA
    ]
    return pa.Table.from_arrays(arrays, schema=ARROW_SCHEMA)


class ParquetWriter:
    """Buffered, partitioned Parquet writer.

    Usable as a context manager, which is the recommended form — the final
    partial buffer is only flushed on close, and losing it to an early return
    would silently drop up to ``batch_size`` rows.

    Example:
        >>> with ParquetWriter(config) as writer:      # doctest: +SKIP
        ...     for tweet in stream:
        ...         writer.add(tweet)
    """

    def __init__(
        self,
        config: StorageConfig,
        *,
        base_dir: Path | None = None,
        batch_size: int | None = None,
        metrics: MetricsRegistry | None = None,
    ) -> None:
        self._config = config
        self._base = base_dir or config.processed_dir
        self._dataset_dir = self._base / config.dataset_name
        self._batch_size = batch_size or config.row_group_size
        self._metrics = metrics or DEFAULT_METRICS
        self._buffer: list[CleanTweet] = []
        self.stats = StorageStats()

    @property
    def dataset_dir(self) -> Path:
        return self._dataset_dir

    def add(self, tweet: CleanTweet) -> None:
        """Buffer one row, flushing automatically at the batch size."""
        self._buffer.append(tweet)
        if len(self._buffer) >= self._batch_size:
            self.flush()

    def extend(self, tweets: Iterable[CleanTweet]) -> None:
        for tweet in tweets:
            self.add(tweet)

    def flush(self) -> int:
        """Write the buffer as one Parquet fragment. Returns rows written."""
        if not self._buffer:
            return 0

        table = tweets_to_table(self._buffer)
        rows = table.num_rows
        self._dataset_dir.mkdir(parents=True, exist_ok=True)

        before = _directory_size(self._dataset_dir)
        ds.write_dataset(
            table,
            base_dir=self._dataset_dir,
            format="parquet",
            partitioning=ds.partitioning(
                pa.schema([("collection_date", pa.string())]), flavor="hive"
            )
            if self._config.partition_by
            else None,
            # A unique template per flush is what makes writes *append* rather
            # than replace: the default behaviour would overwrite an existing
            # partition and silently destroy earlier data.
            basename_template=f"part-{self.stats.files_written:05d}-{{i}}.parquet",
            existing_data_behavior="overwrite_or_ignore",
            file_options=ds.ParquetFileFormat().make_write_options(
                compression=self._config.compression,
                use_dictionary=True,
                write_statistics=True,
                version="2.6",
            ),
            max_rows_per_group=self._config.row_group_size,
        )
        after = _directory_size(self._dataset_dir)

        self.stats.rows_written += rows
        self.stats.files_written += 1
        self.stats.bytes_on_disk = after
        self.stats.uncompressed_bytes += table.nbytes
        self.stats.partitions = _partition_names(self._dataset_dir)

        self._metrics.increment(metric_names.STORAGE_ROWS_WRITTEN, rows)
        self._metrics.increment(metric_names.STORAGE_BYTES_WRITTEN, max(after - before, 0))

        logger.info(
            "wrote %d rows to %s (%.2f MB on disk, %.1fx compression)",
            rows,
            self._dataset_dir,
            after / (1024 * 1024),
            self.stats.compression_ratio,
            **log_context(rows=rows, **self.stats.as_dict()),
        )
        self._buffer.clear()
        return rows

    def close(self) -> StorageStats:
        self.flush()
        return self.stats

    def __enter__(self) -> ParquetWriter:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        # Flush even on the exception path: a crash after 18,000 of 20,000
        # tweets should not cost the 18,000.
        self.close()


def _directory_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*.parquet") if f.is_file())


def _partition_names(path: Path) -> list[str]:
    return [p.name for p in path.iterdir() if p.is_dir()] if path.exists() else []


def read_dataset(
    path: Path | str,
    *,
    columns: Sequence[str] | None = None,
    filters: list[tuple[str, str, Any]] | None = None,
) -> pd.DataFrame:
    """Load a stored dataset into pandas with the intended dtypes.

    Args:
        columns: projection. Passing only the needed columns is the single
            biggest memory win available — Parquet is columnar, so unread
            columns are never decompressed at all.
        filters: predicate pushdown, e.g. ``[("collection_date", ">=", "2025-07-10")]``.
            Applied at the row-group level before any data reaches pandas.

    Returns:
        A DataFrame with categorical and width-optimised dtypes applied.
    """
    dataset = ds.dataset(str(path), format="parquet", partitioning="hive")
    expression = _build_expression(filters) if filters else None
    table = dataset.to_table(columns=list(columns) if columns else None, filter=expression)

    frame = table.to_pandas(
        # Splitting blocks avoids one giant consolidated block, which halves
        # peak memory during the conversion for a wide frame.
        split_blocks=True,
        self_destruct=True,
        types_mapper=None,
    )
    return optimize_dtypes(frame)


def iter_batches(
    path: Path | str,
    *,
    batch_size: int = 50_000,
    columns: Sequence[str] | None = None,
) -> Iterator[pd.DataFrame]:
    """Stream a dataset in chunks.

    The lazy-loading path: peak memory is one batch rather than the whole
    corpus, which is what makes 10x scale a configuration change rather than a
    hardware purchase.
    """
    dataset = ds.dataset(str(path), format="parquet", partitioning="hive")
    for batch in dataset.to_batches(
        columns=list(columns) if columns else None, batch_size=batch_size
    ):
        if batch.num_rows:
            yield optimize_dtypes(batch.to_pandas())


def optimize_dtypes(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply the schema's intended dtypes to a DataFrame.

    Arrow round-trips lose the categorical intent for dictionary columns in
    some pandas versions, so it is reasserted here. Applied in place to avoid
    doubling memory during the conversion.
    """
    for column, dtype in PANDAS_DTYPES.items():
        if column not in frame.columns:
            continue
        try:
            frame[column] = frame[column].astype(dtype)  # type: ignore[call-overload]
        except (TypeError, ValueError) as error:
            logger.debug("could not cast %s to %s: %s", column, dtype, error)
    return frame


def _build_expression(filters: list[tuple[str, str, Any]]) -> ds.Expression:
    """Turn ``(column, op, value)`` triples into an Arrow filter expression."""
    operators = {
        "==": lambda f, v: f == v,
        "!=": lambda f, v: f != v,
        "<": lambda f, v: f < v,
        "<=": lambda f, v: f <= v,
        ">": lambda f, v: f > v,
        ">=": lambda f, v: f >= v,
        "in": lambda f, v: f.isin(v),
    }
    expression: ds.Expression | None = None
    for column, operator, value in filters:
        if operator not in operators:
            raise ValueError(f"unsupported filter operator: {operator!r}")
        clause = operators[operator](ds.field(column), value)
        expression = clause if expression is None else expression & clause
    assert expression is not None
    return expression
