"""Storage facade.

One object the rest of the application talks to, so no other module needs to
know where files live or which format a given artefact uses. The layout it
owns::

    data/
      raw/tweets_<run_id>.jsonl        append-only harvest journal
      processed/tweets/                partitioned Parquet dataset
        collection_date=2025-07-11/
          part-00000-0.parquet
      checkpoints/                     scrape resume state
    output/
      tweets.csv                       human-readable export
      signals.parquet                  aggregated trading signal

The raw JSONL journal is written *before* cleaning. It is the audit trail: if a
cleaning rule turns out to be wrong, the pipeline can be re-run from the journal
without re-scraping, which at 90 minutes per collection is the difference
between a five-minute fix and a lost afternoon.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.config.settings import StorageConfig
from src.models.schema import SIGNAL_ARROW_SCHEMA
from src.models.tweet import CleanTweet, RawTweet
from src.storage.csv_export import CsvExportResult, export_dataframe
from src.storage.parquet_store import ParquetWriter, StorageStats, iter_batches, read_dataset
from src.utils.logging_config import get_logger, log_context

__all__ = ["TweetRepository"]

logger = get_logger(__name__)


@dataclass(slots=True)
class RawJournalStats:
    path: Path
    records: int
    bytes_on_disk: int


class TweetRepository:
    """Read/write facade over the raw journal, Parquet dataset and exports."""

    #: Fabricated fixture data is quarantined here, never in `data/raw/`.
    SYNTHETIC_SUBDIR = "synthetic"

    def __init__(
        self, config: StorageConfig, *, run_id: str = "latest", synthetic: bool = False
    ) -> None:
        """Args:
            config: storage settings.
            run_id: identifies this run's journal file.
            synthetic: route writes to a quarantined subdirectory. Set by the
                ``demo`` command. Generated data must never land in the same
                directory as real collection — an analysis that silently blends
                fabricated tweets with scraped ones produces numbers that look
                fine and mean nothing, and nothing downstream can tell them
                apart after the fact.
        """
        self._config = config
        self._run_id = run_id
        self._synthetic = synthetic
        for directory in (config.raw_dir, config.processed_dir, config.checkpoint_dir):
            directory.mkdir(parents=True, exist_ok=True)
        if synthetic:
            self.synthetic_dir.mkdir(parents=True, exist_ok=True)

    # -- raw journal --------------------------------------------------------- #
    @property
    def synthetic_dir(self) -> Path:
        return self._config.raw_dir / self.SYNTHETIC_SUBDIR

    @property
    def raw_journal_path(self) -> Path:
        if self._synthetic:
            return self.synthetic_dir / f"synthetic_{self._run_id}.jsonl"
        return self._config.raw_dir / f"tweets_{self._run_id}.jsonl"

    def list_journals(self, *, include_synthetic: bool = False) -> list[Path]:
        """Every journal on disk, oldest first.

        Synthetic journals are excluded by default and live in their own
        subdirectory, so the exclusion is structural rather than a naming
        convention that a future writer could forget.
        """
        journals = sorted(self._config.raw_dir.glob("tweets_*.jsonl"))
        if include_synthetic:
            journals += sorted(self.synthetic_dir.glob("synthetic_*.jsonl"))
        return journals

    def read_all_raw(self, *, include_synthetic: bool = False) -> Iterator[RawTweet]:
        """Replay every journal.

        This is what ``analyze --from-journal`` needs: a fresh invocation has a
        new run id, so reading only *this* run's journal would always find an
        empty file.
        """
        journals = self.list_journals(include_synthetic=include_synthetic)
        if not journals:
            logger.warning("no raw journals found in %s", self._config.raw_dir)
            return
        logger.info(
            "replaying %d journal(s): %s",
            len(journals),
            ", ".join(path.name for path in journals),
        )
        for path in journals:
            yield from self.read_raw(path)

    def append_raw(self, tweets: Iterable[RawTweet]) -> RawJournalStats:
        """Append raw tweets to the JSONL journal.

        JSONL rather than Parquet for this stage: it is append-only with no
        footer to rewrite, so a killed process leaves a file that is still
        readable up to the last complete line. Parquet's footer-at-the-end
        format makes a truncated file unreadable in its entirety.
        """
        path = self.raw_journal_path
        count = 0
        with path.open("a", encoding="utf-8") as handle:
            for tweet in tweets:
                payload = tweet.to_dict()
                payload["timestamp"] = tweet.timestamp.isoformat()
                payload["collected_at"] = tweet.collected_at.isoformat()
                handle.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
                count += 1

        size = path.stat().st_size if path.exists() else 0
        logger.info(
            "journalled %d raw tweets to %s", count, path,
            **log_context(records=count, path=str(path)),
        )
        return RawJournalStats(path=path, records=count, bytes_on_disk=size)

    def read_raw(self, path: Path | None = None) -> Iterator[RawTweet]:
        """Replay the raw journal.

        Malformed lines are skipped with a warning rather than aborting the
        replay — the journal's entire purpose is to survive partial writes.
        """
        target = path or self.raw_journal_path
        if not target.exists():
            logger.warning("no raw journal at %s", target)
            return

        skipped = 0
        with target.open("r", encoding="utf-8") as handle:
            for number, line in enumerate(handle, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    yield RawTweet.from_dict(json.loads(stripped))
                except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
                    skipped += 1
                    logger.debug("skipping journal line %d: %s", number, error)
        if skipped:
            logger.warning("skipped %d malformed journal lines", skipped)

    # -- processed dataset --------------------------------------------------- #
    @property
    def dataset_path(self) -> Path:
        return self._config.processed_dir / self._config.dataset_name

    def writer(self) -> ParquetWriter:
        return ParquetWriter(self._config)

    def write_clean(self, tweets: Iterable[CleanTweet]) -> StorageStats:
        """Write cleaned tweets to the partitioned Parquet dataset."""
        with self.writer() as writer:
            writer.extend(tweets)
        return writer.stats

    def load(
        self,
        *,
        columns: list[str] | None = None,
        filters: list[tuple[str, str, Any]] | None = None,
    ) -> pd.DataFrame:
        return read_dataset(self.dataset_path, columns=columns, filters=filters)

    def stream(
        self, *, batch_size: int = 50_000, columns: list[str] | None = None
    ) -> Iterator[pd.DataFrame]:
        return iter_batches(self.dataset_path, batch_size=batch_size, columns=columns)

    def dataset_exists(self) -> bool:
        return self.dataset_path.exists() and any(self.dataset_path.rglob("*.parquet"))

    # -- exports ------------------------------------------------------------- #
    def export_csv(self, frame: pd.DataFrame, path: Path | str) -> CsvExportResult:
        return export_dataframe(frame, path, max_rows=self._config.csv_max_rows)

    def write_signals(self, frame: pd.DataFrame, path: Path | str) -> Path:
        """Persist the aggregated signal table under its own schema.

        Written as a single file, not a partitioned dataset: the aggregate has
        one row per time bucket — a few hundred rows even for a large run — and
        partitioning it would create more directories than data.
        """
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)

        aligned = frame.copy()
        for field in SIGNAL_ARROW_SCHEMA:
            if field.name not in aligned.columns:
                aligned[field.name] = None
        aligned = aligned[[field.name for field in SIGNAL_ARROW_SCHEMA]]

        table = pa.Table.from_pandas(
            aligned, schema=SIGNAL_ARROW_SCHEMA, preserve_index=False
        )
        pq.write_table(table, target, compression=self._config.compression)
        logger.info(
            "wrote %d signal buckets to %s", table.num_rows, target,
            **log_context(rows=table.num_rows, path=str(target)),
        )
        return target
