"""CSV export.

Parquet is the storage format; CSV exists because reviewers, analysts and
spreadsheets want it. The export is therefore treated as a *view*, with
guardrails rather than ambitions:

* **Row cap.** CSV has no column pruning, no compression and no types. Writing
  ten million rows to CSV is a mistake the caller usually did not intend, so the
  export truncates at a configured cap and says so loudly.
* **List flattening.** CSV cannot represent a list, and Python's ``repr``
  (``['nifty', 'sensex']``) is a nuisance to parse anywhere else. Lists are
  joined on ``|`` — a character X's tokenizer never produces inside a hashtag.
* **UTF-8 with BOM.** Excel on Windows reads a plain UTF-8 CSV as cp1252 and
  renders every Devanagari character as mojibake. The BOM is what makes the
  Hindi content in this dataset legible to the most likely reader.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.config.settings import StorageConfig
from src.models.schema import LIST_COLUMNS
from src.models.tweet import CleanTweet
from src.utils.logging_config import get_logger, log_context

__all__ = ["CsvExportResult", "export_dataframe", "export_tweets"]

logger = get_logger(__name__)

#: Separator for flattened list columns.
LIST_SEPARATOR = "|"

#: Excel-compatible UTF-8. See module docstring.
CSV_ENCODING = "utf-8-sig"


@dataclass(slots=True)
class CsvExportResult:
    path: Path
    rows_written: int
    truncated: bool
    bytes_on_disk: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "rows_written": self.rows_written,
            "truncated": self.truncated,
            "mb_on_disk": round(self.bytes_on_disk / (1024 * 1024), 3),
        }


def _flatten_lists(frame: pd.DataFrame) -> pd.DataFrame:
    """Join list-valued columns into delimited strings.

    Operates on a shallow copy so the caller's frame — which downstream stages
    still need in list form — is untouched.
    """
    flattened = frame.copy(deep=False)
    for column in LIST_COLUMNS:
        if column not in flattened.columns:
            continue
        flattened[column] = flattened[column].map(
            lambda value: LIST_SEPARATOR.join(map(str, value))
            if isinstance(value, (list, tuple))
            else ("" if value is None else str(value))
        )
    return flattened


def export_dataframe(
    frame: pd.DataFrame,
    path: Path | str,
    *,
    max_rows: int = 200_000,
    columns: list[str] | None = None,
) -> CsvExportResult:
    """Write a DataFrame to CSV, truncating past ``max_rows``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    truncated = len(frame) > max_rows
    if truncated:
        logger.warning(
            "CSV export truncated to %d of %d rows; the Parquet dataset holds "
            "the complete data",
            max_rows,
            len(frame),
            **log_context(max_rows=max_rows, total_rows=len(frame)),
        )

    subset = frame.head(max_rows)
    if columns:
        subset = subset[[c for c in columns if c in subset.columns]]

    _flatten_lists(subset).to_csv(
        target,
        index=False,
        encoding=CSV_ENCODING,
        # ISO-8601 with offset keeps the timezone, which the default format drops.
        date_format="%Y-%m-%dT%H:%M:%S%z",
        lineterminator="\n",
    )

    size = target.stat().st_size
    logger.info(
        "exported %d rows to %s (%.2f MB)",
        len(subset),
        target,
        size / (1024 * 1024),
    )
    return CsvExportResult(
        path=target, rows_written=len(subset), truncated=truncated, bytes_on_disk=size
    )


def export_tweets(
    tweets: Iterable[CleanTweet],
    path: Path | str,
    *,
    config: StorageConfig | None = None,
) -> CsvExportResult:
    """Export cleaned tweets directly, without a Parquet round trip."""
    max_rows = config.csv_max_rows if config else 200_000
    frame = pd.DataFrame([tweet.to_dict() for tweet in tweets])
    return export_dataframe(frame, path, max_rows=max_rows)
