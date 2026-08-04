"""Crash-safe checkpointing so a scrape can resume where it stopped.

A 2,000-tweet collection runs for tens of minutes and a 20,000-tweet one for
hours. Losing that to a Chrome crash, a rate-limit block or Ctrl-C is
unacceptable, so the collector persists two things:

**Progress state** — per-query cursors and counters, written as JSON.

**Seen tweet IDs** — an append-only newline file. Append-only is the right
shape here: writes are O(1) and never rewrite the whole set, and a partially
written final line is detected and discarded on load, so a crash mid-write
costs at most one ID.

Both writes are atomic via write-to-temp-then-``os.replace``, which is atomic
on POSIX and on Windows for same-volume renames. Without that, a crash during
the write leaves a truncated JSON file and the next run starts from zero — the
exact failure the checkpoint exists to prevent.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.utils.logging_config import get_logger, log_context

__all__ = ["CheckpointStore", "ScrapeCheckpoint"]

logger = get_logger(__name__)

_STATE_FILENAME = "scrape_state.json"
_SEEN_FILENAME = "seen_ids.txt"
_CHECKPOINT_VERSION = 1


@dataclass(slots=True)
class ScrapeCheckpoint:
    """Resumable progress for one collection run."""

    run_id: str
    started_at: datetime
    updated_at: datetime
    target_tweets: int
    tweets_collected: int = 0
    #: Per-query counters, so a resumed run rotates away from queries that are
    #: already exhausted instead of re-scrolling them from the top.
    query_yield: dict[str, int] = field(default_factory=dict)
    #: Oldest tweet timestamp reached per query — the practical "cursor".
    query_oldest_seen: dict[str, str] = field(default_factory=dict)
    exhausted_queries: list[str] = field(default_factory=list)
    version: int = _CHECKPOINT_VERSION

    def as_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "run_id": self.run_id,
            "started_at": self.started_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "target_tweets": self.target_tweets,
            "tweets_collected": self.tweets_collected,
            "query_yield": self.query_yield,
            "query_oldest_seen": self.query_oldest_seen,
            "exhausted_queries": self.exhausted_queries,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ScrapeCheckpoint:
        version = int(payload.get("version", 0))
        if version != _CHECKPOINT_VERSION:
            raise ValueError(
                f"checkpoint schema version {version} is not supported "
                f"(expected {_CHECKPOINT_VERSION})"
            )
        return cls(
            run_id=payload["run_id"],
            started_at=datetime.fromisoformat(payload["started_at"]),
            updated_at=datetime.fromisoformat(payload["updated_at"]),
            target_tweets=int(payload["target_tweets"]),
            tweets_collected=int(payload.get("tweets_collected", 0)),
            query_yield=dict(payload.get("query_yield", {})),
            query_oldest_seen=dict(payload.get("query_oldest_seen", {})),
            exhausted_queries=list(payload.get("exhausted_queries", [])),
            version=version,
        )

    @property
    def is_complete(self) -> bool:
        return self.tweets_collected >= self.target_tweets


def _atomic_write(path: Path, payload: str) -> None:
    """Write ``payload`` to ``path`` atomically.

    The temp file is created in the destination directory so ``os.replace``
    stays within one filesystem, which is what makes the rename atomic.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    # `delete=False` is deliberate: the file must outlive the handle so it
    # can be atomically renamed into place below.
    handle = tempfile.NamedTemporaryFile(  # noqa: SIM115
        mode="w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp"
    )
    try:
        with handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        Path(handle.name).replace(path)
    except BaseException:
        Path(handle.name).unlink(missing_ok=True)
        raise


class CheckpointStore:
    """Durable store for scrape progress and the seen-ID set.

    The in-memory seen set is a plain :class:`set` of strings. At 20,000 tweets
    that is roughly 2 MB — trivial — and gives O(1) membership tests, which is
    what the harvest loop needs on every single article. A Bloom filter would
    cut memory by ~10x but introduce false positives, i.e. silently dropped
    tweets; the tradeoff only becomes worth making past ~10^7 IDs, and the
    ``estimated_memory_bytes`` property exists so that decision can be made
    with a number rather than a guess.
    """

    def __init__(self, directory: Path | str) -> None:
        self._dir = Path(directory)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._state_path = self._dir / _STATE_FILENAME
        self._seen_path = self._dir / _SEEN_FILENAME
        self._seen: set[str] = set()
        self._pending: list[str] = []

    # -- seen IDs ----------------------------------------------------------- #
    def load_seen(self) -> set[str]:
        """Load previously seen tweet IDs.

        A truncated final line (crash mid-append) is dropped rather than
        treated as corruption: IDs are fixed-shape numeric strings, so a
        partial line is detectable and losing one ID is harmless.
        """
        if not self._seen_path.exists():
            return self._seen

        malformed = 0
        with self._seen_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                candidate = line.strip()
                if not candidate:
                    continue
                if not candidate.isdigit():
                    malformed += 1
                    continue
                self._seen.add(candidate)

        logger.info(
            "loaded %d seen tweet ids (%d malformed lines skipped)",
            len(self._seen),
            malformed,
            **log_context(seen_count=len(self._seen), malformed=malformed),
        )
        return self._seen

    def has_seen(self, tweet_id: str) -> bool:
        return tweet_id in self._seen

    def mark_seen(self, tweet_id: str) -> bool:
        """Record an ID. Returns ``False`` if it was already known.

        The return value lets the caller do membership test and insert in one
        operation, which is the hot path during harvesting.
        """
        if tweet_id in self._seen:
            return False
        self._seen.add(tweet_id)
        self._pending.append(tweet_id)
        return True

    def flush_seen(self) -> int:
        """Append buffered IDs to disk.

        Buffered rather than written per ID: one ``write`` per checkpoint
        interval instead of per tweet turns thousands of syscalls into tens.
        """
        if not self._pending:
            return 0
        count = len(self._pending)
        with self._seen_path.open("a", encoding="utf-8") as handle:
            handle.write("\n".join(self._pending) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self._pending.clear()
        logger.debug("flushed %d seen ids", count)
        return count

    @property
    def seen_ids(self) -> set[str]:
        """The live seen set.

        Returned by reference on purpose: the collector passes it to the
        harvester for per-scroll filtering, and copying a 20k-element set on
        every scroll would be pure waste. Mutate it only through
        :meth:`mark_seen`, which keeps the disk buffer in step.
        """
        return self._seen

    @property
    def seen_count(self) -> int:
        return len(self._seen)

    @property
    def estimated_memory_bytes(self) -> int:
        """Approximate footprint of the seen set.

        CPython's set is ~60% loaded at steady state and each 19-char ID string
        costs ~68 bytes plus an 8-byte slot pointer.
        """
        return int(len(self._seen) * (68 + 8) / 0.6)

    # -- progress state ----------------------------------------------------- #
    def save(self, checkpoint: ScrapeCheckpoint) -> None:
        """Persist progress and flush pending IDs together.

        Order matters: IDs are flushed *before* the state file. If the process
        dies between the two, the next run sees extra seen IDs with an older
        counter — it re-collects nothing and merely under-reports progress. The
        reverse order would let a resumed run believe it had already seen IDs
        that were never written, permanently losing those tweets.
        """
        self.flush_seen()
        checkpoint.updated_at = datetime.now(UTC)
        _atomic_write(self._state_path, json.dumps(checkpoint.as_dict(), indent=2))
        logger.debug(
            "checkpoint saved at %d/%d tweets",
            checkpoint.tweets_collected,
            checkpoint.target_tweets,
        )

    def load(self) -> ScrapeCheckpoint | None:
        """Load the last checkpoint, or ``None`` when there is nothing to resume."""
        if not self._state_path.exists():
            return None
        try:
            payload = json.loads(self._state_path.read_text(encoding="utf-8"))
            checkpoint = ScrapeCheckpoint.from_dict(payload)
        except (OSError, json.JSONDecodeError, KeyError, ValueError) as error:
            logger.warning(
                "checkpoint unreadable (%s); starting a fresh run", error,
                **log_context(error=str(error)),
            )
            return None

        logger.info(
            "resuming run %s: %d/%d tweets already collected",
            checkpoint.run_id,
            checkpoint.tweets_collected,
            checkpoint.target_tweets,
            **log_context(
                run_id=checkpoint.run_id,
                tweets_collected=checkpoint.tweets_collected,
                target=checkpoint.target_tweets,
            ),
        )
        return checkpoint

    def clear(self) -> None:
        """Delete all checkpoint state. Used by ``--fresh``."""
        self._state_path.unlink(missing_ok=True)
        self._seen_path.unlink(missing_ok=True)
        self._seen.clear()
        self._pending.clear()
        logger.info("checkpoint state cleared")
