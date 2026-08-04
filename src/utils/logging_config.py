"""Logging setup.

Two sinks, deliberately different:

* **Console** — human-readable, coloured by level when attached to a TTY. This
  is what you watch during a 90-minute scrape.
* **Rotating JSON file** — one object per line, ready to ship to Loki/ELK
  without a parsing rule. Structured fields attached via ``extra={"context":
  {...}}`` are merged into the object rather than stringified into the message,
  which is what makes the logs queryable after the fact.

``configure_logging`` is idempotent: calling it twice does not duplicate
handlers, which matters because the CLI, the tests and the notebook all call it.
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from src.config.settings import LoggingConfig

__all__ = ["JsonFormatter", "configure_logging", "get_logger", "log_context"]

_CONFIGURED: bool = False

#: Attributes present on every LogRecord. Anything else the caller attached is
#: user context and gets promoted into the JSON payload.
_RESERVED: Final[frozenset[str]] = frozenset(
    {
        "args", "asctime", "created", "exc_info", "exc_text", "filename",
        "funcName", "levelname", "levelno", "lineno", "module", "msecs",
        "message", "msg", "name", "pathname", "process", "processName",
        "relativeCreated", "stack_info", "thread", "threadName", "taskName",
    }
)

_LEVEL_COLOURS: Final[dict[str, str]] = {
    "DEBUG": "\033[38;5;245m",
    "INFO": "\033[38;5;39m",
    "WARNING": "\033[38;5;214m",
    "ERROR": "\033[38;5;203m",
    "CRITICAL": "\033[1;38;5;196m",
}
_RESET: Final[str] = "\033[0m"


class JsonFormatter(logging.Formatter):
    """Render a record as a single-line JSON object."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "line": record.lineno,
            "thread": record.threadName,
        }

        context = getattr(record, "context", None)
        if isinstance(context, dict):
            payload["context"] = context

        # Promote ad-hoc `extra=` keys so callers can use either style.
        extras = {
            key: value
            for key, value in record.__dict__.items()
            if key not in _RESERVED and key != "context"
        }
        if extras:
            payload.setdefault("context", {}).update(extras)

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        if record.stack_info:
            payload["stack"] = self.formatStack(record.stack_info)

        return json.dumps(payload, ensure_ascii=False, default=str)


class ConsoleFormatter(logging.Formatter):
    """Compact human format, with ANSI colour only when the stream is a TTY."""

    def __init__(self, *, colour: bool) -> None:
        super().__init__(
            fmt="%(asctime)s %(levelname)-8s %(name)-28s %(message)s",
            datefmt="%H:%M:%S",
        )
        self._colour = colour

    def format(self, record: logging.LogRecord) -> str:
        rendered = super().format(record)
        if not self._colour:
            return rendered
        colour = _LEVEL_COLOURS.get(record.levelname, "")
        return f"{colour}{rendered}{_RESET}" if colour else rendered


def configure_logging(config: LoggingConfig, *, run_id: str | None = None) -> Path | None:
    """Install the console and file handlers on the root logger.

    Args:
        config: logging section of the application config.
        run_id: optional identifier appended to the log filenames so parallel
            runs never interleave into one file.

    Returns:
        Path of the plain-text log file, or ``None`` when file logging is off.
    """
    global _CONFIGURED

    root = logging.getLogger()
    if _CONFIGURED:
        return _existing_file_path(root)

    root.setLevel(logging.DEBUG)  # handlers do the real filtering
    for handler in list(root.handlers):
        root.removeHandler(handler)

    level = getattr(logging, config.level.upper(), logging.INFO)

    if config.console:
        stream = logging.StreamHandler(sys.stderr)
        stream.setLevel(level)
        stream.setFormatter(ConsoleFormatter(colour=sys.stderr.isatty()))
        root.addHandler(stream)

    text_path: Path | None = None
    log_dir = Path(config.dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    suffix = f".{run_id}" if run_id else ""

    text_path = log_dir / f"pipeline{suffix}.log"
    file_handler = logging.handlers.RotatingFileHandler(
        text_path, maxBytes=config.max_bytes, backupCount=config.backup_count, encoding="utf-8"
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(threadName)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    root.addHandler(file_handler)

    if config.json_file:
        json_handler = logging.handlers.RotatingFileHandler(
            log_dir / f"pipeline{suffix}.jsonl",
            maxBytes=config.max_bytes,
            backupCount=config.backup_count,
            encoding="utf-8",
        )
        json_handler.setLevel(logging.DEBUG)
        json_handler.setFormatter(JsonFormatter())
        root.addHandler(json_handler)

    # Selenium and urllib3 are extremely chatty at DEBUG and drown the signal.
    for noisy in ("selenium", "urllib3", "matplotlib", "PIL", "asyncio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _CONFIGURED = True
    return text_path


def _existing_file_path(root: logging.Logger) -> Path | None:
    for handler in root.handlers:
        if isinstance(handler, logging.handlers.RotatingFileHandler):
            path = Path(handler.baseFilename)
            if path.suffix == ".log":
                return path
    return None


def reset_logging() -> None:
    """Tear down handlers so a later ``configure_logging`` takes effect.

    Only used by tests; production processes configure once at start-up.
    """
    global _CONFIGURED
    root = logging.getLogger()
    for handler in list(root.handlers):
        handler.close()
        root.removeHandler(handler)
    _CONFIGURED = False


def get_logger(name: str) -> logging.Logger:
    """Module-level logger accessor.

    Thin wrapper so modules never import :mod:`logging` directly and the
    convention stays uniform across the codebase.
    """
    return logging.getLogger(name)


def log_context(**fields: Any) -> dict[str, Any]:
    """Build the ``extra`` mapping for a structured log call.

    ``logger.info("done", **log_context(count=42))`` reads better at the call
    site than the raw ``extra={"context": {...}}`` form and guarantees the key
    the JSON formatter expects.
    """
    return {"extra": {"context": fields}}
