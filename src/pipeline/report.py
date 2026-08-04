"""Execution report.

Every run writes one JSON document describing what happened: stage timings,
metric counters, memory high-water marks, storage statistics and the signal
summary. It exists because "the pipeline ran" is not an answer — when the tweet
count is low or the signal looks wrong, the report is what distinguishes
"throttled at minute 40" from "the queries returned nothing" from "cleaning
dropped 80% as duplicates".

JSON rather than a log grep: the fields are stable and machine-readable, so a
run can be compared against the previous one automatically.
"""

from __future__ import annotations

import json
import platform
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.utils.logging_config import get_logger

__all__ = ["ExecutionReport", "StageOutcome"]

logger = get_logger(__name__)

REPORT_VERSION = "1.0"


@dataclass(slots=True)
class StageOutcome:
    """Result of one pipeline stage."""

    name: str
    status: str = "pending"          # pending | ok | skipped | failed
    seconds: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "status": self.status,
            "seconds": round(self.seconds, 3),
            "details": self.details,
        }
        if self.error:
            payload["error"] = self.error
        return payload


@dataclass(slots=True)
class ExecutionReport:
    """Accumulates everything worth knowing about a run."""

    run_id: str
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    finished_at: datetime | None = None
    command: str = ""
    stages: list[StageOutcome] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    timings: dict[str, Any] = field(default_factory=dict)
    memory: list[dict[str, Any]] = field(default_factory=list)
    config_summary: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def stage(self, name: str) -> StageOutcome:
        """Get or create a stage entry."""
        for existing in self.stages:
            if existing.name == name:
                return existing
        outcome = StageOutcome(name=name)
        self.stages.append(outcome)
        return outcome

    def warn(self, message: str) -> None:
        self.warnings.append(message)
        logger.warning(message)

    @property
    def duration_seconds(self) -> float:
        end = self.finished_at or datetime.now(UTC)
        return (end - self.started_at).total_seconds()

    @property
    def succeeded(self) -> bool:
        return all(stage.status in {"ok", "skipped"} for stage in self.stages)

    def as_dict(self) -> dict[str, Any]:
        return {
            "report_version": REPORT_VERSION,
            "run_id": self.run_id,
            "command": self.command,
            "started_at": self.started_at.isoformat(),
            "finished_at": (self.finished_at or datetime.now(UTC)).isoformat(),
            "duration_seconds": round(self.duration_seconds, 2),
            "status": "success" if self.succeeded else "partial",
            "environment": {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "processor": platform.machine(),
            },
            "config": self.config_summary,
            "stages": [stage.as_dict() for stage in self.stages],
            "metrics": self.metrics,
            "timings": self.timings,
            "memory": self.memory,
            "warnings": self.warnings,
        }

    def write(self, directory: Path | str, *, filename: str | None = None) -> Path:
        """Persist the report and log a one-line summary."""
        target_dir = Path(directory)
        target_dir.mkdir(parents=True, exist_ok=True)
        path = target_dir / (filename or f"run_{self.run_id}.json")
        path.write_text(
            json.dumps(self.as_dict(), indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        logger.info("execution report written to %s", path)
        return path

    def render_summary(self) -> str:
        """Human-readable summary for the end of a console run."""
        lines: list[str] = [
            "",
            "=" * 72,
            f"  RUN {self.run_id}  ·  {self.duration_seconds:.1f}s  ·  "
            f"{'SUCCESS' if self.succeeded else 'PARTIAL'}",
            "=" * 72,
        ]

        lines.append("")
        lines.append(f"  {'STAGE':<26}{'STATUS':<10}{'SECONDS':>10}")
        lines.append(f"  {'-' * 46}")
        for stage in self.stages:
            lines.append(f"  {stage.name:<26}{stage.status:<10}{stage.seconds:>10.2f}")

        counters = self.metrics.get("counters", {})
        if counters:
            lines.append("")
            lines.append("  METRICS")
            lines.append(f"  {'-' * 46}")
            for key, value in sorted(counters.items()):
                lines.append(f"  {key:<36}{value:>10,}")

        if self.memory:
            peak = max(self.memory, key=lambda entry: entry.get("rss_after_mb", 0))
            lines.append("")
            lines.append(
                f"  PEAK MEMORY  {peak.get('rss_after_mb', 0):.1f} MiB "
                f"(during {peak.get('label', '?')})"
            )

        if self.warnings:
            lines.append("")
            lines.append("  WARNINGS")
            lines.append(f"  {'-' * 46}")
            for warning in self.warnings:
                lines.append(f"  ! {warning}")

        lines.extend(["", "=" * 72, ""])
        return "\n".join(lines)
