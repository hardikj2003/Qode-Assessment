"""Pipeline orchestration.

Wires the stages together and owns the cross-cutting concerns none of them
should know about: timing, memory sampling, error containment and reporting.

**Stage isolation.** Each stage runs inside :meth:`_run_stage`, which records
timing and memory, catches failures, and — unless ``fail_fast`` is set — lets
the run continue in a degraded state. That is the right default for a data
pipeline: a chart that fails to render should not discard 2,000 successfully
collected and stored tweets.

**Separable entry points.** ``collect`` (browser, slow, network-bound) and
``analyze`` (CPU-bound, offline) are independent commands over the same stored
data. That split is what makes it possible to iterate on the analysis a dozen
times without re-scraping, and it is why the raw JSONL journal exists.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

import pandas as pd

from src.analysis.features import FeatureExtractor
from src.analysis.signals import aggregate_signals, compute_composite_signal, summarize
from src.analysis.vectorizers import TextVectorizer
from src.config.settings import AppConfig
from src.models.tweet import CleanTweet, RawTweet
from src.pipeline.report import ExecutionReport
from src.preprocessing.cleaner import TweetCleaner
from src.storage.repository import TweetRepository
from src.utils.logging_config import get_logger, log_context
from src.utils.memory import dataframe_memory_report, memory_profile
from src.utils.metrics import DEFAULT_METRICS, MetricsRegistry
from src.utils.timing import DEFAULT_REGISTRY, TimingRegistry, timer
from src.visualization.plots import ChartBuilder

__all__ = ["Pipeline", "PipelineResult"]

logger = get_logger(__name__)

T = TypeVar("T")


class StageFailureError(RuntimeError):
    """Raised by :meth:`Pipeline._run_stage` when ``fail_fast`` is enabled."""


@dataclass(slots=True)
class PipelineResult:
    """Everything a completed run produced."""

    report: ExecutionReport
    frame: pd.DataFrame | None = None
    features: pd.DataFrame | None = None
    signal: pd.Series | None = None
    aggregated: pd.DataFrame | None = None
    summary: dict[str, Any] | None = None

    @property
    def tweet_count(self) -> int:
        return 0 if self.frame is None else len(self.frame)


class Pipeline:
    """Runs collection, processing, analysis and visualisation."""

    def __init__(
        self,
        config: AppConfig,
        *,
        run_id: str | None = None,
        metrics: MetricsRegistry | None = None,
        timings: TimingRegistry | None = None,
        profile_memory: bool = False,
        reference_time: datetime | None = None,
        synthetic: bool = False,
    ) -> None:
        self._config = config
        self._run_id = run_id or datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        # Pinned once per run and shared by the cleaner (window and future
        # checks) and the feature extractor (recency decay). Without a single
        # fixed "now", two stages of the same run can disagree about how old a
        # tweet is, and a replay over stored data is not reproducible.
        self._reference_time = reference_time or datetime.now(UTC)
        self._metrics = metrics or DEFAULT_METRICS
        self._timings = timings or DEFAULT_REGISTRY
        self._profile_memory = profile_memory
        self._repository = TweetRepository(
            config.storage, run_id=self._run_id, synthetic=synthetic
        )
        self.report = ExecutionReport(run_id=self._run_id)
        self.report.config_summary = self._summarize_config()

    @property
    def repository(self) -> TweetRepository:
        return self._repository

    @property
    def config(self) -> AppConfig:
        return self._config

    @property
    def reference_time(self) -> datetime:
        return self._reference_time

    @property
    def run_id(self) -> str:
        return self._run_id

    # -- stage plumbing ------------------------------------------------------ #
    def _run_stage(self, name: str, action: Callable[[], T]) -> T | None:
        """Execute one stage with timing, memory sampling and error containment."""
        stage = self.report.stage(name)
        logger.info("── stage: %s", name)

        try:
            with (
                memory_profile(name, detailed=self._profile_memory) as snapshot,
                timer(f"pipeline.{name}", registry=self._timings) as watch,
            ):
                result = action()
            stage.status = "ok"
            stage.seconds = watch.elapsed
            self.report.memory.append(snapshot.as_dict())
            return result
        except Exception as error:  # noqa: BLE001 - containment is the point
            stage.status = "failed"
            stage.error = f"{type(error).__name__}: {error}"
            logger.error(
                "stage %s failed: %s", name, error, exc_info=True,
                **log_context(stage=name, error_type=type(error).__name__),
            )
            if self._config.pipeline.fail_fast:
                raise StageFailureError(f"stage {name} failed") from error
            return None

    def _summarize_config(self) -> dict[str, Any]:
        scraper = self._config.scraper
        analysis = self._config.analysis
        return {
            "target_tweets": scraper.target_tweets,
            "lookback_hours": scraper.lookback_hours,
            "queries": list(scraper.queries),
            "headless": scraper.headless,
            "compression": self._config.storage.compression,
            "signal_weights": analysis.signal.weights.as_dict(),
            "aggregation_freq": analysis.signal.aggregation_freq,
            "near_duplicate_threshold": self._config.preprocessing.near_duplicate_threshold,
        }

    # -- stages -------------------------------------------------------------- #
    def collect(self, *, resume: bool = True) -> list[RawTweet]:
        """Scrape tweets into the raw journal.

        Imported lazily: Selenium and a Chrome binary are only needed for this
        stage, and ``analyze`` must run on a machine that has neither.
        """

        def action() -> list[RawTweet]:
            from src.scraper.collector import TweetCollector
            from src.scraper.driver_factory import BrowserSession
            from src.scraper.session import Credentials, SessionManager

            scraper_config = self._config.scraper
            collected: list[RawTweet] = []

            with BrowserSession(scraper_config) as driver:
                session = SessionManager(
                    driver,
                    cookie_path=self._config.storage.checkpoint_dir / "cookies.json",
                    element_timeout=scraper_config.element_timeout,
                )
                authenticated = session.ensure_session(Credentials.from_env())
                if not authenticated:
                    self.report.warn(
                        "running without an authenticated session; X restricts "
                        "logged-out search heavily and yield will be far below target"
                    )

                collector = TweetCollector(
                    driver,
                    scraper_config,
                    checkpoint_dir=self._config.storage.checkpoint_dir,
                    metrics=self._metrics,
                    run_id=self._run_id,
                )

                # Journal in batches so a crash costs at most one batch, not
                # the whole run.
                batch: list[RawTweet] = []
                for tweet in collector.iter_tweets(resume=resume):
                    collected.append(tweet)
                    batch.append(tweet)
                    if len(batch) >= scraper_config.checkpoint_every:
                        self._repository.append_raw(batch)
                        batch.clear()
                if batch:
                    self._repository.append_raw(batch)

                if authenticated:
                    session.save_cookies()

            stage = self.report.stage("collect")
            stage.details = {
                "tweets_collected": len(collected),
                "target": scraper_config.target_tweets,
                "authenticated": authenticated,
                "rate_limiter": collector.rate_limiter.stats.as_dict(),
            }
            if len(collected) < scraper_config.target_tweets:
                self.report.warn(
                    f"collected {len(collected)} of {scraper_config.target_tweets} target tweets"
                )
            return collected

        return self._run_stage("collect", action) or []

    def process(self, raws: Iterable[RawTweet] | None = None) -> pd.DataFrame:
        """Clean, deduplicate and store; returns the cleaned frame."""

        def action() -> pd.DataFrame:
            source = raws if raws is not None else self._repository.read_all_raw()
            cleaner = TweetCleaner(
                self._config.preprocessing,
                metrics=self._metrics,
                reference_time=self._reference_time,
            )

            cleaned: list[CleanTweet] = []
            with self._repository.writer() as writer:
                for tweet in cleaner.clean_stream(source):
                    cleaned.append(tweet)
                    writer.add(tweet)
            cleaner.finalize()

            frame = pd.DataFrame([tweet.to_dict() for tweet in cleaned])

            stage = self.report.stage("process")
            stage.details = {
                "cleaning": cleaner.stats.as_dict(),
                "deduplication": cleaner.deduplicator.stats.as_dict(),
                "storage": writer.stats.as_dict(),
                "memory": dataframe_memory_report(frame) if not frame.empty else {},
            }
            if frame.empty:
                self.report.warn("cleaning produced no rows")
            return frame

        frame = self._run_stage("process", action)
        return frame if frame is not None else pd.DataFrame()

    def analyze(self, frame: pd.DataFrame) -> PipelineResult:
        """Extract features, build signals and vectorise text."""
        result = PipelineResult(report=self.report, frame=frame)
        if frame.empty:
            self.report.warn("nothing to analyse")
            return result

        reference = self._reference_time

        def features_action() -> pd.DataFrame:
            extractor = FeatureExtractor(self._config.analysis, metrics=self._metrics)
            features = extractor.transform(frame, reference_time=reference)
            self.report.stage("features").details = {
                **extractor.stats.as_dict(),
                "memory": dataframe_memory_report(features),
            }
            return features

        features = self._run_stage("features", features_action)
        if features is None:
            return result
        result.features = features

        def signal_action() -> tuple[pd.Series, pd.DataFrame, dict[str, Any]]:
            signal_config = self._config.analysis.signal
            signal = compute_composite_signal(features, signal_config.weights)
            aggregated = aggregate_signals(frame, features, signal, signal_config)
            summary = summarize(signal, aggregated, features)
            self.report.stage("signals").details = summary

            if not aggregated.empty:
                self._repository.write_signals(
                    aggregated, Path(self._config.pipeline.output_dir) / "signals.parquet"
                )
            return signal, aggregated, summary

        signals = self._run_stage("signals", signal_action)
        if signals is not None:
            result.signal, result.aggregated, result.summary = signals

        def vectorize_action() -> dict[str, Any]:
            vectorizer = TextVectorizer(self._config.analysis)
            artifacts = vectorizer.fit_transform(frame["content_clean"].astype(str).tolist())
            details = artifacts.as_dict()

            if result.features is not None:
                table = vectorizer.term_polarity_table(
                    artifacts.tfidf_matrix,
                    result.features["sentiment_polarity"].to_numpy(),
                )
                path = Path(self._config.pipeline.output_dir) / "term_polarity.csv"
                path.parent.mkdir(parents=True, exist_ok=True)
                table.to_csv(path, index=False, encoding="utf-8-sig")
                details["term_polarity_path"] = str(path)

            self.report.stage("vectorize").details = details
            return details

        self._run_stage("vectorize", vectorize_action)
        return result

    def visualize(self, result: PipelineResult) -> None:
        """Render the chart set."""
        # Bound to locals so the None-checks actually narrow inside the closure;
        # a checker cannot prove `result.frame` is still non-None when the
        # nested function eventually runs.
        frame, features, signal = result.frame, result.features, result.signal
        if frame is None or features is None or signal is None:
            self.report.stage("visualize").status = "skipped"
            return
        aggregated = result.aggregated if result.aggregated is not None else pd.DataFrame()

        def action() -> dict[str, Any]:
            builder = ChartBuilder(self._config.visualization)
            artifacts = builder.build_all(frame, features, signal, aggregated)
            details = artifacts.as_dict()
            self.report.stage("visualize").details = details
            return details

        self._run_stage("visualize", action)

    def export(self, result: PipelineResult) -> None:
        """Write the CSV view of the cleaned dataset."""
        frame = result.frame
        if frame is None or frame.empty or not self._config.storage.write_csv:
            self.report.stage("export").status = "skipped"
            return

        def action() -> dict[str, Any]:
            path = Path(self._config.pipeline.output_dir) / "tweets.csv"
            export = self._repository.export_csv(frame, path)
            self.report.stage("export").details = export.as_dict()
            return export.as_dict()

        self._run_stage("export", action)

    # -- entry points -------------------------------------------------------- #
    def run(
        self,
        *,
        collect: bool = True,
        resume: bool = True,
        source: Iterable[RawTweet] | None = None,
    ) -> PipelineResult:
        """Run the full pipeline end to end.

        Args:
            collect: scrape first. When ``False``, the raw journal is replayed,
                which is the fast path for iterating on analysis.
            resume: continue a previous collection from its checkpoint.
            source: explicit raw tweets, bypassing both scrape and journal.
                Used by tests and by the sample-data path.
        """
        self.report.command = "run" if collect else "analyze"
        logger.info(
            "starting pipeline run %s (collect=%s)", self._run_id, collect,
            **log_context(run_id=self._run_id, collect=collect),
        )

        raws: Iterable[RawTweet] | None = source
        if collect and source is None:
            raws = self.collect(resume=resume)

        frame = self.process(raws)
        if frame is None:
            frame = pd.DataFrame()

        result = self.analyze(frame)
        self.visualize(result)
        self.export(result)
        self.finalize()
        return result

    def finalize(self) -> ExecutionReport:
        """Close the report: attach metrics, timings and write it to disk."""
        self.report.finished_at = datetime.now(UTC)
        self.report.metrics = self._metrics.snapshot().as_dict()
        self.report.timings = self._timings.snapshot()
        self.report.write(self._config.pipeline.report_dir)
        return self.report
