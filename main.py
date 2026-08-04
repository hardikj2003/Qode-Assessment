#!/usr/bin/env python3
"""Command-line interface for the market intelligence pipeline.

Subcommands, each corresponding to a real workflow rather than an internal
stage boundary:

``collect``
    Scrape only. Slow, needs Chrome and ideally credentials. Writes the raw
    JSONL journal and a resumable checkpoint.

``analyze``
    Process, score and plot from data already on disk. Fast, offline, and the
    command to iterate with — reruns cost seconds, not an hour of scraping.

``run``
    Both, end to end.

``demo``
    The full pipeline over a generated fixture corpus. No browser, no network,
    no credentials. This is what produces the committed sample outputs and the
    fastest way for a reviewer to see the system work.

``inspect``
    Summarise the stored dataset without running anything.

Exit codes: ``0`` success, ``1`` partial (a stage failed but the run continued),
``2`` usage or configuration error, ``130`` interrupted. Distinct codes so a
scheduler can tell "produced degraded output" from "could not start".
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

EXIT_OK = 0
EXIT_PARTIAL = 1
EXIT_USAGE = 2
EXIT_INTERRUPTED = 130


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="market-intel",
        description="Collect and analyse Indian equity market chatter from Twitter/X.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  %(prog)s demo                          run everything on generated data\n"
            "  %(prog)s login                         log in to X by hand (one-time)\n"
            "  %(prog)s collect --target 2000         scrape 2,000 tweets\n"
            "  %(prog)s collect --target 20000 --headless\n"
            "  %(prog)s analyze                       re-analyse what is on disk\n"
            "  %(prog)s run --config prod.yaml        full pipeline, custom config\n"
            "  %(prog)s inspect                       summarise the stored dataset\n"
        ),
    )

    # Global options, available to every subcommand.
    parser.add_argument(
        "--config", type=Path, default=None, help="YAML file merged over the defaults"
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default=None,
        help="override the configured log level",
    )
    parser.add_argument(
        "--profile-memory",
        action="store_true",
        help="enable tracemalloc per stage (slower; for investigation)",
    )
    parser.add_argument("--run-id", default=None, help="identifier for logs and artefacts")

    subparsers = parser.add_subparsers(dest="command", required=True)

    collect = subparsers.add_parser("collect", help="scrape tweets only")
    _add_collection_flags(collect)

    analyze = subparsers.add_parser("analyze", help="process and analyse stored data")
    analyze.add_argument(
        "--from-journal",
        action="store_true",
        help="replay the raw JSONL journal instead of reading the Parquet dataset",
    )

    run = subparsers.add_parser("run", help="collect, then analyse")
    _add_collection_flags(run)

    demo = subparsers.add_parser("demo", help="run end to end on generated fixture data")
    demo.add_argument("--count", type=int, default=2500, help="fixture tweets to generate")
    demo.add_argument("--seed", type=int, default=42, help="RNG seed for reproducibility")

    login = subparsers.add_parser(
        "login", help="open a browser and log in to X by hand (one-time setup)"
    )
    login.add_argument(
        "--timeout", type=int, default=300, help="seconds to wait for you to finish"
    )

    subparsers.add_parser("inspect", help="summarise the stored dataset")

    return parser


def _add_collection_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--target", type=int, default=None, help="tweets to collect")
    parser.add_argument("--hours", type=int, default=None, help="lookback window in hours")
    parser.add_argument(
        "--queries", nargs="+", default=None, help="search queries, overriding the config"
    )
    parser.add_argument("--headless", action="store_true", help="run Chrome headless")
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="ignore any checkpoint and start a new collection",
    )
    parser.add_argument(
        "--max-runtime", type=int, default=None, help="hard stop for collection, in seconds"
    )


def _cli_overrides(args: argparse.Namespace) -> dict[str, Any]:
    """Translate CLI flags into a config override tree.

    Flags become configuration rather than being threaded through as
    parameters, which keeps a single source of truth: whatever is in the
    :class:`AppConfig` is what ran, and the execution report records it.
    """
    scraper: dict[str, Any] = {}
    if getattr(args, "target", None) is not None:
        scraper["target_tweets"] = args.target
    if getattr(args, "hours", None) is not None:
        scraper["lookback_hours"] = args.hours
    if getattr(args, "queries", None):
        scraper["queries"] = list(args.queries)
    if getattr(args, "headless", False):
        scraper["headless"] = True
    if getattr(args, "max_runtime", None) is not None:
        scraper["max_runtime_seconds"] = args.max_runtime

    overrides: dict[str, Any] = {}
    if scraper:
        overrides["scraper"] = scraper
    if args.log_level:
        overrides["logging"] = {"level": args.log_level}
    return overrides


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    # Imports live here so that `--help` is instant and does not pay for pandas,
    # sklearn and plotly — which together take several seconds to import.
    from dotenv import load_dotenv

    from src.config.settings import load_config
    from src.pipeline.orchestrator import Pipeline
    from src.utils.logging_config import configure_logging, get_logger

    load_dotenv()

    try:
        config = load_config(args.config, cli_overrides=_cli_overrides(args))
    except (FileNotFoundError, TypeError, ValueError) as error:
        print(f"configuration error: {error}", file=sys.stderr)
        return EXIT_USAGE

    run_id = args.run_id or datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    configure_logging(config.logging, run_id=run_id)
    logger = get_logger("main")

    pipeline = Pipeline(
        config,
        run_id=run_id,
        profile_memory=args.profile_memory,
        synthetic=args.command == "demo",
    )

    try:
        if args.command == "collect":
            _handle_collect(pipeline, args)
        elif args.command == "analyze":
            _handle_analyze(pipeline, args)
        elif args.command == "run":
            pipeline.run(collect=True, resume=not args.fresh)
        elif args.command == "demo":
            _handle_demo(pipeline, args)
        elif args.command == "login":
            return _handle_login(pipeline, args)
        elif args.command == "inspect":
            return _handle_inspect(pipeline)
    except KeyboardInterrupt:
        logger.warning("interrupted by user; checkpoint and partial data are preserved")
        pipeline.finalize()
        print(pipeline.report.render_summary())
        return EXIT_INTERRUPTED
    except Exception as error:  # noqa: BLE001 - top-level guard
        logger.critical("unhandled error: %s", error, exc_info=True)
        pipeline.finalize()
        return EXIT_PARTIAL

    print(pipeline.report.render_summary())
    return EXIT_OK if pipeline.report.succeeded else EXIT_PARTIAL


def _handle_collect(pipeline: Any, args: argparse.Namespace) -> None:
    """Scrape only, then finalise the report."""
    if args.fresh:
        from src.scraper.checkpoint import CheckpointStore

        CheckpointStore(pipeline.config.storage.checkpoint_dir).clear()
    tweets = pipeline.collect(resume=not args.fresh)
    pipeline.report.stage("collect").details.setdefault("tweets_collected", len(tweets))
    pipeline.finalize()


def _handle_analyze(pipeline: Any, args: argparse.Namespace) -> None:
    """Analyse stored data, from the journal or the Parquet dataset."""

    from src.utils.logging_config import get_logger

    logger = get_logger("main")

    if args.from_journal or not pipeline.repository.dataset_exists():
        # Replay the journal: re-cleans from source, which is what you want
        # after changing a cleaning rule.
        frame = pipeline.process(None)
    else:
        logger.info("loading the stored Parquet dataset")
        frame = pipeline.repository.load()
        pipeline.report.stage("process").status = "skipped"

    if frame is None or frame.empty:
        pipeline.report.warn("no data available to analyse")
        pipeline.finalize()
        return

    result = pipeline.analyze(frame)
    pipeline.visualize(result)
    pipeline.export(result)
    pipeline.finalize()


def _handle_demo(pipeline: Any, args: argparse.Namespace) -> None:
    """Run the full pipeline over a generated fixture corpus."""
    from scripts.generate_sample_data import generate

    print(
        "\n  NOTE: `demo` runs on GENERATED FIXTURE DATA, not real tweets.\n"
        "        Use `collect` or `run` for real collection.\n"
    )
    tweets = generate(args.count, seed=args.seed)
    pipeline.repository.append_raw(tweets)
    pipeline.report.stage("collect").status = "skipped"
    pipeline.report.stage("collect").details = {
        "source": "generated fixture data",
        "tweets": len(tweets),
        "seed": args.seed,
    }
    pipeline.run(collect=False, source=tweets)


def _handle_login(pipeline: Any, args: argparse.Namespace) -> int:
    """Open a browser and wait for the operator to log in by hand.

    Automated login is the least reliable part of the system — X interposes
    captchas and identity challenges that are designed to defeat scripts. Doing
    it once by hand writes the session into the persistent Chrome profile, and
    every later run reuses it.
    """
    from src.scraper.driver_factory import BrowserSession
    from src.scraper.session import Credentials, SessionManager

    config = pipeline.config
    print(
        "\n  A Chrome window will open on the X login page.\n"
        "  Log in there — take as long as you need, including any captcha or\n"
        "  2FA prompt. This window stays open until you finish.\n"
        f"  Waiting up to {args.timeout}s.\n"
    )

    with BrowserSession(config.scraper) as driver:
        session = SessionManager(
            driver,
            cookie_path=config.storage.checkpoint_dir / "cookies.json",
            element_timeout=config.scraper.element_timeout,
        )

        # If credentials happen to be configured, try them first — a successful
        # automated login saves the operator the manual step entirely.
        credentials = Credentials.from_env()
        if credentials is not None and session.ensure_session(credentials):
            print("  Logged in using the credentials in .env. Session saved.\n")
            return EXIT_OK

        last_reported = -10
        def report(elapsed: int) -> None:
            nonlocal last_reported
            if elapsed - last_reported >= 15:
                last_reported = elapsed
                print(f"  ... still waiting ({elapsed}s elapsed)", flush=True)

        if session.wait_for_manual_login(timeout_seconds=args.timeout, on_wait=report):
            print(
                "\n  Login detected and session saved.\n"
                "  You can now run: python main.py collect --target 2000\n"
            )
            return EXIT_OK

    print(
        "\n  No session was established before the timeout.\n"
        "  Re-run `python main.py login --timeout 600` if you need longer.\n",
        file=sys.stderr,
    )
    return EXIT_PARTIAL


def _handle_inspect(pipeline: Any) -> int:
    """Print a summary of the stored dataset."""
    repository = pipeline.repository
    if not repository.dataset_exists():
        print(f"no dataset found at {repository.dataset_path}", file=sys.stderr)
        return EXIT_USAGE

    from src.utils.memory import dataframe_memory_report

    frame = repository.load()
    memory = dataframe_memory_report(frame)

    print(f"\n  dataset : {repository.dataset_path}")
    print(f"  rows    : {len(frame):,}")
    print(f"  columns : {frame.shape[1]}")
    print(f"  memory  : {memory['total_mb']} MB ({memory['bytes_per_row']} bytes/row)")
    if "timestamp" in frame.columns and not frame.empty:
        print(
            f"  window  : {frame['timestamp'].min()} .. {frame['timestamp'].max()}"
        )
    if "username" in frame.columns:
        print(f"  authors : {frame['username'].nunique():,}")
    print("\n  largest columns (MB):")
    for name, size in memory["largest_columns"].items():
        print(f"    {name:<24}{size:>8}")
    print()
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
