#!/usr/bin/env python3
"""Benchmark storage codecs and pipeline throughput.

Produces the numbers quoted in the README, TECHNICAL_APPROACH.md and the
``parquet_store`` module docstring. Committing the script rather than only the
results means a reviewer can re-derive them, and a future change that regresses
throughput is one command away from being caught.

    python -m scripts.benchmark_storage --counts 2500 10000 25000
"""

from __future__ import annotations

import argparse
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.generate_sample_data import generate
from src.analysis.features import FeatureExtractor
from src.analysis.signals import aggregate_signals, compute_composite_signal
from src.analysis.vectorizers import TextVectorizer
from src.config.settings import load_config
from src.preprocessing.cleaner import TweetCleaner
from src.storage.parquet_store import tweets_to_table
from src.utils.memory import process_rss_mb

CODECS = ("none", "snappy", "gzip", "zstd")


def benchmark_codecs(table: pa.Table, workdir: Path) -> list[dict[str, float | str]]:
    """Write and read the same table under each codec."""
    rows: list[dict[str, float | str]] = []
    for codec in CODECS:
        path = workdir / f"bench_{codec}.parquet"

        start = time.perf_counter()
        pq.write_table(table, path, compression=codec)
        write_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        pq.read_table(path)
        read_ms = (time.perf_counter() - start) * 1000

        rows.append(
            {
                "codec": codec,
                "size_kb": round(path.stat().st_size / 1024, 1),
                "write_ms": round(write_ms, 1),
                "read_ms": round(read_ms, 1),
            }
        )
    return rows


def benchmark_throughput(counts: list[int]) -> list[dict[str, float | int]]:
    """Time each analysis stage at increasing corpus sizes."""
    config = load_config()
    now = datetime.now(UTC)
    rows: list[dict[str, float | int]] = []

    for count in counts:
        raws = generate(count, seed=1, now=now)

        start = time.perf_counter()
        cleaner = TweetCleaner(config.preprocessing, reference_time=now)
        cleaned = cleaner.clean_batch(raws)
        clean_s = time.perf_counter() - start

        frame = pd.DataFrame([tweet.to_dict() for tweet in cleaned])

        start = time.perf_counter()
        features = FeatureExtractor(config.analysis).transform(frame, reference_time=now)
        feature_s = time.perf_counter() - start

        start = time.perf_counter()
        signal = compute_composite_signal(features, config.analysis.signal.weights)
        aggregate_signals(frame, features, signal, config.analysis.signal)
        signal_s = time.perf_counter() - start

        start = time.perf_counter()
        TextVectorizer(config.analysis).fit_transform(frame["content_clean"].tolist())
        vector_s = time.perf_counter() - start

        total = clean_s + feature_s + signal_s + vector_s
        rows.append(
            {
                "raw": count,
                "clean": len(cleaned),
                "clean_s": round(clean_s, 2),
                "features_s": round(feature_s, 2),
                "signals_s": round(signal_s, 2),
                "vectorize_s": round(vector_s, 2),
                "rss_mb": round(process_rss_mb()),
                "us_per_tweet": round(total / count * 1e6),
            }
        )
    return rows


def _print_table(rows: list[dict], title: str) -> None:
    if not rows:
        return
    print(f"\n{title}")
    headers = list(rows[0])
    widths = [
        max(len(str(header)), max(len(str(row[header])) for row in rows))
        for header in headers
    ]
    print("  ".join(h.ljust(w) for h, w in zip(headers, widths, strict=True)))
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print("  ".join(str(row[h]).ljust(w) for h, w in zip(headers, widths, strict=True)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--counts", type=int, nargs="+", default=[2500, 10000, 25000])
    parser.add_argument("--workdir", type=Path, default=Path("output/benchmarks"))
    args = parser.parse_args()
    args.workdir.mkdir(parents=True, exist_ok=True)

    config = load_config()
    cleaner = TweetCleaner(config.preprocessing, reference_time=datetime.now(UTC))
    sample = cleaner.clean_batch(generate(2500, seed=42))
    table = tweets_to_table(sample)

    _print_table(
        benchmark_codecs(table, args.workdir),
        f"Parquet codecs ({table.num_rows} rows, {table.num_columns} columns)",
    )
    _print_table(benchmark_throughput(args.counts), "Pipeline throughput by corpus size")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
