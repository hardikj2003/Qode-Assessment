"""Memory-efficient plotting primitives.

Plotting a large dataset naively is a memory problem twice over: the figure
object holds every point, and the serialised HTML embeds every point again.
100,000 markers in a Plotly figure is roughly 40 MB of JSON that no browser
renders usefully — and the result is a solid block of colour that conveys less
than 2,000 well-chosen points would.

Three techniques, applied by chart type:

**Pre-aggregation** (:func:`bin_histogram`, :func:`resample_series`) — reduce to
bins *before* the plotting library sees the data. A 60-bin histogram of ten
million values is 60 numbers. This is the preferred approach and is used
wherever the chart is a distribution or a time series, because it is lossless
with respect to what the chart actually shows.

**Reservoir sampling** (:func:`reservoir_sample`) — for scatter plots, where
individual points matter. Algorithm R gives a uniform sample in one pass with
O(k) memory and no prior knowledge of the stream length, which is what makes it
usable on a stream.

**LTTB downsampling** (:func:`lttb_downsample`) — for line charts.
Largest-Triangle-Three-Buckets preserves visual shape (peaks, troughs,
inflections) far better than uniform decimation, which drops exactly the spikes
a reader is looking for.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Iterator
from typing import Any, cast

import numpy as np
import pandas as pd

from src.utils.logging_config import get_logger

__all__ = [
    "bin_histogram",
    "downsample_frame",
    "lttb_downsample",
    "reservoir_sample",
    "resample_series",
    "top_n_with_other",
]

logger = get_logger(__name__)


def reservoir_sample[T](
    stream: Iterable[T], size: int, *, rng: random.Random | None = None
) -> list[T]:
    """Uniform sample of ``size`` items from a stream of unknown length.

    Vitter's Algorithm R. Each item ends up in the reservoir with probability
    ``size/n`` regardless of ``n``, using one pass and O(size) memory. The
    naive alternative — materialise the stream, then ``random.sample`` — needs
    O(n) memory, which defeats the purpose on a dataset too large to hold.
    """
    if size <= 0:
        return []
    generator = rng or random.Random()
    reservoir: list[T] = []

    for index, item in enumerate(stream):
        if index < size:
            reservoir.append(item)
        else:
            # Replace with probability size/(index+1), which keeps the sample
            # uniform over everything seen so far.
            position = generator.randint(0, index)
            if position < size:
                reservoir[position] = item
    return reservoir


def bin_histogram(
    values: np.ndarray | pd.Series, *, bins: int = 60, value_range: tuple[float, float] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Histogram counts and bin centres, computed without holding the plot data.

    ``np.histogram`` is O(n) time and O(bins) output, so the figure's size is
    fixed no matter how much data went in. Returning centres rather than edges
    because every downstream chart wants to place a bar at the centre.
    """
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return np.zeros(bins, dtype=np.int64), np.zeros(bins, dtype=np.float64)

    counts, edges = np.histogram(array, bins=bins, range=value_range)
    centres = (edges[:-1] + edges[1:]) / 2.0
    return counts, centres


def resample_series(
    frame: pd.DataFrame,
    *,
    time_column: str = "timestamp",
    freq: str = "15min",
    aggregations: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Aggregate a tweet frame into fixed time bins.

    This is the memory-efficient path for every time-series chart: the plotted
    object has one row per bin, so a 24-hour window at 15-minute resolution is
    96 rows whether it summarises 2,000 tweets or 2,000,000.
    """
    if frame.empty:
        return pd.DataFrame()

    working = frame[[time_column, *(aggregations or {}).keys()]].copy()
    working[time_column] = pd.to_datetime(working[time_column], utc=True)
    working = working.set_index(time_column)

    grouped = working.resample(freq)
    if aggregations:
        # pandas-stubs types `agg` more narrowly than pandas accepts; a
        # column -> function-name mapping is valid at runtime.
        result = grouped.agg(cast(Any, aggregations))
    else:
        result = grouped.size().to_frame("count")
    return result.reset_index()


def lttb_downsample(
    x: np.ndarray, y: np.ndarray, *, target: int = 2000
) -> tuple[np.ndarray, np.ndarray]:
    """Largest-Triangle-Three-Buckets downsampling.

    Splits the series into ``target`` buckets and keeps, from each, the point
    forming the largest triangle with the previously kept point and the next
    bucket's average. That criterion is a proxy for "visually significant", so
    peaks and sharp transitions survive where uniform decimation would drop
    them.

    O(n) time, O(target) output. First and last points are always retained so
    the series keeps its true extent.
    """
    x_array = np.asarray(x, dtype=np.float64)
    y_array = np.asarray(y, dtype=np.float64)
    count = x_array.size

    if target >= count or target < 3:
        return x_array, y_array

    sampled_x = np.empty(target, dtype=np.float64)
    sampled_y = np.empty(target, dtype=np.float64)
    sampled_x[0], sampled_y[0] = x_array[0], y_array[0]
    sampled_x[-1], sampled_y[-1] = x_array[-1], y_array[-1]

    # Interior buckets; the endpoints are fixed so target-2 buckets remain.
    bucket_size = (count - 2) / (target - 2)
    previous_index = 0

    for bucket in range(target - 2):
        # Average of the *next* bucket forms the triangle's third vertex.
        next_start = int(np.floor((bucket + 1) * bucket_size)) + 1
        next_end = min(int(np.floor((bucket + 2) * bucket_size)) + 1, count)
        if next_start >= next_end:
            next_start, next_end = next_end - 1, next_end
        avg_x = float(np.mean(x_array[next_start:next_end]))
        avg_y = float(np.mean(y_array[next_start:next_end]))

        start = int(np.floor(bucket * bucket_size)) + 1
        end = min(int(np.floor((bucket + 1) * bucket_size)) + 1, count - 1)
        if start >= end:
            start, end = end - 1, end

        # Triangle area via the cross product; the constant 0.5 is irrelevant
        # to the argmax, so it is omitted.
        areas = np.abs(
            (x_array[previous_index] - avg_x) * (y_array[start:end] - y_array[previous_index])
            - (x_array[previous_index] - x_array[start:end]) * (avg_y - y_array[previous_index])
        )
        chosen = start + int(np.argmax(areas))
        sampled_x[bucket + 1] = x_array[chosen]
        sampled_y[bucket + 1] = y_array[chosen]
        previous_index = chosen

    return sampled_x, sampled_y


def downsample_frame(
    frame: pd.DataFrame, *, max_rows: int, rng: np.random.Generator | None = None
) -> pd.DataFrame:
    """Uniformly subsample a frame above ``max_rows``.

    Used for scatter plots where per-point identity matters. Logged when it
    fires, because a chart built on a sample should say so.
    """
    if len(frame) <= max_rows:
        return frame
    generator = rng or np.random.default_rng(42)
    indices = generator.choice(len(frame), size=max_rows, replace=False)
    logger.info(
        "downsampled %d rows to %d for plotting", len(frame), max_rows
    )
    return frame.iloc[np.sort(indices)]


def top_n_with_other(
    counts: pd.Series, *, n: int = 20, other_label: str = "Other"
) -> pd.Series:
    """Keep the top ``n`` categories and fold the rest into one bucket.

    Categorical palettes have a fixed number of slots; generating new hues past
    the last one is what turns a readable chart into confetti. Folding the tail
    also stops a 4,000-category axis from being drawn at all.
    """
    if len(counts) <= n:
        return counts
    top = counts.nlargest(n)
    remainder = int(counts.sum() - top.sum())
    if remainder > 0:
        top = pd.concat([top, pd.Series({other_label: remainder}, dtype=top.dtype)])
    return top


def stream_value_counts(
    batches: Iterator[pd.DataFrame], column: str, *, limit: int = 50
) -> pd.Series:
    """Count values across a stream of batches without concatenating them.

    The point of the lazy storage path: frequency charts over an arbitrarily
    large dataset need memory proportional to the *vocabulary*, not the corpus.
    """
    totals: pd.Series = pd.Series(dtype="int64")
    for batch in batches:
        if column not in batch.columns:
            continue
        counts = batch[column].value_counts()
        totals = totals.add(counts, fill_value=0)
    return totals.astype("int64").nlargest(limit)
