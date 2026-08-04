"""Chart generation.

Every chart follows the same discipline:

* **Aggregate before plotting.** No figure ever receives the raw corpus; each
  builder reduces to bins, top-N categories or a downsampled series first, so
  figure size is bounded by the chart's resolution, not the dataset's size.
* **Colour never carries meaning alone.** Legends and direct labels accompany
  every encoding, so the charts survive greyscale printing and colour-vision
  deficiency.
* **Recessive chrome.** Gridlines and axes sit behind the data in a muted tone;
  the data is the only thing with contrast.

Plotly produces the interactive HTML (hover is genuinely useful for exploring
which hour a spike belongs to); Matplotlib produces static PNGs for the README
and any print context. Both read the same :class:`~src.visualization.theme.Palette`.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.config.settings import VisualizationConfig
from src.utils.logging_config import get_logger, log_context
from src.utils.timing import timer
from src.visualization.sampling import (
    bin_histogram,
    downsample_frame,
    resample_series,
    top_n_with_other,
)
from src.visualization.theme import (
    BAND_ALPHA,
    Palette,
    apply_matplotlib_theme,
    get_palette,
    plotly_layout,
)

__all__ = ["ChartBuilder", "ChartArtifacts"]

logger = get_logger(__name__)

#: Hover template fragments reused across charts.
_HOVER_COUNT = "<b>%{x}</b><br>%{y:,} tweets<extra></extra>"


@dataclass(slots=True)
class ChartArtifacts:
    """Paths of everything written by a chart run."""

    html: list[Path] = field(default_factory=list)
    png: list[Path] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "html": [str(p) for p in self.html],
            "png": [str(p) for p in self.png],
            "count": len(self.html) + len(self.png),
        }


class ChartBuilder:
    """Builds the project's standard chart set from a cleaned tweet frame."""

    def __init__(self, config: VisualizationConfig) -> None:
        self._config = config
        self._palette: Palette = get_palette(config.theme)
        self._output = Path(config.output_dir)
        self._output.mkdir(parents=True, exist_ok=True)
        self.artifacts = ChartArtifacts()
        apply_matplotlib_theme(self._palette)

    # -- public API ---------------------------------------------------------- #
    def build_all(
        self,
        frame: pd.DataFrame,
        features: pd.DataFrame,
        signal: pd.Series,
        aggregated: pd.DataFrame,
    ) -> ChartArtifacts:
        """Generate the full chart set, tolerating individual failures.

        One chart failing (an empty column, a degenerate distribution) must not
        cost the other five — a partially rendered report is far more useful
        than an exception.
        """
        builders = (
            ("tweet_frequency", lambda: self.tweet_frequency(frame)),
            ("hashtag_frequency", lambda: self.hashtag_frequency(frame)),
            ("top_users", lambda: self.top_users(frame)),
            ("sentiment_distribution", lambda: self.sentiment_distribution(features)),
            ("signal_distribution", lambda: self.signal_distribution(signal)),
            ("hourly_activity", lambda: self.hourly_activity(frame)),
            ("signal_timeline", lambda: self.signal_timeline(aggregated)),
            ("engagement_vs_sentiment", lambda: self.engagement_vs_sentiment(features)),
        )

        with timer("visualization.build_all", context={"charts": len(builders)}):
            for name, builder in builders:
                try:
                    builder()
                except Exception as error:  # noqa: BLE001 - one chart must not sink the set
                    logger.error(
                        "chart %r failed: %s", name, error,
                        exc_info=True,
                        **log_context(chart=name, error_type=type(error).__name__),
                    )

        logger.info(
            "generated %d chart files in %s",
            self.artifacts.as_dict()["count"],
            self._output,
            **log_context(**self.artifacts.as_dict()),
        )
        return self.artifacts

    # -- individual charts --------------------------------------------------- #
    def tweet_frequency(self, frame: pd.DataFrame) -> go.Figure:
        """Tweet volume over time.

        Pre-aggregated into fixed bins, so the figure holds ~96 points for a
        24-hour window regardless of corpus size.
        """
        binned = resample_series(frame, freq=self._config.time_bin)
        if binned.empty:
            raise ValueError("no data to plot")

        ist = binned["timestamp"].dt.tz_convert("Asia/Kolkata")
        palette = self._palette

        figure = go.Figure()
        figure.add_trace(
            go.Scatter(
                x=ist,
                y=binned["count"],
                mode="lines",
                name="Tweets",
                line={"color": palette.series[0], "width": 2, "shape": "spline", "smoothing": 0.4},
                fill="tozeroy",
                fillcolor=_alpha(palette.series[0], 0.14),
                hovertemplate="<b>%{x|%d %b %H:%M} IST</b><br>%{y:,} tweets<extra></extra>",
            )
        )
        peak = binned.loc[binned["count"].idxmax()]
        # Direct label on the peak: the single most useful annotation on this
        # chart, and it removes any need to read a value off the axis.
        figure.add_annotation(
            x=peak["timestamp"].tz_convert("Asia/Kolkata"),
            y=peak["count"],
            text=f"peak {int(peak['count']):,}",
            showarrow=True,
            arrowhead=0,
            arrowcolor=palette.ink_muted,
            ax=0,
            ay=-28,
            font={"color": palette.ink_secondary, "size": 11},
        )
        figure.update_layout(
            **plotly_layout(
                palette,
                f"Tweet volume ({self._config.time_bin} bins, IST)",
                showlegend=False,
            )
        )
        figure.update_yaxes(title_text="tweets")
        return self._save(figure, "tweet_frequency")

    def hashtag_frequency(self, frame: pd.DataFrame) -> go.Figure:
        """Most frequent hashtags.

        Counting is done with a ``Counter`` over the list column rather than
        ``explode().value_counts()``: explode materialises one row per tag,
        which on a large corpus is several times the memory of the frame it
        came from.
        """
        counter: Counter[str] = Counter()
        for tags in frame.get("hashtags", pd.Series(dtype=object)):
            if isinstance(tags, (list, tuple, np.ndarray)):
                counter.update(str(tag) for tag in tags)

        if not counter:
            raise ValueError("no hashtags present")

        counts = top_n_with_other(
            pd.Series(counter).sort_values(ascending=False), n=self._config.top_n
        ).sort_values()
        return self._horizontal_bar(
            counts,
            title=f"Top {self._config.top_n} hashtags",
            name="hashtag_frequency",
            prefix="#",
        )

    def top_users(self, frame: pd.DataFrame) -> go.Figure:
        """Most prolific accounts.

        Deliberately labelled "most prolific", not "most influential": volume
        is what this measures, and the feature layer treats high volume as a
        credibility *penalty*. Presenting it as influence would contradict how
        the signal actually weights these accounts.
        """
        counts = frame["username"].value_counts()
        if counts.empty:
            raise ValueError("no users present")
        top = counts.nlargest(self._config.top_n).sort_values()
        return self._horizontal_bar(
            top,
            title=f"Top {self._config.top_n} accounts by post volume",
            name="top_users",
            prefix="@",
        )

    def sentiment_distribution(self, features: pd.DataFrame) -> go.Figure:
        """Distribution of directional sentiment.

        Bars are coloured on the diverging scale by their own sign, so the
        bearish and bullish halves are distinguishable without reading the
        axis — and the neutral centre is grey, which is the honest colour for
        "no directional content".
        """
        counts, centres = bin_histogram(
            features["sentiment_polarity"], bins=self._config.histogram_bins, value_range=(-1, 1)
        )
        palette = self._palette
        colours = [
            palette.bearish if c < -0.05 else palette.bullish if c > 0.05 else palette.neutral
            for c in centres
        ]

        figure = go.Figure(
            go.Bar(
                x=centres,
                y=counts,
                marker={"color": colours, "line": {"width": 0}},
                hovertemplate="polarity %{x:.2f}<br>%{y:,} tweets<extra></extra>",
                showlegend=False,
            )
        )
        # Legend proxies: identity must not rest on colour alone.
        for label, colour in (
            ("bearish", palette.bearish),
            ("neutral", palette.neutral),
            ("bullish", palette.bullish),
        ):
            figure.add_trace(
                go.Bar(x=[None], y=[None], name=label, marker={"color": colour}, showlegend=True)
            )

        figure.update_layout(
            **plotly_layout(palette, "Sentiment polarity distribution", bargap=0.04)
        )
        figure.update_xaxes(title_text="bearish  ←  polarity  →  bullish", range=[-1.05, 1.05])
        figure.update_yaxes(title_text="tweets")
        return self._save(figure, "sentiment_distribution")

    def signal_distribution(self, signal: pd.Series) -> go.Figure:
        """Distribution of the per-tweet composite signal."""
        counts, centres = bin_histogram(
            signal, bins=self._config.histogram_bins, value_range=(-1, 1)
        )
        palette = self._palette
        colours = [
            palette.bearish if c < -0.05 else palette.bullish if c > 0.05 else palette.neutral
            for c in centres
        ]

        figure = go.Figure(
            go.Bar(
                x=centres,
                y=counts,
                marker={"color": colours, "line": {"width": 0}},
                hovertemplate="signal %{x:.2f}<br>%{y:,} tweets<extra></extra>",
                showlegend=False,
            )
        )
        mean = float(np.nanmean(signal.to_numpy(dtype=np.float64))) if len(signal) else 0.0
        figure.add_vline(
            x=mean,
            line={"color": palette.ink_secondary, "width": 2, "dash": "dot"},
            annotation_text=f"mean {mean:+.3f}",
            annotation_position="top right",
            annotation_font={"color": palette.ink_secondary, "size": 11},
        )
        figure.update_layout(
            **plotly_layout(palette, "Composite trading signal distribution", bargap=0.04)
        )
        figure.update_xaxes(title_text="bearish  ←  composite signal  →  bullish")
        figure.update_yaxes(title_text="tweets")
        return self._save(figure, "signal_distribution")

    def hourly_activity(self, frame: pd.DataFrame) -> go.Figure:
        """Posting activity by IST hour, with the trading session marked.

        The session band is the point of the chart: it shows at a glance how
        much of the corpus is live market commentary versus overnight noise,
        which is what justifies the market-hours weighting in the feature set.
        """
        ist = pd.to_datetime(frame["timestamp_ist"], utc=False)
        hours = pd.Series(ist).dt.hour.value_counts().reindex(range(24), fill_value=0).sort_index()

        palette = self._palette
        in_session = [(9 <= h <= 15) for h in hours.index]
        colours = [palette.series[0] if s else palette.ink_muted for s in in_session]

        figure = go.Figure(
            go.Bar(
                x=[f"{h:02d}" for h in hours.index],
                y=hours.to_numpy(),
                marker={"color": colours, "line": {"width": 0}},
                hovertemplate="<b>%{x}:00 IST</b><br>%{y:,} tweets<extra></extra>",
                showlegend=False,
            )
        )
        for label, colour in (
            ("market hours (09:15-15:30)", palette.series[0]),
            ("outside session", palette.ink_muted),
        ):
            figure.add_trace(
                go.Bar(x=[None], y=[None], name=label, marker={"color": colour}, showlegend=True)
            )

        figure.update_layout(
            **plotly_layout(palette, "Posting activity by hour (IST)", bargap=0.25)
        )
        figure.update_xaxes(title_text="hour (IST)")
        figure.update_yaxes(title_text="tweets")
        return self._save(figure, "hourly_activity")

    def signal_timeline(self, aggregated: pd.DataFrame) -> go.Figure:
        """Aggregated signal over time with its confidence band.

        The band is the honest part of this chart. A reader can see directly
        where the interval straddles zero — which is precisely where the
        pipeline declines to call a direction.
        """
        if aggregated.empty:
            raise ValueError("no aggregated signal to plot")

        palette = self._palette
        usable = aggregated.dropna(subset=["composite_signal"])
        x = pd.to_datetime(usable["bucket_start_ist"])

        figure = go.Figure()
        band = usable.dropna(subset=["ci_lower", "ci_upper"])
        if not band.empty:
            band_x = pd.to_datetime(band["bucket_start_ist"])
            figure.add_trace(
                go.Scatter(
                    x=pd.concat([band_x, band_x[::-1]]),
                    y=pd.concat([band["ci_upper"], band["ci_lower"][::-1]]),
                    fill="toself",
                    fillcolor=_alpha(palette.series[0], BAND_ALPHA[palette.mode]),
                    line={"width": 0},
                    name="95% CI",
                    hoverinfo="skip",
                )
            )

        figure.add_trace(
            go.Scatter(
                x=x,
                y=usable["composite_signal"],
                mode="lines",
                name="composite signal",
                line={"color": palette.series[0], "width": 2},
                customdata=np.stack(
                    [usable["tweet_count"], usable["direction"].astype(str)], axis=-1
                ),
                hovertemplate=(
                    "<b>%{x|%d %b %H:%M} IST</b><br>signal %{y:+.3f}"
                    "<br>%{customdata[0]:,} tweets · %{customdata[1]}<extra></extra>"
                ),
            )
        )
        figure.add_hline(y=0, line={"color": palette.axis, "width": 1})

        # Mark only the buckets the pipeline is willing to call directional.
        directional = usable[usable["direction"] != "neutral"]
        if not directional.empty:
            figure.add_trace(
                go.Scatter(
                    x=pd.to_datetime(directional["bucket_start_ist"]),
                    y=directional["composite_signal"],
                    mode="markers",
                    name="directional bucket",
                    marker={
                        "size": 9,
                        "color": [
                            palette.bullish if d == "bullish" else palette.bearish
                            for d in directional["direction"]
                        ],
                        # 2px surface ring keeps overlapping markers separable.
                        "line": {"width": 2, "color": palette.surface},
                    },
                    hovertemplate="<b>%{x|%H:%M} IST</b><br>signal %{y:+.3f}<extra></extra>",
                )
            )

        figure.update_layout(**plotly_layout(palette, "Aggregated signal with 95% CI"))
        figure.update_yaxes(title_text="composite signal")
        return self._save(figure, "signal_timeline")

    def engagement_vs_sentiment(self, features: pd.DataFrame) -> go.Figure:
        """Scatter of engagement against sentiment.

        The one chart where individual points matter, so it is the one chart
        that samples rather than aggregates — capped at
        ``max_points_scatter``.
        """
        sampled = downsample_frame(features, max_rows=self._config.max_points_scatter)
        palette = self._palette

        figure = go.Figure(
            go.Scattergl(  # WebGL: renders thousands of markers without stalling
                x=sampled["sentiment_polarity"],
                y=sampled["engagement_score"],
                mode="markers",
                marker={
                    "size": 6,
                    "color": sampled["sentiment_polarity"],
                    "colorscale": [
                        [0.0, palette.bearish],
                        [0.5, palette.neutral],
                        [1.0, palette.bullish],
                    ],
                    "cmin": -1,
                    "cmax": 1,
                    "opacity": 0.55,
                    "line": {"width": 0},
                },
                hovertemplate="polarity %{x:.2f}<br>engagement %{y:.2f}<extra></extra>",
                showlegend=False,
            )
        )
        note = (
            f"sampled {len(sampled):,} of {len(features):,} tweets"
            if len(sampled) < len(features)
            else f"all {len(features):,} tweets"
        )
        figure.update_layout(
            **plotly_layout(palette, "Engagement vs sentiment", hovermode="closest")
        )
        figure.add_annotation(
            x=1, y=1.06, xref="paper", yref="paper", xanchor="right",
            text=note, showarrow=False,
            font={"color": palette.ink_muted, "size": 11},
        )
        figure.update_xaxes(title_text="sentiment polarity", range=[-1.05, 1.05])
        figure.update_yaxes(title_text="engagement score")
        return self._save(figure, "engagement_vs_sentiment")

    # -- helpers ------------------------------------------------------------- #
    def _horizontal_bar(
        self, counts: pd.Series, *, title: str, name: str, prefix: str = ""
    ) -> go.Figure:
        """Shared builder for the two ranked-category charts.

        Horizontal because the labels are words: rotated vertical tick labels
        are unreadable, and a horizontal bar chart gives every label a full
        line of its own.
        """
        palette = self._palette
        labels = [f"{prefix}{index}" for index in counts.index]

        figure = go.Figure(
            go.Bar(
                x=counts.to_numpy(),
                y=labels,
                orientation="h",
                marker={"color": palette.series[0], "line": {"width": 0}},
                # Direct value labels: removes any need to trace back to the axis.
                text=[f"{int(v):,}" for v in counts.to_numpy()],
                textposition="outside",
                textfont={"color": palette.ink_secondary, "size": 11},
                hovertemplate="<b>%{y}</b><br>%{x:,} tweets<extra></extra>",
                showlegend=False,
            )
        )
        figure.update_layout(
            **plotly_layout(palette, title, bargap=0.28),
            height=max(360, 26 * len(counts) + 130),
        )
        figure.update_xaxes(title_text="tweets", showgrid=True)
        figure.update_yaxes(showgrid=False, ticklabelposition="outside")
        return self._save(figure, name)

    def _save(self, figure: go.Figure, name: str) -> go.Figure:
        """Write a figure to disk in the configured formats."""
        if self._config.export_html:
            path = self._output / f"{name}.html"
            figure.write_html(
                path,
                include_plotlyjs="cdn",
                full_html=True,
                config={"displaylogo": False, "responsive": True},
            )
            self.artifacts.html.append(path)

        if self._config.export_png:
            path = self._output / f"{name}.png"
            try:
                figure.write_image(path, width=1100, height=620, scale=2)
                self.artifacts.png.append(path)
            except Exception as error:  # noqa: BLE001 - kaleido is optional
                logger.warning(
                    "PNG export needs the `kaleido` package: %s", error,
                    **log_context(chart=name),
                )
        return figure


def _alpha(hex_colour: str, alpha: float) -> str:
    """Convert ``#rrggbb`` to an ``rgba()`` string at the given alpha."""
    value = hex_colour.lstrip("#")
    red, green, blue = (int(value[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({red},{green},{blue},{alpha})"
