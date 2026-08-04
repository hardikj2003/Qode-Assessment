"""Configuration loading, sampling utilities and the end-to-end pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config.settings import AppConfig, load_config
from src.visualization.sampling import (
    bin_histogram,
    downsample_frame,
    lttb_downsample,
    reservoir_sample,
    top_n_with_other,
)


class TestConfigLoading:
    def test_defaults_load(self):
        config = load_config()
        assert isinstance(config, AppConfig)
        assert config.scraper.target_tweets >= 2000
        assert config.scraper.lookback_hours == 24

    def test_immutable(self):
        config = load_config()
        with pytest.raises(AttributeError):
            config.scraper.target_tweets = 99  # type: ignore[misc]

    def test_sequences_become_tuples(self):
        config = load_config()
        assert isinstance(config.scraper.queries, tuple)
        assert isinstance(config.analysis.tfidf.ngram_range, tuple)

    def test_environment_override(self):
        config = load_config(environ={"MI__SCRAPER__TARGET_TWEETS": "20000"})
        assert config.scraper.target_tweets == 20000

    def test_environment_booleans_are_coerced(self):
        config = load_config(environ={"MI__SCRAPER__HEADLESS": "true"})
        assert config.scraper.headless is True

    def test_nested_environment_override(self):
        config = load_config(environ={"MI__ANALYSIS__SIGNAL__AGGREGATION_FREQ": "1h"})
        assert config.analysis.signal.aggregation_freq == "1h"

    def test_cli_overrides_win_over_environment(self):
        config = load_config(
            environ={"MI__SCRAPER__TARGET_TWEETS": "5000"},
            cli_overrides={"scraper": {"target_tweets": 9000}},
        )
        assert config.scraper.target_tweets == 9000

    def test_unknown_key_fails_loudly(self):
        # Silently ignoring a typo is how a config change appears to do nothing.
        with pytest.raises(TypeError, match="unknown configuration key"):
            load_config(cli_overrides={"scraper": {"targit_tweets": 100}})

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            load_config("does/not/exist.yaml")

    def test_signal_weights_validated_at_load(self):
        with pytest.raises(ValueError, match="sum to 1"):
            load_config(
                cli_overrides={"analysis": {"signal": {"weights": {"sentiment": 0.9}}}}
            )

    def test_scaling_to_20k_is_configuration_only(self):
        # The scalability claim in the README, asserted.
        config = load_config(
            environ={
                "MI__SCRAPER__TARGET_TWEETS": "20000",
                "MI__SCRAPER__MAX_RUNTIME_SECONDS": "21600",
            }
        )
        assert config.scraper.target_tweets == 20000
        assert config.scraper.max_runtime_seconds == 21600

    def test_storage_paths_derive_from_root(self):
        config = load_config(environ={"MI__STORAGE__ROOT": "/tmp/mi"})
        assert str(config.storage.raw_dir) == "/tmp/mi/raw"
        assert str(config.storage.processed_dir) == "/tmp/mi/processed"


class TestSampling:
    def test_reservoir_sample_size_and_membership(self):
        sample = reservoir_sample(range(10_000), 100, rng=__import__("random").Random(1))
        assert len(sample) == 100
        assert all(0 <= value < 10_000 for value in sample)

    def test_reservoir_returns_everything_when_stream_is_small(self):
        assert sorted(reservoir_sample(range(5), 100)) == [0, 1, 2, 3, 4]

    def test_reservoir_is_approximately_uniform(self):
        import random as rnd

        counts = np.zeros(100)
        for seed in range(300):
            for value in reservoir_sample(range(100), 10, rng=rnd.Random(seed)):
                counts[value] += 1
        # Each item should appear ~10% of the time; allow a generous band.
        assert counts.min() > 300 * 0.10 * 0.4

    def test_zero_size(self):
        assert reservoir_sample(range(10), 0) == []

    def test_histogram_output_shape(self):
        counts, centres = bin_histogram(np.random.default_rng(1).normal(size=1000), bins=20)
        assert len(counts) == len(centres) == 20
        assert counts.sum() == 1000

    def test_histogram_ignores_nan(self):
        counts, _ = bin_histogram(np.array([1.0, np.nan, 2.0]), bins=4)
        assert counts.sum() == 2

    def test_histogram_of_empty_input(self):
        counts, centres = bin_histogram(np.array([]), bins=10)
        assert counts.sum() == 0 and len(centres) == 10

    def test_lttb_preserves_endpoints_and_reduces_size(self):
        x = np.arange(1000, dtype=float)
        y = np.sin(x / 40)
        sx, sy = lttb_downsample(x, y, target=50)
        assert len(sx) == 50
        assert sx[0] == x[0] and sx[-1] == x[-1]
        assert sy[0] == y[0] and sy[-1] == y[-1]

    def test_lttb_keeps_a_spike(self):
        x = np.arange(500, dtype=float)
        y = np.zeros(500)
        y[250] = 100.0  # the one feature a reader cares about
        _, sy = lttb_downsample(x, y, target=50)
        assert sy.max() == 100.0

    def test_lttb_passes_through_small_series(self):
        x = np.arange(10, dtype=float)
        sx, _ = lttb_downsample(x, x, target=50)
        assert len(sx) == 10

    def test_downsample_frame_caps_rows(self):
        frame = pd.DataFrame({"a": range(1000)})
        assert len(downsample_frame(frame, max_rows=100)) == 100

    def test_downsample_frame_is_a_noop_when_small(self):
        frame = pd.DataFrame({"a": range(10)})
        assert len(downsample_frame(frame, max_rows=100)) == 10

    def test_top_n_folds_the_tail(self):
        counts = pd.Series({f"tag{i}": 100 - i for i in range(50)})
        folded = top_n_with_other(counts, n=10)
        assert len(folded) == 11
        assert "Other" in folded.index
        assert folded.sum() == counts.sum()

    def test_top_n_passes_through_short_input(self):
        counts = pd.Series({"a": 3, "b": 1})
        assert len(top_n_with_other(counts, n=10)) == 2


@pytest.mark.integration
class TestPipelineEndToEnd:
    def test_runs_from_raw_tweets_to_artifacts(self, pipeline, raw_tweets):
        result = pipeline.run(collect=False, source=raw_tweets)

        assert result.frame is not None and not result.frame.empty
        assert result.features is not None
        assert result.signal is not None
        assert len(result.signal) == len(result.frame)

        report = pipeline.report
        assert report.stage("process").status == "ok"
        assert report.stage("features").status == "ok"
        assert report.stage("signals").status == "ok"
        assert pipeline.repository.dataset_exists()

    def test_report_is_written_and_serialisable(self, config, raw_tweets):
        import json

        from src.pipeline.orchestrator import Pipeline
        from tests.conftest import REFERENCE_TIME

        pipeline = Pipeline(config, run_id="report-run", reference_time=REFERENCE_TIME)
        pipeline.run(collect=False, source=raw_tweets)
        path = config.pipeline.report_dir / "run_report-run.json"

        assert path.exists()
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["run_id"] == "report-run"
        assert payload["status"] in {"success", "partial"}
        assert "metrics" in payload and "timings" in payload

    def test_a_failing_stage_does_not_abort_the_run(self, config, raw_tweets, monkeypatch):
        from src.pipeline import orchestrator
        from src.pipeline.orchestrator import Pipeline

        def explode(*args, **kwargs):
            raise RuntimeError("simulated chart failure")

        monkeypatch.setattr(orchestrator, "ChartBuilder", explode)

        from tests.conftest import REFERENCE_TIME

        pipeline = Pipeline(config, run_id="degraded", reference_time=REFERENCE_TIME)
        result = pipeline.run(collect=False, source=raw_tweets)

        # The data stages still produced output; only visualisation failed.
        assert result.frame is not None and not result.frame.empty
        assert pipeline.report.stage("visualize").status == "failed"
        assert pipeline.report.succeeded is False

    def test_analysis_is_reproducible_across_runs(self, config, raw_tweets):
        from src.analysis.features import FeatureExtractor
        from src.analysis.signals import compute_composite_signal
        from src.preprocessing.cleaner import TweetCleaner
        from tests.conftest import REFERENCE_TIME

        def score() -> pd.Series:
            cleaner = TweetCleaner(config.preprocessing, reference_time=REFERENCE_TIME)
            frame = pd.DataFrame([t.to_dict() for t in cleaner.clean_batch(raw_tweets)])
            features = FeatureExtractor(config.analysis).transform(
                frame, reference_time=REFERENCE_TIME
            )
            return compute_composite_signal(features, config.analysis.signal.weights)

        pd.testing.assert_series_equal(score(), score())
