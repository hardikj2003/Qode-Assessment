"""Storage: Arrow schema conformance, Parquet round-trip, CSV export, journal."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.schema import ARROW_SCHEMA, LIST_COLUMNS, PANDAS_DTYPES, estimate_row_bytes
from src.preprocessing.cleaner import TweetCleaner
from src.storage.csv_export import LIST_SEPARATOR, export_dataframe
from src.storage.parquet_store import ParquetWriter, read_dataset, tweets_to_table
from src.storage.repository import TweetRepository
from tests.conftest import REFERENCE_TIME, make_tweet


@pytest.fixture
def cleaned(config, raw_tweets):
    cleaner = TweetCleaner(config.preprocessing, reference_time=REFERENCE_TIME)
    return cleaner.clean_batch(raw_tweets)


class TestSchema:
    def test_table_conforms_to_the_declared_schema(self, cleaned):
        table = tweets_to_table(cleaned)
        assert table.schema.equals(ARROW_SCHEMA)
        assert table.num_rows == len(cleaned)

    def test_empty_input_yields_an_empty_typed_table(self):
        table = tweets_to_table([])
        assert table.num_rows == 0
        assert table.schema.equals(ARROW_SCHEMA)

    def test_low_cardinality_columns_are_dictionary_encoded(self):
        # The memory optimisation this schema depends on.
        for name in ("username", "lang", "source_query"):
            assert str(ARROW_SCHEMA.field(name).type).startswith("dictionary")

    def test_views_are_int64(self):
        # A viral post can exceed 2^31 views; int32 would silently overflow.
        assert str(ARROW_SCHEMA.field("views").type) == "int64"

    def test_row_size_estimate_is_plausible(self):
        assert 200 < estimate_row_bytes() < 2000


class TestParquetWriter:
    def test_writes_and_reports_stats(self, config, cleaned):
        with ParquetWriter(config.storage) as writer:
            writer.extend(cleaned)
        assert writer.stats.rows_written == len(cleaned)
        assert writer.stats.bytes_on_disk > 0
        assert writer.dataset_dir.exists()

    def test_partitioned_by_collection_date(self, config, cleaned):
        with ParquetWriter(config.storage) as writer:
            writer.extend(cleaned)
        partitions = [p.name for p in writer.dataset_dir.iterdir() if p.is_dir()]
        assert all(p.startswith("collection_date=") for p in partitions)

    def test_flush_is_automatic_at_the_batch_size(self, config, cleaned):
        writer = ParquetWriter(config.storage, batch_size=2)
        for tweet in cleaned:
            writer.add(tweet)
        # At least one automatic flush must already have happened.
        assert writer.stats.files_written >= len(cleaned) // 2
        writer.close()

    def test_context_manager_flushes_on_exception(self, config, cleaned):
        writer = ParquetWriter(config.storage)
        with pytest.raises(RuntimeError), writer:
            writer.extend(cleaned)
            raise RuntimeError("boom")
        # Losing buffered rows to an exception is the failure this prevents.
        assert writer.stats.rows_written == len(cleaned)

    def test_appends_rather_than_overwrites(self, config, cleaned):
        with ParquetWriter(config.storage) as writer:
            writer.extend(cleaned[:4])
            writer.flush()
            writer.extend(cleaned[4:])
        frame = read_dataset(writer.dataset_dir)
        assert len(frame) == len(cleaned)


class TestRoundTrip:
    def test_values_survive_the_round_trip(self, config, cleaned):
        repository = TweetRepository(config.storage, run_id="test")
        repository.write_clean(cleaned)
        frame = repository.load()

        assert len(frame) == len(cleaned)
        original = {t.tweet_id: t for t in cleaned}
        for _, row in frame.iterrows():
            source = original[row["tweet_id"]]
            assert row["username"] == source.username
            assert row["likes"] == source.likes
            assert row["content"] == source.content

    def test_dtypes_are_preserved(self, config, cleaned):
        repository = TweetRepository(config.storage, run_id="test")
        repository.write_clean(cleaned)
        frame = repository.load()
        for column, expected in PANDAS_DTYPES.items():
            if column in frame.columns:
                assert str(frame[column].dtype) == expected, column

    def test_unicode_survives(self, config):
        cleaner = TweetCleaner(config.preprocessing, reference_time=REFERENCE_TIME)
        tweet = cleaner.clean_one(
            make_tweet(content="निफ्टी में तेजी 🚀 #nifty50 above 24000")
        )
        repository = TweetRepository(config.storage, run_id="test")
        repository.write_clean([tweet])
        frame = repository.load()
        assert "तेजी" in frame.iloc[0]["content"]
        assert "🚀" in frame.iloc[0]["content"]

    def test_list_columns_round_trip_as_sequences(self, config, cleaned):
        repository = TweetRepository(config.storage, run_id="test")
        repository.write_clean(cleaned)
        frame = repository.load()
        for column in LIST_COLUMNS:
            assert isinstance(frame.iloc[0][column], (list, tuple, np.ndarray))

    def test_timestamps_keep_their_timezone(self, config, cleaned):
        repository = TweetRepository(config.storage, run_id="test")
        repository.write_clean(cleaned)
        frame = repository.load()
        assert frame["timestamp"].dt.tz is not None
        assert str(frame["timestamp_ist"].dt.tz) == "Asia/Kolkata"

    def test_column_projection_reads_only_what_is_asked_for(self, config, cleaned):
        repository = TweetRepository(config.storage, run_id="test")
        repository.write_clean(cleaned)
        frame = repository.load(columns=["tweet_id", "likes"])
        assert list(frame.columns) == ["tweet_id", "likes"]

    def test_streaming_yields_every_row(self, config, cleaned):
        repository = TweetRepository(config.storage, run_id="test")
        repository.write_clean(cleaned)
        total = sum(len(batch) for batch in repository.stream(batch_size=3))
        assert total == len(cleaned)


class TestRawJournal:
    def test_append_then_replay(self, config, raw_tweets):
        repository = TweetRepository(config.storage, run_id="journal")
        repository.append_raw(raw_tweets)
        replayed = list(repository.read_raw())

        assert len(replayed) == len(raw_tweets)
        assert replayed[0].tweet_id == raw_tweets[0].tweet_id
        assert replayed[0].timestamp == raw_tweets[0].timestamp
        assert replayed[0].engagement.likes == raw_tweets[0].engagement.likes

    def test_malformed_lines_are_skipped(self, config, raw_tweets):
        repository = TweetRepository(config.storage, run_id="journal")
        repository.append_raw(raw_tweets[:2])
        with repository.raw_journal_path.open("a", encoding="utf-8") as handle:
            handle.write("{ this is not valid json\n")
        repository.append_raw(raw_tweets[2:4])
        # The journal's purpose is surviving partial writes, so a bad line must
        # cost one record, not the file.
        assert len(list(repository.read_raw())) == 4

    def test_missing_journal_yields_nothing(self, config):
        repository = TweetRepository(config.storage, run_id="absent")
        assert list(repository.read_raw()) == []

    def test_synthetic_data_is_quarantined_from_real_data(self, config, raw_tweets):
        """Generated fixtures must never share a directory with real collection.

        Regression guard. An analysis that silently blends fabricated tweets
        with scraped ones produces numbers that look plausible and mean
        nothing, and after the fact nothing downstream can tell them apart.
        """
        real = TweetRepository(config.storage, run_id="real")
        fake = TweetRepository(config.storage, run_id="demo", synthetic=True)

        real.append_raw(raw_tweets[:3])
        fake.append_raw(raw_tweets)

        assert fake.raw_journal_path.parent.name == TweetRepository.SYNTHETIC_SUBDIR
        assert fake.raw_journal_path.parent != real.raw_journal_path.parent

        # The default replay sees only real data.
        assert len(list(real.read_all_raw())) == 3
        assert len(list(real.list_journals())) == 1

        # Synthetic data is reachable, but only on request.
        assert len(list(real.read_all_raw(include_synthetic=True))) == 3 + len(raw_tweets)

    def test_read_all_replays_every_real_journal(self, config, raw_tweets):
        # A fresh `analyze` run has a new run id, so reading only its own
        # journal would always find an empty file.
        TweetRepository(config.storage, run_id="run-a").append_raw(raw_tweets[:2])
        TweetRepository(config.storage, run_id="run-b").append_raw(raw_tweets[2:5])

        later = TweetRepository(config.storage, run_id="run-c")
        assert list(later.read_raw()) == []          # its own journal is empty
        assert len(list(later.read_all_raw())) == 5  # but the corpus is not


class TestCsvExport:
    def test_lists_are_flattened_with_the_separator(self, config, cleaned, tmp_path):
        frame = pd.DataFrame([t.to_dict() for t in cleaned])
        target = tmp_path / "out.csv"
        export_dataframe(frame, target)

        text = target.read_text(encoding="utf-8-sig")
        assert "['" not in text  # no Python reprs
        reread = pd.read_csv(target)
        multi = [v for v in reread["hashtags"].dropna() if LIST_SEPARATOR in str(v)]
        assert multi or reread["hashtags"].notna().any()

    def test_truncation_is_reported(self, config, cleaned, tmp_path):
        frame = pd.DataFrame([t.to_dict() for t in cleaned])
        result = export_dataframe(frame, tmp_path / "small.csv", max_rows=2)
        assert result.truncated is True
        assert result.rows_written == 2

    def test_written_with_a_bom_for_excel(self, config, cleaned, tmp_path):
        frame = pd.DataFrame([t.to_dict() for t in cleaned])
        target = tmp_path / "bom.csv"
        export_dataframe(frame, target)
        assert target.read_bytes().startswith(b"\xef\xbb\xbf")

    def test_source_frame_is_not_mutated(self, config, cleaned, tmp_path):
        frame = pd.DataFrame([t.to_dict() for t in cleaned])
        before = frame["hashtags"].iloc[0]
        export_dataframe(frame, tmp_path / "x.csv")
        assert frame["hashtags"].iloc[0] == before
