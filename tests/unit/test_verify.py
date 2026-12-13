"""Unit tests for ``pipeline.verify`` — the prediction feedback loop.

A fixture dataset in ``mongomock`` stands in for the live database: the tests
never read the local/Atlas Mongo the stages run against.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import mongomock
import pytest

from pipeline import verify

NOW = datetime(2026, 1, 2, 0, 0, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# Fixture data
# ---------------------------------------------------------------------------


def _prediction(
    city="Madrid",
    source=None,
    horizon=1,
    predicted=11.0,
    lower=None,
    upper=None,
    predicted_rain=0.0,
    **extra,
):
    document = {
        "_id": f"{city}_{int((source or NOW).timestamp())}_{horizon}h",
        "city": city,
        "source_timestamp": source or NOW - timedelta(hours=2),
        "prediction_timestamp": NOW - timedelta(hours=2),
        "predicted_temperature": predicted,
        "predicted_rain": predicted_rain,
        "horizon_hours": horizon,
        "temp_lower": lower,
        "temp_upper": upper,
        "interval_level": 0.9 if lower is not None and upper is not None else None,
        "temp_model_name": "temp_prediction_1h_LinearRegression",
        "temp_model_version": "20251201_000000",
    }
    document.update(extra)
    return document


def _observation(city="Madrid", timestamp=None, temperature=10.0, shape="current", source=None):
    timestamp = timestamp or NOW - timedelta(hours=1)
    if shape == "top_level":
        document = {"city": city, "timestamp": timestamp, "temperature": temperature}
    else:
        document = {
            "city": city,
            "timestamp": timestamp,
            "payload": {"current": {"temperature_2m": temperature}},
        }
    if source is not None:
        document["source"] = source
    return document


def _database(predictions, observations):
    db = mongomock.MongoClient().weather_db
    if predictions:
        db.weather_predictions.insert_many(predictions)
    if observations:
        db.raw_weather.insert_many(observations)
    return db


def _per_document_batch(collection, batch, now):
    """``verify._upsert_batch`` for mongomock, whose bulk_write is unusable."""
    inserted = 0
    updated = 0
    for document in batch:
        result = collection.update_one(
            {"_id": document["_id"]}, verify._error_update(document, now), upsert=True
        )
        inserted += 0 if result.upserted_id is None else 1
        updated += result.modified_count
    return inserted, updated


@pytest.fixture
def mock_bulk(monkeypatch):
    monkeypatch.setattr(verify, "_upsert_batch", _per_document_batch)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


class TestScoring:
    def test_error_sign_is_prediction_minus_observation(self):
        source = NOW - timedelta(hours=2)
        predictions = [
            _prediction(source=source, horizon=1, predicted=11.0),
            _prediction(source=source, horizon=2, predicted=10.0),
        ]
        observations = [
            _observation(timestamp=source + timedelta(hours=1), temperature=10.0),
            _observation(timestamp=source + timedelta(hours=2), temperature=12.0),
        ]
        documents, stats = verify.score_predictions(
            predictions, verify.build_observation_index(observations), now=NOW
        )

        by_horizon = {document["horizon_hours"]: document for document in documents}
        assert by_horizon[1]["error"] == pytest.approx(1.0)
        assert by_horizon[2]["error"] == pytest.approx(-2.0)
        assert by_horizon[1]["observation_source"] == "live"
        assert by_horizon[2]["observation_source"] == "live"
        assert stats["scored"] == 2

    @pytest.mark.parametrize("provenance", sorted(verify.BACKFILL_SOURCES))
    def test_backfilled_target_hour_is_excluded_not_scored(self, provenance):
        source = NOW - timedelta(hours=2)
        predictions = [_prediction(source=source, horizon=1, predicted=11.0)]
        observations = [
            _observation(timestamp=source, temperature=9.0),
            _observation(
                timestamp=source + timedelta(hours=1), temperature=10.0, source=provenance
            ),
        ]

        documents, stats = verify.score_predictions(
            predictions, verify.build_observation_index(observations), now=NOW
        )

        assert documents == []
        assert stats["scored"] == 0
        assert stats["backfilled_observation"] == 1
        assert stats["missing_observation"] == 0

    def test_backfilled_source_hour_gives_no_persistence_baseline(self):
        source = NOW - timedelta(hours=2)
        predictions = [_prediction(source=source, horizon=1, predicted=11.0)]
        observations = [
            _observation(timestamp=source, temperature=9.0, source="historical_backfill"),
            _observation(timestamp=source + timedelta(hours=1), temperature=10.0),
        ]

        documents, _ = verify.score_predictions(
            predictions, verify.build_observation_index(observations), now=NOW
        )

        assert documents[0]["error"] == pytest.approx(1.0)
        assert documents[0]["persistence_prediction"] is None
        assert documents[0]["persistence_error"] is None

    def test_coverage_reads_the_served_interval(self):
        source = NOW - timedelta(hours=2)
        target = source + timedelta(hours=1)
        predictions = [
            _prediction(source=source, horizon=1, predicted=11.0, lower=10.5, upper=11.5),
            _prediction(source=source, horizon=2, predicted=10.0, lower=10.5, upper=11.5),
            _prediction(source=NOW - timedelta(hours=6), horizon=3, predicted=10.0),
        ]
        observations = [
            _observation(timestamp=target, temperature=11.0),
            _observation(timestamp=source + timedelta(hours=2), temperature=10.0),
            _observation(timestamp=NOW - timedelta(hours=3), temperature=10.0),
        ]
        documents, _ = verify.score_predictions(
            predictions, verify.build_observation_index(observations), now=NOW
        )

        by_horizon = {document["horizon_hours"]: document for document in documents}
        assert by_horizon[1]["covered"] is True
        assert by_horizon[2]["covered"] is False
        assert by_horizon[3]["covered"] is None
        assert by_horizon[1]["lower"] == pytest.approx(10.5)
        assert by_horizon[1]["upper"] == pytest.approx(11.5)

    def test_future_target_is_never_scored(self):
        predictions = [_prediction(source=NOW - timedelta(hours=1), horizon=3)]
        observations = [_observation(timestamp=NOW + timedelta(hours=2))]

        documents, stats = verify.score_predictions(
            predictions, verify.build_observation_index(observations), now=NOW
        )

        assert documents == []
        assert stats["target_in_future"] == 1
        assert stats["scored"] == 0

    def test_missing_observation_is_skipped_not_invented(self):
        predictions = [_prediction(source=NOW - timedelta(hours=5), horizon=1)]
        observations = [_observation(timestamp=NOW - timedelta(hours=10))]

        documents, stats = verify.score_predictions(
            predictions, verify.build_observation_index(observations), now=NOW
        )

        assert documents == []
        assert stats["missing_observation"] == 1
        assert stats["scored"] == 0

    def test_persistence_is_the_observation_at_source_time(self):
        source = NOW - timedelta(hours=2)
        predictions = [_prediction(source=source, horizon=1, predicted=11.0)]
        observations = [
            _observation(timestamp=source, temperature=9.0),
            _observation(timestamp=source + timedelta(hours=1), temperature=10.0),
        ]

        documents, _ = verify.score_predictions(
            predictions, verify.build_observation_index(observations), now=NOW
        )

        document = documents[0]
        assert document["persistence_prediction"] == pytest.approx(9.0)
        assert document["persistence_error"] == pytest.approx(-1.0)

    def test_top_level_temperature_shape_is_read_too(self):
        observations = [
            _observation(timestamp=NOW - timedelta(hours=1), temperature=7.5, shape="top_level")
        ]

        index = verify.build_observation_index(observations)

        entry = index[("Madrid", int((NOW - timedelta(hours=1)).timestamp()))]
        assert entry["temperature"] == pytest.approx(7.5)
        assert entry["source"] == "live"

    def test_error_id_matches_the_prediction_key(self):
        source = datetime(2026, 1, 1, 10, tzinfo=timezone.utc)
        prediction = _prediction(source=source, horizon=3)

        assert verify.error_id("Madrid", int(source.timestamp()), 3) == prediction["_id"]


# ---------------------------------------------------------------------------
# Stage behaviour against a fixture database
# ---------------------------------------------------------------------------


class TestStage:
    def test_second_run_writes_nothing_new(self, mock_bulk):
        source = NOW - timedelta(hours=2)
        predictions = [
            _prediction(city="Madrid", source=source, horizon=1, predicted=11.0),
            _prediction(city="Valencia", source=source, horizon=1, predicted=8.0),
            _prediction(city="Valencia", source=NOW - timedelta(hours=4), horizon=3, predicted=9.0),
        ]
        observations = [
            _observation(city="Madrid", timestamp=source, temperature=9.0),
            _observation(city="Madrid", timestamp=source + timedelta(hours=1), temperature=10.0),
            _observation(city="Valencia", timestamp=source, temperature=8.5),
            _observation(city="Valencia", timestamp=source + timedelta(hours=1), temperature=9.0),
            _observation(
                city="Valencia",
                timestamp=NOW - timedelta(hours=1),
                temperature=8.0,
            ),
        ]
        db = _database(predictions, observations)

        first = verify.verify_predictions(db, now=NOW)
        assert first["stats"]["scored"] == 3
        assert first["write"] == {"inserted": 3, "updated": 0}
        assert db.prediction_errors.count_documents({}) == 3

        second = verify.verify_predictions(db, now=NOW)

        assert second["write"] == {"inserted": 0, "updated": 0}
        assert db.prediction_errors.count_documents({}) == 3
        stored_ids = {document["_id"] for document in db.prediction_errors.find({})}
        assert stored_ids == {prediction["_id"] for prediction in predictions}

    def test_future_prediction_is_not_written(self, mock_bulk):
        predictions = [_prediction(source=NOW - timedelta(hours=1), horizon=6)]
        observations = [
            _observation(city="Madrid", timestamp=NOW, temperature=10.0),
        ]
        db = _database(predictions, observations)

        result = verify.verify_predictions(db, now=NOW)

        assert result["stats"]["target_in_future"] == 1
        assert result["stats"]["scored"] == 0
        assert db.prediction_errors.count_documents({}) == 0

    def test_missing_observation_is_not_written(self, mock_bulk):
        predictions = [_prediction(source=NOW - timedelta(hours=2), horizon=1)]
        db = _database(predictions, [])

        result = verify.verify_predictions(db, now=NOW)

        assert result["stats"]["missing_observation"] == 1
        assert db.prediction_errors.count_documents({}) == 0

    def test_dry_run_writes_nothing_but_still_scores(self, mock_bulk):
        source = NOW - timedelta(hours=2)
        predictions = [_prediction(source=source, horizon=1, predicted=11.0)]
        observations = [_observation(timestamp=source + timedelta(hours=1), temperature=10.0)]
        db = _database(predictions, observations)

        result = verify.verify_predictions(db, now=NOW, dry_run=True)

        assert result["stats"]["scored"] == 1
        assert result["write"] == {"inserted": 0, "updated": 0}
        assert db.prediction_errors.count_documents({}) == 0


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def _error_doc(horizon, target, error, persistence_error=None, covered=None):
    return {
        "horizon_hours": horizon,
        "target_timestamp": target,
        "error": error,
        "persistence_error": persistence_error,
        "covered": covered,
    }


class TestAggregation:
    def test_rolling_windows_split_by_target_timestamp(self):
        anchor = NOW - timedelta(days=2)
        documents = [
            _error_doc(1, anchor, 1.0, -1.0, True),
            _error_doc(1, anchor - timedelta(days=9), 2.0, -4.0, None),
        ]

        metrics = verify.aggregate_error_docs(documents, now=NOW)
        windows = metrics["horizons"][1]

        assert metrics["window_end"] == anchor
        assert windows["7d"]["n"] == 1
        assert windows["7d"]["mae"] == pytest.approx(1.0)
        assert windows["30d"]["n"] == 2
        assert windows["30d"]["mae"] == pytest.approx(1.5)

    def test_persistence_baseline_and_skill_use_paired_rows(self):
        documents = [
            _error_doc(1, NOW - timedelta(days=2), 1.0, -1.0, True),
            _error_doc(1, NOW - timedelta(days=11), 2.0, -4.0, None),
        ]

        windows = verify.aggregate_error_docs(documents, now=NOW)["horizons"][1]

        assert windows["7d"]["persistence_mae"] == pytest.approx(1.0)
        assert windows["7d"]["skill"] == pytest.approx(0.0)
        assert windows["30d"]["persistence_mae"] == pytest.approx(2.5)
        assert windows["30d"]["skill"] == pytest.approx(0.4)
        assert windows["7d"]["interval_n"] == 1
        assert windows["7d"]["coverage"] == pytest.approx(1.0)
        assert windows["30d"]["coverage"] == pytest.approx(1.0)

    def test_future_targets_are_excluded_from_windows(self):
        documents = [_error_doc(1, NOW + timedelta(hours=1), 1.0)]

        metrics = verify.aggregate_error_docs(documents, now=NOW)

        assert metrics["horizons"] == {}

    def test_summary_line_reports_mae_persistence_and_coverage(self):
        documents = [_error_doc(1, NOW - timedelta(days=1), 1.0, 2.0, True)]
        metrics = verify.aggregate_error_docs(documents, now=NOW)

        line = verify.summary_lines(metrics)[0]

        assert line.startswith("Horizon 1h — 7d: n=1 MAE=1.00°C")
        assert "vs persistence 2.00°C" in line
        assert "coverage 100.0%" in line

    def test_aggregate_errors_ignores_future_rows_when_anchoring(self, mock_bulk):
        """A future-dated row must not pull the cutoff forward past real data."""
        source = NOW - timedelta(hours=2)
        predictions = [_prediction(source=source, horizon=1, predicted=11.0)]
        observations = [
            _observation(timestamp=source, temperature=9.0),
            _observation(timestamp=source + timedelta(hours=1), temperature=10.0),
        ]
        db = _database(predictions, observations)
        verify.verify_predictions(db, now=NOW)
        # A row whose target is still in the future, newer than every real one.
        db[verify.PREDICTION_ERRORS_COLLECTION].insert_one(
            {
                "_id": "Madrid_future_1h",
                "city": "Madrid",
                "horizon_hours": 1,
                "target_timestamp": NOW + timedelta(days=3),
                "error": 99.0,
            }
        )

        metrics = verify.aggregate_errors(db, now=NOW)

        window = metrics["horizons"][1]["7d"]
        assert window["n"] == 1
        assert window["mae"] == pytest.approx(1.0)

    def test_aggregate_errors_reads_the_stored_collection(self, mock_bulk):
        source = NOW - timedelta(hours=2)
        predictions = [_prediction(source=source, horizon=1, predicted=11.0)]
        observations = [
            _observation(timestamp=source, temperature=9.0),
            _observation(timestamp=source + timedelta(hours=1), temperature=10.0),
        ]
        db = _database(predictions, observations)
        verify.verify_predictions(db, now=NOW)

        metrics = verify.aggregate_errors(db, now=NOW)

        window = metrics["horizons"][1]["7d"]
        assert window["n"] == 1
        assert window["mae"] == pytest.approx(1.0)
        assert window["persistence_mae"] == pytest.approx(1.0)
