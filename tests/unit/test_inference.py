"""
test_inference.py
=================
Unit tests for ``pipeline/inference.py`` (the pandas port of the Spark job).

No MongoDB, no network: registry/collection access goes through the in-memory
fakes in ``tests/unit/fake_registry.py`` and model payloads are tiny stand-ins
for the sklearn ``Pipeline`` that ``train.py`` stores.
"""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timedelta, timezone
from functools import partial
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from pymongo.errors import AutoReconnect

from pipeline import inference
from tests.unit.fake_registry import FakeDb, FakeRegistryCollection, dt, make_entry

UTC_TS = datetime(2026, 6, 29, 12, 0, 0, tzinfo=timezone.utc)
UTC_EPOCH = int(UTC_TS.timestamp())


# ---------------------------------------------------------------------------
# Fakes and helpers
# ---------------------------------------------------------------------------


class _OffsetModel:
    """Artifact stand-in: ``prediction = temperature + offset``."""

    def __init__(self, offset: float):
        self.offset = offset
        self.calls: list[pd.DataFrame] = []

    def predict(self, X: pd.DataFrame):
        self.calls.append(X)
        return X["temperature"].to_numpy(dtype=float) + self.offset


class _ScaleModel:
    """Artifact stand-in: ``prediction = temperature * scale`` (probability-ish)."""

    def __init__(self, scale: float):
        self.scale = scale

    def predict(self, X: pd.DataFrame):
        return X["temperature"].to_numpy(dtype=float) * self.scale


def _scale_payload(scale: float, *, kind: str = "rain") -> dict:
    return {
        "format": "joblib-v1",
        "kind": kind,
        "horizon": 1,
        "features": ["temperature"],
        "pipeline": _ScaleModel(scale),
    }


def _payload(offset: float, *, kind: str = "temperature", horizon: int = 1, features=None):
    return {
        "format": "joblib-v1",
        "kind": kind,
        "horizon": horizon,
        "features": list(features or ["temperature"]),
        "pipeline": _OffsetModel(offset),
    }


def _features(rows=None) -> pd.DataFrame:
    rows = rows or [
        {"city": "Madrid", "timestamp": UTC_TS, "temperature": 20.0},
        {"city": "Valencia", "timestamp": UTC_TS, "temperature": 25.0},
    ]
    frame = pd.DataFrame(rows)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    return frame


def _pred_df(rows=None) -> pd.DataFrame:
    rows = rows or [
        {
            "city": "Madrid",
            "timestamp": UTC_TS,
            "temperature": 20.0,
            "predicted_temperature": 21.5,
            "predicted_rain": 0.4,
        }
    ]
    frame = pd.DataFrame(rows)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    return frame


def _registry(*entries) -> FakeDb:
    return FakeDb({"model_registry": FakeRegistryCollection(list(entries))})


def _entry(name: str, doc_id: str, **kwargs) -> dict:
    kwargs.setdefault("artifact_format", inference.ARTIFACT_FORMAT)
    return make_entry(name, doc_id=doc_id, **kwargs)


def _fake_client(db) -> MagicMock:
    client = MagicMock()
    client.__getitem__.return_value = db
    return client


def _run_main(
    monkeypatch,
    *,
    db,
    present_horizons,
    features=None,
    stages=None,
    horizons=(1, 3),
    write_sink=None,
):
    """Drive ``main()`` with fake Mongo objects and tiny payloads."""
    monkeypatch.setenv("MONGO_URI", "mongodb://fake")
    monkeypatch.setattr(inference, "FEATURES_CONFIG", {"target_horizons": list(horizons)})
    monkeypatch.setattr(inference, "MongoClient", lambda uri: _fake_client(db))
    monkeypatch.setattr(inference, "GridFS", lambda _db: MagicMock())
    monkeypatch.setattr(
        inference, "load_latest_features", lambda _db, _columns=None: features or _features()
    )

    stages = stages or {}

    def fake_load(_db, _fs, prefix):
        horizon = int(prefix.split("_")[-1].removesuffix("h"))
        if horizon not in present_horizons:
            return None, None
        kind = "temp" if prefix.startswith("temp") else "rain"
        meta = {
            "_id": f"{kind}-{horizon}",
            "model_name": f"{kind}_prediction_{horizon}h_GBT",
            "version": f"v{horizon}",
            "stage": stages.get(kind, "staging"),
        }
        offset = 1.0 if kind == "temp" else 0.0
        return _payload(offset, kind=kind, horizon=horizon), meta

    monkeypatch.setattr(inference, "load_latest_model", fake_load)

    if write_sink is not None:
        monkeypatch.setattr(
            inference, "write_predictions", lambda output, _db: write_sink.update(output=output)
        )


# ---------------------------------------------------------------------------
# Registry lookup and artifact loading
# ---------------------------------------------------------------------------


class TestLoadLatestModel:
    def test_production_wins_over_a_newer_staging_doc(self, monkeypatch):
        db = _registry(
            _entry("temp_prediction_1h_Prod", "p1", stage="production", timestamp=dt(1)),
            _entry("temp_prediction_1h_New", "s1", stage="staging", timestamp=dt(5)),
        )
        monkeypatch.setattr(inference, "get_payload", lambda fs, file_id: _payload(1.0))

        model, meta = inference.load_latest_model(db, MagicMock(), "temp_prediction_1h")

        assert meta["_id"] == "p1"
        assert model["format"] == "joblib-v1"

    def test_newest_staging_is_the_flagged_fallback(self, monkeypatch, caplog):
        db = _registry(
            _entry("temp_prediction_1h_Old", "s0", stage="staging", timestamp=dt(2)),
            _entry("temp_prediction_1h_New", "s1", stage="staging", timestamp=dt(5)),
        )
        monkeypatch.setattr(inference, "get_payload", lambda fs, file_id: _payload(1.0))

        with caplog.at_level(logging.WARNING, logger=inference.logger.name):
            _, meta = inference.load_latest_model(db, MagicMock(), "temp_prediction_1h")

        assert meta["_id"] == "s1"
        assert any("No production model" in r.getMessage() for r in caplog.records)

    def test_legacy_spark_artifact_is_skipped_with_a_retrain_warning(self, monkeypatch, caplog):
        db = _registry(
            make_entry(
                "temp_prediction_1h_Spark",
                doc_id="old",
                stage="production",
                artifact_format="spark-pipeline",
            )
        )
        called = {"n": 0}

        def must_not_load(fs, file_id):
            called["n"] += 1
            raise AssertionError("a Spark artifact must never be deserialised")

        monkeypatch.setattr(inference, "get_payload", must_not_load)

        with caplog.at_level(logging.WARNING, logger=inference.logger.name):
            model, meta = inference.load_latest_model(db, MagicMock(), "temp_prediction_1h")

        assert model is None and meta is None
        assert called["n"] == 0
        warning = " ".join(r.getMessage() for r in caplog.records)
        assert "temp_prediction_1h_Spark" in warning
        assert "retrain" in warning.lower()
        assert "promote" in warning.lower()

    def test_missing_artifact_format_is_treated_as_legacy(self, monkeypatch, caplog):
        entry = make_entry("rain_prediction_1h_Old", doc_id="old", stage="production")
        entry.pop("artifact_format", None)
        db = _registry(entry)
        monkeypatch.setattr(inference, "get_payload", lambda fs, file_id: pytest.fail("no load"))

        with caplog.at_level(logging.WARNING, logger=inference.logger.name):
            model, meta = inference.load_latest_model(db, MagicMock(), "rain_prediction_1h")

        assert (model, meta) == (None, None)
        assert any("artifact_format" in r.getMessage() for r in caplog.records)

    def test_nothing_matches_is_skipped(self, caplog):
        db = _registry()
        with caplog.at_level(logging.WARNING, logger=inference.logger.name):
            assert inference.load_latest_model(db, MagicMock(), "non_existent") == (None, None)
        assert any("No model found" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------------------
# Feature loading
# ---------------------------------------------------------------------------


class TestLatestPerCity:
    def test_duplicate_and_older_rows_collapse_to_the_newest_per_city(self):
        frame = _features(
            [
                {"city": "Madrid", "timestamp": UTC_TS, "temperature": 20.0},
                {"city": "Madrid", "timestamp": UTC_TS, "temperature": 20.0},
                {
                    "city": "Madrid",
                    "timestamp": datetime(2026, 6, 29, 6, tzinfo=timezone.utc),
                    "temperature": 18.0,
                },
                {"city": "Palma", "timestamp": UTC_TS, "temperature": 22.0},
            ]
        )

        out = inference.latest_per_city(frame)

        assert len(out) == 2
        assert sorted(out["city"]) == ["Madrid", "Palma"]
        assert float(out.loc[out["city"] == "Madrid", "temperature"].iloc[0]) == 20.0
        assert out["city"].is_unique

    def test_load_latest_features_projects_and_pins_utc(self):
        db = FakeDb(
            {
                "weather_features": FakeRegistryCollection(
                    [
                        {
                            "_id": "a",
                            "city": "Madrid",
                            "timestamp": datetime(2026, 6, 29, 6),
                            "temperature": 18.0,
                            "unused_feature": 1.0,
                        },
                        {
                            "_id": "b",
                            "city": "Madrid",
                            "timestamp": datetime(2026, 6, 29, 12),
                            "temperature": 20.0,
                            "unused_feature": 2.0,
                        },
                    ]
                )
            }
        )

        out = inference.load_latest_features(db, {"temperature"})

        assert len(out) == 1
        assert float(out["temperature"].iloc[0]) == 20.0
        assert out["timestamp"].dt.tz is not None
        assert out["timestamp"].dt.tz.utcoffset(None).total_seconds() == 0

    def test_empty_features_returns_an_empty_frame(self):
        assert inference.load_latest_features(FakeDb()).empty

    def test_reads_one_indexed_query_per_city_instead_of_scanning_the_table(self):
        """The table is ~65k rows; the `{city:1,timestamp:-1}` index answers this."""
        db = FakeDb(
            {
                "cities": FakeRegistryCollection([{"name": "Madrid"}, {"name": "Palma"}]),
                "weather_features": FakeRegistryCollection(
                    [
                        {
                            "city": "Madrid",
                            "timestamp": datetime(2026, 6, 29, 6),
                            "temperature": 18.0,
                        },
                        {
                            "city": "Madrid",
                            "timestamp": datetime(2026, 6, 29, 12),
                            "temperature": 20.0,
                        },
                        {
                            "city": "Palma",
                            "timestamp": datetime(2026, 6, 29, 11),
                            "temperature": 26.0,
                        },
                    ]
                ),
            }
        )
        collection = db["weather_features"]

        def _scan(*args, **kwargs):  # pragma: no cover - must not be reached
            raise AssertionError("load_latest_features scanned the whole feature table")

        collection.find = _scan

        out = inference.load_latest_features(db, {"temperature"})

        assert sorted(out["city"]) == ["Madrid", "Palma"]
        assert out.set_index("city").loc["Madrid", "temperature"] == 20.0
        assert out.set_index("city").loc["Palma", "temperature"] == 26.0


# ---------------------------------------------------------------------------
# Output contract
# ---------------------------------------------------------------------------


class TestOutputSchema:
    def test_output_schema_columns_exact_contract(self):
        assert inference.output_schema_columns() == [
            "_id",
            "city",
            "source_timestamp",
            "prediction_timestamp",
            "predicted_temperature",
            "predicted_rain",
            "observed_temperature",
            "horizon_hours",
            "temp_model_name",
            "temp_model_version",
            "rain_model_name",
            "rain_model_version",
            "temp_lower",
            "temp_upper",
            "interval_level",
        ]

    def test_prediction_id_is_stable_city_epoch_horizon(self):
        assert inference.prediction_id("Madrid", 1_750_000_000, 1) == "Madrid_1750000000_1h"
        assert inference.prediction_id("A Coruña", 1_750_003_600, 6) == "A Coruña_1750003600_6h"
        assert inference.prediction_id("Madrid", 1_750_000_000, 1) != inference.prediction_id(
            "Madrid", 1_750_000_000, 6
        )


class TestBuildOutputDf:
    def test_columns_order_and_interval_from_registry(self):
        temp_meta = {
            "model_name": "temp_prediction_1h_GB",
            "version": "v1",
            "interval": {"level": 0.8, "lower_offset": -2.0, "upper_offset": 2.5},
        }
        rain_meta = {"model_name": "rain_prediction_1h_GB", "version": "v1"}

        out = inference.build_output_df(_pred_df(), temp_meta, rain_meta)

        assert list(out.columns) == inference.output_schema_columns()
        row = out.iloc[0]
        assert row["_id"] == f"Madrid_{UTC_EPOCH}_1h"
        assert row["temp_lower"] == pytest.approx(19.5)
        assert row["temp_upper"] == pytest.approx(24.0)
        assert row["interval_level"] == pytest.approx(0.8)
        assert row["observed_temperature"] == pytest.approx(20.0)
        assert row["predicted_rain"] == pytest.approx(0.4)
        assert row["temp_model_name"] == "temp_prediction_1h_GB"
        assert row["rain_model_version"] == "v1"

    def test_no_temp_meta_nulls_interval_and_labels_unknown(self):
        out = inference.build_output_df(_pred_df(), None, None)
        row = out.iloc[0]
        assert pd.isna(row["temp_lower"])
        assert pd.isna(row["temp_upper"])
        assert pd.isna(row["interval_level"])
        assert row["temp_model_name"] == "unknown"
        assert row["rain_model_name"] == "unknown"

    def test_partial_interval_is_treated_as_absent(self):
        out = inference.build_output_df(
            _pred_df(), {"model_name": "t", "version": "v1", "interval": {"level": 0.8}}, {}
        )
        assert pd.isna(out.iloc[0]["temp_lower"])
        assert pd.isna(out.iloc[0]["temp_upper"])
        assert pd.isna(out.iloc[0]["interval_level"])

    def test_horizon_drives_suffix_and_horizon_hours(self):
        out = inference.build_output_df(
            _pred_df(),
            {"model_name": "temp_prediction_6h_GB", "version": "v1"},
            {"model_name": "rain_prediction_6h_GB", "version": "v1"},
            horizon=6,
        )
        row = out.iloc[0]
        assert row["horizon_hours"] == 6
        assert row["_id"].endswith("_6h")
        assert row["temp_model_name"] == "temp_prediction_6h_GB"


class TestPredictionIdTimezoneIndependence:
    """The ``_id`` epoch is UTC by definition; the process ``TZ`` cannot move it."""

    def test_utc_epoch_seconds_is_pinned_under_a_non_utc_locale_timezone(self):
        original = os.environ.get("TZ")
        try:
            os.environ["TZ"] = "Asia/Tokyo"
            time.tzset()

            # Naive values (what pymongo hands back) are defined as UTC.
            assert inference.utc_epoch_seconds(datetime(2026, 6, 29, 12, 0, 0)) == UTC_EPOCH
            out = inference.build_output_df(
                _pred_df(
                    [
                        {
                            "city": "Madrid",
                            "timestamp": datetime(2026, 6, 29, 12, 0, 0),
                            "temperature": 20.0,
                            "predicted_temperature": 21.0,
                            "predicted_rain": 0.1,
                        }
                    ]
                ),
                {"model_name": "t", "version": "v1"},
                {"model_name": "r", "version": "v1"},
            )
            assert out.iloc[0]["_id"] == f"Madrid_{UTC_EPOCH}_1h"
        finally:
            if original is None:
                os.environ.pop("TZ", None)
            else:
                os.environ["TZ"] = original
            time.tzset()

    def test_aware_timestamp_converts_to_utc(self):
        tokyo = UTC_TS.astimezone(timezone(timedelta(hours=9)))
        assert inference.utc_epoch_seconds(tokyo) == UTC_EPOCH


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


class TestRunInference:
    def test_scores_both_targets_and_keeps_the_contract(self):
        out = inference.run_inference(
            _payload(1.5),
            _payload(0.0, kind="rain"),
            _features(),
            {"model_name": "temp", "version": "t1"},
            {"model_name": "rain", "version": "r1"},
            horizon=3,
        )

        assert list(out.columns) == inference.output_schema_columns()
        assert len(out) == 2
        assert set(out["horizon_hours"]) == {3}
        assert out["_id"].is_unique
        assert all(value.endswith("_3h") for value in out["_id"])
        madrid = out.loc[out["city"] == "Madrid"].iloc[0]
        assert madrid["predicted_temperature"] == pytest.approx(21.5)
        assert madrid["predicted_rain"] == pytest.approx(20.0)

    def test_warns_when_no_interval_block(self, caplog):
        with caplog.at_level(logging.WARNING, logger=inference.logger.name):
            out = inference.run_inference(
                _payload(1.0),
                None,
                _features(),
                {"model_name": "legacy", "version": "v0"},
                {},
                horizon=1,
            )

        assert any("no 'interval' block" in r.getMessage() for r in caplog.records)
        assert pd.isna(out.iloc[0]["temp_lower"])
        assert out["predicted_rain"].isna().all()  # no rain model -> null, not dropped

    def test_nan_features_are_imputed_not_dropped(self):
        pytest.importorskip("sklearn")
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LinearRegression
        from sklearn.pipeline import Pipeline as SkPipeline

        pipeline = SkPipeline(
            [("impute", SimpleImputer(strategy="mean")), ("model", LinearRegression())]
        )
        pipeline.fit(pd.DataFrame({"temperature": [0.0, 10.0]}), [1.0, 11.0])
        payload = {
            "format": "joblib-v1",
            "kind": "temperature",
            "horizon": 1,
            "features": ["temperature"],
            "pipeline": pipeline,
        }
        features = _features(
            [
                {"city": "Madrid", "timestamp": UTC_TS, "temperature": None},
                {"city": "Valencia", "timestamp": UTC_TS, "temperature": 10.0},
            ]
        )

        out = inference.run_inference(payload, None, features, {}, {}, horizon=1)

        assert len(out) == 2  # the NaN row is scored, not silently skipped
        by_city = out.set_index("city")["predicted_temperature"]
        assert by_city["Madrid"] == pytest.approx(6.0)  # imputed mean 5 + 1
        assert by_city["Valencia"] == pytest.approx(11.0)

    def test_rain_artifact_writes_the_probability_not_the_label(self):
        """``predicted_rain`` is served as a probability (2 decimals in the UI).

        A classifier's ``predict`` would write a bare 0/1 label; the rain
        artifact must be scored with ``predict_proba`` when it offers one, while
        a temperature regressor keeps using ``predict``.
        """

        class Classifier:
            def predict(self, X):
                return (X["temperature"].to_numpy(dtype=float) > 22.0).astype(float)

            def predict_proba(self, X):
                probability = (X["temperature"].to_numpy(dtype=float) - 10.0) / 20.0
                return np.column_stack([1.0 - probability, probability])

        rain = dict(_payload(0.0, kind="rain"), pipeline=Classifier())

        out = inference.run_inference(None, rain, _features(), {}, {}, horizon=1)

        rain_by_city = out.set_index("city")["predicted_rain"]
        assert rain_by_city["Madrid"] == pytest.approx(0.5)
        assert rain_by_city["Valencia"] == pytest.approx(0.75)
        assert not out["predicted_rain"].isin([0.0, 1.0]).all()

    def test_regressor_payload_never_calls_predict_proba(self):
        class Regressor:
            def predict(self, X):
                return X["temperature"].to_numpy(dtype=float) + 1.0

            def predict_proba(self, X):  # pragma: no cover - must not be reached
                raise AssertionError("temperature regression must use predict()")

        payload = dict(_payload(0.0), pipeline=Regressor())

        out = inference.run_inference(payload, None, _features(), {}, {}, horizon=1)

        assert out.set_index("city")["predicted_temperature"].to_dict() == {
            "Madrid": 21.0,
            "Valencia": 26.0,
        }


# ---------------------------------------------------------------------------
# Coverage tripwires
# ---------------------------------------------------------------------------


class TestCoverage:
    def test_constants_are_the_shared_authority(self):
        from app.core import thresholds

        assert inference.COVERAGE_WARN_RATIO is thresholds.PREDICTION_COVERAGE_WARN_RATIO
        assert inference.STALE_SOURCE_HOURS is thresholds.PREDICTION_OK_AGE_HOURS
        assert inference.COVERAGE_WARN_RATIO == 0.9
        assert inference.STALE_SOURCE_HOURS == 12.0

    def test_no_warning_at_full_coverage(self):
        stats = {"scored_cities": 14, "available_cities": 14, "oldest_behind_hours": 0.0}
        assert inference.coverage_warning(stats) is None

    def test_warns_when_one_of_fourteen_cities_is_scored(self):
        warning = inference.coverage_warning(
            {"scored_cities": 1, "available_cities": 14, "oldest_behind_hours": 0.0}
        )
        assert warning is not None and "scored 1/14 cities" in warning

    def test_boundary_is_ninety_percent(self):
        assert (
            inference.coverage_warning(
                {"scored_cities": 9, "available_cities": 10, "oldest_behind_hours": 0.0}
            )
            is None
        )
        assert (
            inference.coverage_warning(
                {"scored_cities": 8, "available_cities": 10, "oldest_behind_hours": 0.0}
            )
            is not None
        )

    def test_stale_source_uses_the_shared_twelve_hour_number(self):
        warning = inference.coverage_warning(
            {"scored_cities": 14, "available_cities": 14, "oldest_behind_hours": 12.5}
        )
        assert warning is not None and "12.5 h behind the newest" in warning
        assert (
            inference.coverage_warning(
                {"scored_cities": 14, "available_cities": 14, "oldest_behind_hours": 12.0}
            )
            is None
        )

    def test_report_logs_and_annotates_when_short(self, caplog, capsys):
        output = _pred_df(
            [
                {
                    "city": "Pasadena",
                    "timestamp": UTC_TS,
                    "temperature": 20.0,
                    "predicted_temperature": 21.0,
                    "predicted_rain": 0.1,
                }
            ]
        )
        output = inference.build_output_df(output, {}, {}, horizon=1)
        features = _features(
            [
                {"city": f"City{index}", "timestamp": UTC_TS, "temperature": 20.0}
                for index in range(14)
            ]
        )

        with caplog.at_level(logging.INFO, logger=inference.logger.name):
            warning = inference.report_prediction_coverage(output, features)

        assert warning is not None
        messages = [record.getMessage() for record in caplog.records]
        assert any("Scored 1/14 cities" in message for message in messages)
        assert "::warning title=Prediction coverage::scored 1/14 cities" in capsys.readouterr().err

    def test_report_flags_a_stale_city(self, capsys):
        old = datetime(2026, 9, 25, 9, 0, 0, tzinfo=timezone.utc)
        output = _pred_df(
            [
                {
                    "city": "Madrid",
                    "timestamp": old,
                    "temperature": 20.0,
                    "predicted_temperature": 21.0,
                    "predicted_rain": 0.1,
                },
                {
                    "city": "Palma",
                    "timestamp": UTC_TS,
                    "temperature": 22.0,
                    "predicted_temperature": 23.0,
                    "predicted_rain": 0.2,
                },
            ]
        )
        output = inference.build_output_df(output, {}, {}, horizon=1)
        features = _features(
            [
                {"city": "Madrid", "timestamp": old, "temperature": 20.0},
                {"city": "Palma", "timestamp": UTC_TS, "temperature": 22.0},
            ]
        )

        warning = inference.report_prediction_coverage(output, features)

        assert warning is not None and "behind the newest" in warning
        assert "::warning title=Prediction coverage::" in capsys.readouterr().err

    def test_broken_check_never_blocks_the_write(self, capsys):
        broken = pd.DataFrame({"source_timestamp": [UTC_TS]})
        assert inference.report_prediction_coverage(broken, _features()) is None
        assert "::warning" not in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Write path
# ---------------------------------------------------------------------------


class TestWritePredictions:
    def test_upsert_not_append(self):
        db = FakeDb()
        out = inference.build_output_df(
            _pred_df(), {"model_name": "t", "version": "v1"}, {"model_name": "r", "version": "v1"}
        )

        inference.write_predictions(out, db)
        inference.write_predictions(out, db)

        stored = db[inference.PREDICTIONS_COLLECTION].docs
        assert len(stored) == 1
        assert stored[0]["_id"] == f"Madrid_{UTC_EPOCH}_1h"
        assert stored[0]["horizon_hours"] == 1

    def test_nan_and_inf_become_none(self):
        db = FakeDb()
        out = inference.build_output_df(
            _pred_df(),
            {
                "model_name": "t",
                "version": "v1",
                "interval": {"level": 0.8, "lower_offset": -1.0, "upper_offset": 1.0},
            },
            {},
        )
        out.loc[0, "predicted_rain"] = float("nan")

        inference.write_predictions(out, db)

        stored = db[inference.PREDICTIONS_COLLECTION].docs[0]
        assert stored["predicted_rain"] is None
        assert stored["temp_lower"] == pytest.approx(20.5)


# ---------------------------------------------------------------------------
# Shadow A/B
# ---------------------------------------------------------------------------


class TestShadowComparison:
    def test_temperature_deltas(self):
        metrics = inference.shadow_comparison(
            _features(), _payload(1.0), _payload(3.0), target="temperature"
        )
        assert metrics["n_samples"] == 2
        assert metrics["temp_abs_delta_mean"] == pytest.approx(2.0)
        assert metrics["temp_abs_delta_max"] == pytest.approx(2.0)
        assert metrics["last_source_timestamp"] == UTC_TS
        assert "rain_prob_delta_mean" not in metrics

    def test_rain_disagreement_at_half(self):
        features = _features(
            [
                {"city": "Madrid", "timestamp": UTC_TS, "temperature": 0.2},
                {"city": "Valencia", "timestamp": UTC_TS, "temperature": 0.8},
            ]
        )
        metrics = inference.shadow_comparison(
            features, _scale_payload(1.0), _scale_payload(2.5), target="rain"
        )
        assert metrics["rain_disagreement_rate"] == pytest.approx(0.5)
        assert metrics["rain_prob_delta_mean"] == pytest.approx(0.75)
        assert "temp_abs_delta_mean" not in metrics


class TestShadowDoc:
    def test_temperature_payload_shape(self):
        prod = _entry("temp_prediction_1h_Prod", "p1", stage="production", version="v1")
        shadow = _entry("temp_prediction_1h_New", "s1", stage="staging", version="v2")
        metrics = {
            "n_samples": 15,
            "last_source_timestamp": dt(3),
            "temp_abs_delta_mean": 0.5,
            "temp_abs_delta_max": 1.5,
        }

        doc = inference.build_shadow_doc(prod, shadow, "temperature", 1, metrics, updated_at=dt(4))

        assert doc["_id"] == "p1_s1"
        assert doc["target"] == "temperature"
        assert doc["horizon_hours"] == 1
        assert doc["production_model_name"] == "temp_prediction_1h_Prod"
        assert doc["production_model_version"] == "v1"
        assert doc["shadow_model_name"] == "temp_prediction_1h_New"
        assert doc["shadow_model_version"] == "v2"
        assert doc["n_samples"] == 15
        assert doc["last_source_timestamp"] == dt(3)
        assert doc["temp_abs_delta_mean"] == 0.5
        assert doc["temp_abs_delta_max"] == 1.5
        assert doc["updated_at"] == dt(4)
        assert "rain_prob_delta_mean" not in doc

    def test_rain_payload_shape(self):
        prod = _entry("rain_prediction_1h_Prod", "p1", stage="production")
        shadow = _entry("rain_prediction_1h_New", "s1", stage="staging")
        metrics = {
            "n_samples": 10,
            "last_source_timestamp": dt(3),
            "rain_prob_delta_mean": 0.12,
            "rain_disagreement_rate": 0.1,
        }

        doc = inference.build_shadow_doc(prod, shadow, "rain", 1, metrics, updated_at=dt(4))

        assert doc["_id"] == "p1_s1"
        assert doc["rain_prob_delta_mean"] == 0.12
        assert doc["rain_disagreement_rate"] == 0.1
        assert "temp_abs_delta_mean" not in doc

    def test_shadow_doc_id_is_one_per_pair(self):
        assert inference.shadow_doc_id("p1", "s1") == "p1_s1"

    def test_write_shadow_is_an_idempotent_upsert(self):
        db = FakeDb()
        doc = {"_id": "p1_s1", "n_samples": 1, "updated_at": dt(4)}
        inference.write_shadow(db, doc)
        inference.write_shadow(db, {**doc, "n_samples": 2})
        stored = db[inference.SHADOW_COLLECTION].docs
        assert len(stored) == 1
        assert stored[0]["n_samples"] == 2


class TestRunShadowAb:
    def _db(self) -> FakeDb:
        return _registry(
            _entry("temp_prediction_1h_Prod", "p1", stage="production", timestamp=dt(1)),
            # A challenger must be strictly newer than production.
            _entry("temp_prediction_1h_New", "s1", stage="staging", timestamp=dt(2)),
        )

    def test_writes_one_doc_per_pair(self, monkeypatch):
        db = self._db()
        monkeypatch.setattr(inference, "load_model_entry", lambda fs, entry: _payload(3.0))
        prod = db["model_registry"].find_one({"_id": "p1"})

        first = inference.run_shadow_ab(
            db,
            MagicMock(),
            "temp_prediction_1h_",
            _payload(1.0),
            prod,
            _features(),
            1,
            "temperature",
        )
        second = inference.run_shadow_ab(
            db,
            MagicMock(),
            "temp_prediction_1h_",
            _payload(1.0),
            prod,
            _features(),
            1,
            "temperature",
        )

        assert first["_id"] == "p1_s1"
        assert second["_id"] == "p1_s1"
        docs = db[inference.SHADOW_COLLECTION].docs
        assert len(docs) == 1
        assert docs[0]["n_samples"] == 2
        assert docs[0]["temp_abs_delta_max"] == pytest.approx(2.0)

    def test_never_runs_on_the_staging_fallback(self, monkeypatch):
        staging = _entry("temp_prediction_1h_New", "s1", stage="staging", timestamp=dt(2))
        db = _registry(staging)
        monkeypatch.setattr(
            inference, "load_model_entry", MagicMock(side_effect=AssertionError("must not load"))
        )

        result = inference.run_shadow_ab(
            db,
            MagicMock(),
            "temp_prediction_1h_",
            _payload(1.0),
            staging,
            _features(),
            1,
            "temperature",
        )

        assert result is None
        assert db[inference.SHADOW_COLLECTION].docs == []

    def test_shadow_failure_is_logged_and_skipped(self, monkeypatch, caplog):
        db = self._db()
        prod = db["model_registry"].find_one({"_id": "p1"})

        def boom(_fs, _entry):
            raise RuntimeError("gridfs unavailable")

        monkeypatch.setattr(inference, "load_model_entry", boom)

        with caplog.at_level(logging.WARNING, logger=inference.logger.name):
            result = inference.run_shadow_ab(
                db,
                MagicMock(),
                "temp_prediction_1h_",
                _payload(1.0),
                prod,
                _features(),
                1,
                "temperature",
            )

        assert result is None
        assert db[inference.SHADOW_COLLECTION].docs == []
        assert any("Shadow A/B" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------------------
# main()
# ---------------------------------------------------------------------------


class TestMain:
    def test_unions_horizons_with_isolated_ids_and_lineage(self, monkeypatch):
        db = FakeDb()
        captured: dict = {}
        _run_main(monkeypatch, db=db, present_horizons={1, 3}, write_sink=captured)

        inference.main()

        output = captured["output"]
        assert len(output) == 4  # 2 cities x 2 horizons, one write
        assert list(output.columns) == inference.output_schema_columns()
        assert sorted(set(output["horizon_hours"])) == [1, 3]
        assert output["_id"].is_unique
        for _, row in output.iterrows():
            assert row["_id"].startswith(f"{row['city']}_")
            assert row["_id"].endswith(f"_{row['horizon_hours']}h")
            assert row["temp_model_name"] == f"temp_prediction_{row['horizon_hours']}h_GBT"

    def test_missing_horizon_is_skipped_not_fatal(self, monkeypatch, caplog):
        captured: dict = {}
        _run_main(monkeypatch, db=FakeDb(), present_horizons={1}, write_sink=captured)

        with caplog.at_level(logging.WARNING, logger=inference.logger.name):
            inference.main()

        assert len(captured["output"]) == 2
        assert set(captured["output"]["horizon_hours"]) == {1}
        assert any(
            "No trained models found for horizon 3h" in r.getMessage() for r in caplog.records
        )

    def test_legacy_only_registry_writes_nothing(self, monkeypatch, caplog):
        db = _registry(
            make_entry("temp_prediction_1h_Spark", doc_id="old", stage="production"),
            make_entry("rain_prediction_1h_Spark", doc_id="old-r", stage="production"),
        )
        monkeypatch.setenv("MONGO_URI", "mongodb://fake")
        monkeypatch.setattr(inference, "FEATURES_CONFIG", {"target_horizons": [1]})
        monkeypatch.setattr(inference, "MongoClient", lambda uri: _fake_client(db))
        monkeypatch.setattr(inference, "GridFS", lambda _db: MagicMock())
        loaded = {"n": 0}
        monkeypatch.setattr(
            inference, "load_latest_features", lambda *a, **k: loaded.update(n=1) or _features()
        )

        with caplog.at_level(logging.WARNING, logger=inference.logger.name):
            inference.main()

        assert loaded["n"] == 0  # nothing scoreable -> no feature read
        assert db[inference.PREDICTIONS_COLLECTION].docs == []
        warnings = " ".join(r.getMessage() for r in caplog.records)
        assert "temp_prediction_1h_Spark" in warnings
        assert "retrain" in warnings.lower()

    def test_empty_feature_frame_writes_nothing(self, monkeypatch, caplog):
        db = FakeDb()
        monkeypatch.setenv("MONGO_URI", "mongodb://fake")
        monkeypatch.setattr(inference, "FEATURES_CONFIG", {"target_horizons": [1]})
        monkeypatch.setattr(inference, "MongoClient", lambda uri: _fake_client(db))
        monkeypatch.setattr(inference, "GridFS", lambda _db: MagicMock())
        monkeypatch.setattr(
            inference,
            "load_latest_model",
            lambda _db, _fs, prefix: (_payload(1.0), {"model_name": prefix, "version": "v1"}),
        )
        monkeypatch.setattr(inference, "load_latest_features", lambda *a, **k: pd.DataFrame())

        with caplog.at_level(logging.WARNING, logger=inference.logger.name):
            inference.main()

        assert db[inference.PREDICTIONS_COLLECTION].docs == []
        assert any("Nothing to predict" in r.getMessage() for r in caplog.records)

    def test_shadow_runs_only_for_production_models(self, monkeypatch):
        calls: list = []
        monkeypatch.setattr(
            inference,
            "run_shadow_ab",
            lambda *args: calls.append({"prefix": args[2], "target": args[7]}),
        )
        _run_main(
            monkeypatch,
            db=FakeDb(),
            present_horizons={1},
            horizons=(1,),
            stages={"temp": "production", "rain": "production"},
            write_sink={},
        )

        inference.main()

        assert calls == [
            {"prefix": "temp_prediction_1h", "target": "temperature"},
            {"prefix": "rain_prediction_1h", "target": "rain"},
        ]

    def test_shadow_never_runs_on_the_staging_fallback(self, monkeypatch):
        calls: list = []
        monkeypatch.setattr(inference, "run_shadow_ab", lambda *args: calls.append(args))
        _run_main(
            monkeypatch,
            db=FakeDb(),
            present_horizons={1},
            horizons=(1,),
            stages={"temp": "staging", "rain": "staging"},
            write_sink={},
        )

        inference.main()

        assert calls == []

    def test_write_is_retried_on_a_transient_mongo_error(self, monkeypatch):
        db = FakeDb()
        # Patch sleep into the retry helper (its default argument would otherwise
        # stay bound to the real ``time.sleep``).
        real_run = inference.run_with_mongo_retries
        sleeps: list = []
        monkeypatch.setattr(
            inference, "run_with_mongo_retries", partial(real_run, sleep=sleeps.append)
        )

        collection = db[inference.PREDICTIONS_COLLECTION]
        original = collection.replace_one
        state = {"n": 0}

        def flaky_replace(query, doc, upsert=False):
            state["n"] += 1
            if state["n"] == 1:
                raise AutoReconnect("connection dropped")
            return original(query, doc, upsert=upsert)

        monkeypatch.setattr(collection, "replace_one", flaky_replace)

        _run_main(monkeypatch, db=db, present_horizons={1}, horizons=(1,))

        inference.main()

        # The first record raises; the retry rewrites it and continues with the
        # second city, so both rows end up stored exactly once.
        assert state["n"] == 3
        assert sleeps == [5.0]  # one backoff, no real delay
        assert len(db[inference.PREDICTIONS_COLLECTION].docs) == 2
