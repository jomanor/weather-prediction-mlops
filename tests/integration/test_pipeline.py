"""
test_pipeline.py
================
Integration tests for the ingestion pipeline that writes ``raw_weather``.

The live data path is ``scripts/ingest_weather.py``: Open-Meteo JSON -> ``build_document``
-> ``raw_weather`` upsert. These tests drive the real ``ingest()`` function against
mongomock with a fake HTTP session, so the document shape, the ``_id`` deduplication
contract and the exit codes stay pinned to the production writer.
"""

import os
import sys
from unittest.mock import patch

import mongomock

# Ensure scripts/ and the test fixtures are discoverable
SCRIPTS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "scripts")
TESTS_DIR = os.path.join(os.path.dirname(__file__), "..")
for d in (SCRIPTS_DIR, TESTS_DIR):
    if d not in sys.path:
        sys.path.insert(0, d)

import ingest_weather  # noqa: E402
from conftest import make_open_meteo_message  # noqa: E402


class FakeResponse:
    """Minimal ``requests.Response`` stand-in."""

    def __init__(self, payload: dict):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class FakeSession:
    """``requests.Session`` stand-in returning a canned payload per station.

    Cities are matched on the ``latitude`` query parameter, which is how
    ``fetch_current`` distinguishes stations.
    """

    def __init__(self, payloads: dict[str, dict]):
        self.payloads = payloads
        self.calls: list[str] = []

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def get(self, url, params=None, timeout=None):
        latitude = (params or {}).get("latitude")
        for city, payload in self.payloads.items():
            if payload["latitude"] == latitude:
                self.calls.append(city)
                if isinstance(payload, Exception):
                    raise payload
                return FakeResponse(payload)
        raise AssertionError(f"unexpected latitude in request: {latitude!r}")


#: ``(latitude, longitude)`` per test station — the registry the writer reads.
REGISTRY = {
    "Madrid": (40.4168, -3.7038),
    "Granada": (37.1773, -3.5986),
}


def _seeded_db(cities=("Madrid", "Granada")) -> mongomock.MongoClient:
    """mongomock client with the station registry the API seeds on startup."""
    client = mongomock.MongoClient()
    client[ingest_weather.DB_NAME][ingest_weather.CITIES_COLLECTION].insert_many(
        [
            {"name": city, "latitude": REGISTRY[city][0], "longitude": REGISTRY[city][1]}
            for city in cities
        ]
    )
    return client


def _run_ingest(client, payloads: dict[str, dict]) -> int:
    """Run the real ``ingest()`` with Mongo and HTTP patched out."""

    def session_factory():
        return FakeSession(payloads)

    with patch.object(ingest_weather, "MongoClient", return_value=client):
        with patch.object(ingest_weather.requests, "Session", session_factory):
            with patch.dict(os.environ, {"MONGO_URI": "mongodb://localhost:27017"}):
                return ingest_weather.ingest()


def _city(name: str, unix_ts: int = 1_750_000_000) -> dict:
    """An Open-Meteo response for *name* carrying the registry coordinates."""
    payload = make_open_meteo_message(name, unix_ts)
    payload["latitude"] = REGISTRY[name][0]
    payload["longitude"] = REGISTRY[name][1]
    return payload


class TestIngestionPipelineIntegration:
    def test_build_document_maps_the_open_meteo_payload(self):
        """Payload -> ``raw_weather`` document, ``_id`` keyed on city + observation."""
        message = make_open_meteo_message("Madrid", 1_750_000_000)
        document = ingest_weather.build_document(message)

        assert document is not None
        assert document["_id"] == "Madrid_1750000000"
        assert document["city"] == "Madrid"
        assert document["timestamp"].utcoffset().total_seconds() == 0
        assert int(document["timestamp"].timestamp()) == 1_750_000_000
        # The payload is stored untouched, so the feature stage's field paths hold.
        assert document["payload"]["current"]["temperature_2m"] == 22.5
        assert document["payload"]["latitude"] == 40.4168

    def test_build_document_rejects_a_payload_without_a_timestamp(self):
        """No ``current.time`` -> None (the caller reports it as a failure)."""
        assert ingest_weather.build_document({"city": "Madrid", "current": {}}) is None
        assert ingest_weather.build_document({"city": "Madrid"}) is None

    def test_raw_document_is_idempotent_per_observation(self):
        """Re-writing the same observation must not duplicate ``raw_weather`` rows."""
        collection = mongomock.MongoClient()[ingest_weather.DB_NAME][ingest_weather.RAW_COLLECTION]
        message = make_open_meteo_message("Madrid", 1_750_000_000)

        first = ingest_weather.build_document(message)
        collection.replace_one({"_id": first["_id"]}, first, upsert=True)
        assert collection.count_documents({}) == 1

        # Exact duplicate (a re-run within the same hour) -> still one row.
        again = ingest_weather.build_document(message)
        collection.replace_one({"_id": again["_id"]}, again, upsert=True)
        assert collection.count_documents({}) == 1

        # A later observation is a new document.
        later = ingest_weather.build_document(make_open_meteo_message("Madrid", 1_750_003_600))
        collection.replace_one({"_id": later["_id"]}, later, upsert=True)
        assert collection.count_documents({}) == 2
        assert collection.find_one({"_id": "Madrid_1750003600"})["city"] == "Madrid"

    def test_ingest_writes_every_registered_station(self):
        """``ingest()`` reads the registry and stores one document per station."""
        client = _seeded_db()
        payloads = {"Madrid": _city("Madrid"), "Granada": _city("Granada")}

        assert _run_ingest(client, payloads) == 0

        raw = client[ingest_weather.DB_NAME][ingest_weather.RAW_COLLECTION]
        assert raw.count_documents({}) == 2
        stored = raw.find_one({"_id": "Granada_1750000000"})
        assert stored["city"] == "Granada"
        assert stored["payload"]["current"]["temperature_2m"] == 22.5

    def test_ingest_is_idempotent_across_runs(self):
        """A second run over the same observations adds no rows."""
        client = _seeded_db()
        payloads = {"Madrid": _city("Madrid"), "Granada": _city("Granada")}

        assert _run_ingest(client, payloads) == 0
        assert _run_ingest(client, payloads) == 0

        raw = client[ingest_weather.DB_NAME][ingest_weather.RAW_COLLECTION]
        assert raw.count_documents({}) == 2

    def test_ingest_reports_a_partial_failure_but_keeps_storing(self):
        """One bad station must not drop the others (partial outage is a warning)."""
        client = _seeded_db()
        payloads = {
            "Madrid": _city("Madrid"),
            # No ``current`` block -> ``build_document`` returns None.
            "Granada": {
                "city": "Granada",
                "latitude": REGISTRY["Granada"][0],
                "longitude": REGISTRY["Granada"][1],
            },
        }

        assert _run_ingest(client, payloads) == 0

        raw = client[ingest_weather.DB_NAME][ingest_weather.RAW_COLLECTION]
        assert raw.count_documents({}) == 1
        assert raw.find_one()["city"] == "Madrid"

    def test_ingest_fails_loudly_when_nothing_can_be_stored(self):
        """A total outage must exit non-zero instead of looking successful."""
        client = _seeded_db(cities=("Madrid",))
        payloads = {
            "Madrid": {
                "city": "Madrid",
                "latitude": REGISTRY["Madrid"][0],
                "longitude": REGISTRY["Madrid"][1],
            }
        }

        assert _run_ingest(client, payloads) == 1

        raw = client[ingest_weather.DB_NAME][ingest_weather.RAW_COLLECTION]
        assert raw.count_documents({}) == 0

    def test_ingest_refuses_to_run_without_a_registry(self):
        """An empty ``cities`` collection is an explicit error, not a silent no-op."""
        client = mongomock.MongoClient()

        with patch.object(ingest_weather, "MongoClient", return_value=client):
            with patch.dict(os.environ, {"MONGO_URI": "mongodb://localhost:27017"}):
                assert ingest_weather.ingest() == 1


class TestEndToEndOfflinePipeline:
    """Offline smoke test spanning features -> train -> promote -> inference -> verify -> drift."""

    def test_full_mlops_loop_passes_without_cross_stage_schema_drift(self, monkeypatch):
        from datetime import datetime, timedelta, timezone

        import numpy as np

        from pipeline import drift, features, inference, settings, train, verify

        # In-memory GridFS stand-in so mongomock does not need real GridFS chunks.
        class _MemGridOut:
            def __init__(self, data: bytes):
                self._data = data

            def read(self) -> bytes:
                return self._data

        class _MemGridFS:
            def __init__(self):
                self.files: dict = {}

            def put(self, handle, *, _id, filename):
                self.files[_id] = handle.read()

            def get(self, file_id):
                return _MemGridOut(self.files[file_id])

            def exists(self, file_id):
                return file_id in self.files

            def delete(self, file_id):
                self.files.pop(file_id, None)

        client = mongomock.MongoClient()
        db = client[settings.DB_NAME]
        fs = _MemGridFS()
        rng = np.random.default_rng(123)

        # 1. Seed raw_weather: 2 cities x 168 hourly observations (7 days for 24h purge + CQR)
        #    plus an interleaved :15 live observation on the newest hour.
        start = datetime(2026, 5, 1, 0, 0, tzinfo=timezone.utc)
        raw_docs = []
        for city, (lat, lon, elev) in (
            ("Madrid", (40.4168, -3.7038, 667.0)),
            ("Valencia", (39.4699, -0.3763, 15.0)),
        ):
            db[settings.CITIES_COLLECTION].insert_one(
                {"name": city, "latitude": lat, "longitude": lon}
            )
            for h in range(168):
                ts = start + timedelta(hours=h)
                temp = 16.0 + 4.0 * np.sin(2.0 * np.pi * h / 24.0) + 0.03 * h + rng.normal(0, 0.4)
                rain_mm = 1.8 if (h % 9 == 0) else 0.0
                raw_docs.append(
                    {
                        "_id": f"{city}_{int(ts.timestamp())}",
                        "city": city,
                        "timestamp": ts,
                        "source": "live",
                        "payload": {
                            "latitude": lat,
                            "longitude": lon,
                            "utc_offset_seconds": 3600,
                            "elevation": elev,
                            "current": {
                                "temperature_2m": float(temp),
                                "apparent_temperature": float(temp - 0.5),
                                "relative_humidity_2m": float(55.0 + 10.0 * (rain_mm > 0)),
                                "surface_pressure": float(1013.0 - 0.05 * elev + rng.normal(0, 1)),
                                "pressure_msl": float(1015.0 + rng.normal(0, 1)),
                                "dew_point_2m": float(temp - (2.0 if rain_mm > 0 else 8.0)),
                                "wind_speed_10m": 6.0,
                                "wind_direction_10m": 250.0,
                                "wind_gusts_10m": 9.0,
                                "wind_speed_80m": 9.5,
                                "wind_direction_80m": 255.0,
                                "cloud_cover": 80.0 if rain_mm > 0 else 15.0,
                                "precipitation": rain_mm,
                                "rain": rain_mm,
                                "snowfall": 0.0,
                                "visibility": 20000.0,
                                "shortwave_radiation": 250.0,
                                "cape": 50.0 if rain_mm > 0 else 0.0,
                                "weather_code": 61.0 if rain_mm > 0 else 1.0,
                            },
                        },
                    }
                )
        db[settings.RAW_COLLECTION].insert_many(raw_docs)

        # 2. Run real compact base feature stage (exact Phase 2D production path).
        from bson import BSON

        frame = features.extract_weather_data(db[settings.RAW_COLLECTION])
        frame = features.add_local_hour(frame)

        clean = (
            frame.dropna(subset=["city", "timestamp", *features.OBSERVATION_INPUT_COLUMNS])
            .drop_duplicates(subset=["city", "timestamp"], keep="first")
            .pipe(features.add_feature_id)
        )
        compact_docs = features.feature_documents(clean, compact=True)
        # Verify 9x BSON compaction on persisted weather_features documents.
        assert max(len(BSON.encode(doc)) for doc in compact_docs) <= 520
        assert all(
            "target_temp_1h" not in doc and "temperature_lag_1h" not in doc for doc in compact_docs
        )
        db[settings.FEATURES_COLLECTION].insert_many(compact_docs)

        # 3. Train 1h temp (residual + CQR + optional Ridge blend) & rain (Platt calibrated).
        monkeypatch.setattr(train, "GridFS", lambda _db: fs)
        loaded_df = train.load_features(db)
        assert {"solar_elev", "vpd", "theta_e", "upwind_temp_diff", "target_temp_1h"}.issubset(
            loaded_df.columns
        )
        horizon_df = loaded_df.dropna(subset=["target_temp_1h", "target_will_rain_1h"])
        train_df, val_df, test_df, split_meta = train.temporal_split(horizon_df)
        assert split_meta["purge_hours"] == 24

        temp_res = train.train_temperature_prediction_model(
            horizon_df, train_df, val_df, test_df, 1
        )
        rain_res = train.train_rain_prediction_model(horizon_df, train_df, val_df, test_df, 1)

        # Verify P0-1 end-to-end: by_hour_of_day has populated non-zero slices across hours!
        populated_hours = [s for s in temp_res[7]["by_hour_of_day"] if s["n"] > 0]
        assert len(populated_hours) >= 12
        assert temp_res.target_mode == "residual"
        assert temp_res.calibration["method"] == "cqr"
        assert len(rain_res.calibration["reliability_bins"]) == 10

        train.save_model(
            temp_res[0],
            train.model_name("temp", 1, temp_res[1]),
            model_type=temp_res[1],
            target="temperature",
            horizon=1,
            features=temp_res[6],
            metrics=temp_res[3],
            important_features=temp_res[2],
            params=temp_res[4],
            split=split_meta,
            interval=temp_res[5],
            calibration=temp_res.calibration,
            diagnostics=temp_res[7],
            target_mode=temp_res.target_mode,
            quantile_models=temp_res.quantile_models,
            reference_distribution=temp_res.reference_distribution,
            client=client,
        )
        train.save_model(
            rain_res[0],
            train.model_name("rain", 1, rain_res[1]),
            model_type=rain_res[1],
            target="rain",
            horizon=1,
            features=rain_res[6],
            metrics=rain_res[3],
            important_features=rain_res[2],
            params=rain_res[4],
            split=split_meta,
            calibration=rain_res.calibration,
            diagnostics=rain_res[7],
            target_mode=rain_res.target_mode,
            reference_distribution=rain_res.reference_distribution,
            client=client,
        )

        # Promote both models to production.
        db[settings.REGISTRY_COLLECTION].update_many({}, {"$set": {"stage": "production"}})

        # 4. Run real inference loading artifacts from GridFS with SHA-256 verification!
        temp_payload, temp_meta = inference.load_latest_model(db, fs, "temp_prediction_1h")
        rain_payload, rain_meta = inference.load_latest_model(db, fs, "rain_prediction_1h")
        assert temp_payload is not None and rain_payload is not None

        # Score the second-to-last hour via the real 48h bulk tail loader + RAM materialization
        # so verify.py has a matured live target observation 1h later and zero features are missing!
        score_ts = start + timedelta(hours=166)
        needed_cols = set(temp_payload["features"]) | set(rain_payload["features"])
        score_df = inference.load_latest_features(db, needed_cols, now=score_ts)
        assert needed_cols.issubset(score_df.columns)

        pred_out = inference.run_inference(
            temp_payload, rain_payload, score_df, temp_meta, rain_meta, horizon=1
        )
        assert list(pred_out.columns) == inference.output_schema_columns()
        assert len(pred_out) == 2
        assert (pred_out["temp_lower"] <= pred_out["predicted_temperature"]).all()
        assert (pred_out["predicted_temperature"] <= pred_out["temp_upper"]).all()
        assert pred_out["predicted_rain"].between(0.0, 1.0).all()

        for row in pred_out.to_dict("records"):
            doc = {k: inference._mongo_value(v) for k, v in row.items()}
            db[settings.PREDICTIONS_COLLECTION].replace_one({"_id": doc["_id"]}, doc, upsert=True)

        # 5. Run verify scoring both temperature and rain against the real live target hour.
        now_verify = start + timedelta(hours=168)
        monkeypatch.setattr(
            verify,
            "_upsert_batch",
            lambda col, batch, now: (
                sum(
                    (
                        0
                        if col.update_one(
                            {"_id": d["_id"]}, verify._error_update(d, now), upsert=True
                        ).upserted_id
                        is None
                        else 1
                    )
                    for d in batch
                ),
                0,
            ),
        )
        v_res = verify.verify_predictions(db, now=now_verify)
        assert v_res["stats"]["scored"] == 2
        assert v_res["stats"]["rain_scored"] == 2
        assert v_res["metrics"]["horizons"][1]["7d"]["rain_n"] == 2
        # Compact prediction_errors schema (~360 B with scored_at).
        for err_doc in db[settings.PREDICTION_ERRORS_COLLECTION].find({}):
            assert len(BSON.encode(err_doc)) <= 380

        # 6. Run online drift check persisting into drift_reports.
        d_report = drift.run_drift_check(
            db, serving_window_days=2, reference_window_days=7, now=now_verify
        )
        assert db[settings.DRIFT_REPORTS_COLLECTION].count_documents({}) == 1
        assert set(d_report["features"]) == set(drift.CORE_DRIFT_FEATURES)
