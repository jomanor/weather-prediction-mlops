"""Tests for benchmark valid-time/horizon fix, enriched map/stations, and MLOps telemetry APIs."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from app.repositories.model_repo import ModelRepository, get_model_repo, model_from_doc
from app.repositories.prediction_repo import PredictionRepository, get_prediction_repo
from app.repositories.weather_repo import WeatherRepository, get_weather_repo
from app.schemas.city import City
from app.schemas.predictions import Prediction
from app.schemas.weather import CurrentWeather
from app.services.benchmark import BenchmarkService
from tests.fakes import (
    FakeAemetService,
    FakeCityRepository,
    FakeMongoCollection,
    FakeMongoDb,
    FakePredictionRepository,
    FakeWeatherRepository,
)

UTC = timezone.utc


# ---------------------------------------------------------------------------
# Benchmark: multi-horizon isolation + valid-time alignment + bulk + registry
# ---------------------------------------------------------------------------


async def test_benchmark_valid_time_alignment_and_multi_horizon_isolation():
    now = datetime(2026, 12, 17, 12, 0, tzinfo=UTC)
    observations = [
        CurrentWeather(city="Madrid", temperature=10.0, observed_at=now - timedelta(hours=6)),
        CurrentWeather(city="Madrid", temperature=18.0, observed_at=now),
    ]
    # Both h=1 and h=6 forecasts issued at 06:00 (now - 6h).
    # - h=6 forecast (18.5) targets 12:00 (now) -> matches observed 18.0 (residual +0.5).
    # - h=1 forecast (99.0) issued at 06:00 targets 07:00 and MUST NOT collide with h=6!
    predictions = [
        Prediction(
            city="Madrid",
            source_timestamp=now - timedelta(hours=6),
            prediction_timestamp=now - timedelta(hours=6),
            horizon_hours=6,
            predicted_temperature=18.5,
        ),
        Prediction(
            city="Madrid",
            source_timestamp=now - timedelta(hours=6),
            prediction_timestamp=now - timedelta(hours=6),
            horizon_hours=1,
            predicted_temperature=99.0,
        ),
        Prediction(
            city="Madrid",
            source_timestamp=now - timedelta(hours=1),
            prediction_timestamp=now - timedelta(hours=1),
            horizon_hours=1,
            predicted_temperature=17.6,
        ),
    ]
    weather_repo = FakeWeatherRepository(observations)
    pred_repo = FakePredictionRepository(predictions)
    service = BenchmarkService(weather_repo, pred_repo, FakeAemetService(configured=False))

    res_6h = await service.city_benchmark("Madrid", hours=12, now=now, horizon=6)
    by_ts_6 = {point.timestamp: point for point in res_6h.series}
    # Target 12:00 receives the h=6 forecast (18.5), while origin 06:00 has model=None.
    assert by_ts_6[now - timedelta(hours=6)].model is None
    assert by_ts_6[now].model == 18.5
    assert by_ts_6[now].residual_model == 0.5
    assert res_6h.metrics.model.n == 1
    assert res_6h.metrics.model.mae == 0.5

    res_1h = await service.city_benchmark("Madrid", hours=12, now=now, horizon=1)
    by_ts_1 = {point.timestamp: point for point in res_1h.series}
    assert by_ts_1[now].model == 17.6
    assert by_ts_1[now].residual_model == -0.4
    assert by_ts_1[now - timedelta(hours=5)].model == 99.0  # 06:00 + 1h = 07:00


async def test_benchmark_summary_uses_registry_and_bulk_queries_excluding_deleted_station():
    now = datetime(2026, 12, 17, 12, 0, tzinfo=UTC)
    observations = [
        CurrentWeather(city="Madrid", temperature=18.0, observed_at=now),
        CurrentWeather(city="Pasadena", temperature=25.0, observed_at=now),  # deleted station!
    ]
    predictions = [
        Prediction(
            city="Madrid",
            source_timestamp=now - timedelta(hours=1),
            prediction_timestamp=now,
            horizon_hours=1,
            predicted_temperature=18.3,
        ),
        Prediction(
            city="Pasadena",
            source_timestamp=now - timedelta(hours=1),
            prediction_timestamp=now,
            horizon_hours=1,
            predicted_temperature=24.0,
        ),
    ]
    weather_repo = FakeWeatherRepository(observations)
    pred_repo = FakePredictionRepository(predictions)
    city_repo = FakeCityRepository(
        [City(name="Madrid", country="ES", latitude=40.4168, longitude=-3.7038)]
    )
    aemet = FakeAemetService(configured=False)
    service = BenchmarkService(weather_repo, pred_repo, aemet, city_repo)

    summary = await service.summary(hours=24, now=now, horizon=1)

    assert [entry.city for entry in summary.cities] == ["Madrid"]
    assert summary.cities[0].model.mae == 0.3
    # Proves bulk queries ran instead of N+1 per-city find_range calls.
    assert weather_repo.calls == ["find_many_in_range"]
    assert pred_repo.calls == ["find_many_in_range"]
    assert aemet.calls == ["Madrid"]


async def test_benchmark_routes_support_horizon_param_and_http_cache(client, weather_repo):
    first = await client.get("/api/v1/benchmark", params={"hours": 24, "horizon": 1})
    assert first.status_code == 200
    assert "etag" in first.headers
    assert "max-age=300" in first.headers["cache-control"]

    cached_304 = await client.get(
        "/api/v1/benchmark",
        params={"hours": 24, "horizon": 1},
        headers={"If-None-Match": first.headers["etag"]},
    )
    assert cached_304.status_code == 304
    assert weather_repo.calls.count("find_many_in_range") == 1

    # Invalid horizon rejected cleanly with 422.
    bad = await client.get("/api/v1/benchmark/Madrid", params={"horizon": 25})
    assert bad.status_code == 422


# ---------------------------------------------------------------------------
# Enriched GET /api/v1/map/stations
# ---------------------------------------------------------------------------


async def test_map_stations_enriches_synoptic_and_ml_properties_with_horizon(client, app, now):
    raw_docs = [
        {
            "city": "Madrid",
            "timestamp": now,
            "payload": {
                "latitude": 40.4168,
                "longitude": -3.7038,
                "current": {
                    "temperature_2m": 20.0,
                    "surface_pressure": 1016.5,
                    "cloud_cover": 45.0,
                    "relative_humidity_2m": 55.0,
                    "wind_speed_10m": 5.0,
                    "wind_direction_10m": 180.0,
                    "precipitation": 0.0,
                    "weather_code": 2,
                    "is_day": 1,
                },
            },
        },
        {
            "city": "Pasadena",  # deleted from registry -> must NOT appear on map!
            "timestamp": now,
            "payload": {
                "latitude": 34.14,
                "longitude": -118.14,
                "current": {"temperature_2m": 26.0},
            },
        },
    ]
    pred_docs = [
        {
            "city": "Madrid",
            "source_timestamp": now - timedelta(hours=1),
            "prediction_timestamp": now,
            "horizon_hours": 3,
            "predicted_temperature": 21.8,
            "predicted_rain": 0.12,
            "temp_lower": 19.9,
            "temp_upper": 23.7,
            "temp_model_name": "temp_prediction_3h_HistGradientBoostingRegressor",
            "temp_model_version": "20261217_020000",
        }
    ]
    cities_coll = FakeMongoCollection([{"name": "Madrid", "name_key": "madrid"}])
    db = FakeMongoDb(
        raw_weather=FakeMongoCollection(raw_docs),
        weather_predictions=FakeMongoCollection(pred_docs),
        cities=cities_coll,
    )
    app.dependency_overrides[get_weather_repo] = lambda: WeatherRepository(db)
    app.dependency_overrides[get_prediction_repo] = lambda: PredictionRepository(db)

    res = await client.get("/api/v1/map/stations", params={"horizon": 3})

    assert res.status_code == 200
    assert int(res.headers["x-data-age-seconds"]) >= 0
    body = res.json()
    assert len(body["features"]) == 1
    feature = body["features"][0]
    assert feature["geometry"] == {"type": "Point", "coordinates": [-3.7038, 40.4168]}
    props = feature["properties"]
    assert props["city"] == "Madrid"
    assert props["pressure"] == 1016.5
    assert props["cloud_cover"] == 45.0
    assert props["predicted_temperature"] == 21.8
    assert props["predicted_rain"] == 0.12
    assert props["temp_lower"] == 19.9
    assert props["temp_upper"] == 23.7
    assert props["prediction_delta"] == 1.8
    assert props["prediction_horizon"] == 3
    assert props["prediction_stale"] is False
    assert props["model_name"] == "temp_prediction_3h_HistGradientBoostingRegressor"
    assert props["model_version"] == "20261217_020000"


# ---------------------------------------------------------------------------
# ModelRegistry: never truncate production models + enriched ModelInfo fields
# ---------------------------------------------------------------------------


async def test_list_models_never_truncates_production_models_past_100_docs():
    base_time = datetime(2026, 12, 17, 10, 0, tzinfo=UTC)
    docs = []
    # 115 newer staging/superseded rain models that would otherwise crowd out older prod models.
    for index in range(115):
        docs.append(
            {
                "_id": f"hist-{index}",
                "model_name": f"rain_prediction_1h_RandomForest_{index:03d}",
                "timestamp": base_time - timedelta(minutes=index),
                "stage": "staging" if index % 2 == 0 else "superseded",
            }
        )
    # 5 older production models for temp_prediction_24h_*.
    for h in (1, 3, 6, 12, 24):
        docs.append(
            {
                "_id": f"prod-{h}",
                "model_name": f"temp_prediction_{h}h_ElasticNet",
                "timestamp": base_time - timedelta(days=30),
                "stage": "production",
            }
        )
    db = FakeMongoDb(model_registry=FakeMongoCollection(docs))

    models = await ModelRepository(db).list_models(limit=100)

    assert len(models) == 100
    # First 5 entries MUST be the 5 production champions (including 24h!).
    assert [m.stage for m in models[:5]] == ["production"] * 5
    assert "temp_prediction_24h_ElasticNet" in {m.name for m in models[:5]}
    # Next come staging before superseded.
    stages_after_prod = [m.stage for m in models[5:]]
    first_superseded = stages_after_prod.index("superseded")
    assert all(stage == "staging" for stage in stages_after_prod[:first_superseded])


def test_model_from_doc_maps_all_enriched_mlops_fields_safely():
    ts = datetime(2026, 12, 15, 6, 0, tzinfo=UTC)
    promoted_at = datetime(2026, 12, 15, 7, 30, tzinfo=UTC)
    doc = {
        "model_name": "temp_prediction_6h_HistGradientBoostingRegressor",
        "model_type": "HistGradientBoostingRegressor",
        "artifact_format": "joblib-v1",
        "version": "20261215_060000",
        "timestamp": ts,
        "stage": "production",
        "metrics": {"rmse": 1.32, "n_test": 11680},
        "feature_importance": [
            {"name": "temperature", "importance": 0.42},
            {"name": "pressure_change_3h", "importance": 0.19},
            {"name": "broken", "importance": float("nan")},
        ],
        "params": {"max_depth": 6, "learning_rate": 0.05, "bad": float("inf")},
        "data_snapshot": {
            "rows": 58400,
            "from": "2026-06-15T00:00:00Z",
            "to": "2026-12-15T00:00:00Z",
            "cities": 14,
            "features": ["temperature", "humidity", "pressure"],
        },
        "lineage": {"artifact_sha256": "deadbeef", "artifact_bytes": 412800},
        "promoted_at": promoted_at,
        "promoted_by": "ops-bot",
        "calibration": {"method": "cqr", "level": 0.8, "coverage": 0.81, "avg_width": 3.1},
    }

    full = model_from_doc(doc, slim=False)
    slim = model_from_doc(doc, slim=True)
    assert full is not None and slim is not None

    assert full.model_type == "HistGradientBoostingRegressor"
    assert full.artifact_format == "joblib-v1"
    assert full.metrics is not None and full.metrics.n_test == 11680
    assert full.feature_importance == {"temperature": 0.42, "pressure_change_3h": 0.19}
    assert full.params == {"max_depth": 6, "learning_rate": 0.05, "bad": None}
    assert full.data_snapshot is not None
    assert full.data_snapshot.rows == 58400
    assert full.data_snapshot.from_ts == "2026-06-15T00:00:00Z"
    assert full.data_snapshot.city_count == 14
    assert full.data_snapshot.cities is None  # int converted to city_count safely
    assert full.data_snapshot.feature_count == 3
    assert full.data_snapshot.features == ["temperature", "humidity", "pressure"]
    assert slim.data_snapshot is not None and slim.data_snapshot.features is None
    assert full.lineage is not None and full.lineage.artifact_sha256 == "deadbeef"
    assert full.promotion is not None
    assert full.promotion.promoted_at == promoted_at
    assert full.promotion.promoted_by == "ops-bot"
    assert full.calibration is not None and full.calibration.method == "cqr"


# ---------------------------------------------------------------------------
# New MLOps Endpoints: /models/verification, /models/shadow, /models/drift
# ---------------------------------------------------------------------------


async def test_models_verification_shadow_and_drift_endpoints_with_data(client, app):
    now = datetime.now(timezone.utc).replace(microsecond=0)
    errors_coll = FakeMongoCollection(
        [
            {
                "city": "Madrid",
                "horizon_hours": 1,
                "target_timestamp": now - timedelta(hours=2),
                "error": 1.0,
                "persistence_error": 2.0,
                "lower": 18.0,
                "upper": 22.0,
                "covered": True,
                "interval_level": 0.8,
                "brier_error": 0.04,
            },
            {
                "city": "Madrid",
                "horizon_hours": 1,
                "target_timestamp": now - timedelta(hours=1),
                "error": -1.0,
                "persistence_error": -2.0,
                "lower": 19.0,
                "upper": 21.0,
                "covered": False,
                "interval_level": 0.8,
                "brier_error": 0.06,
            },
            {
                "city": "Barcelona",
                "horizon_hours": 6,
                "target_timestamp": now - timedelta(days=1),
                "error": 2.0,
                "persistence_error": 4.0,
                "lower": 15.0,
                "upper": 21.0,
                "covered": True,
                "interval_level": 0.8,
            },
        ]
    )
    shadow_coll = FakeMongoCollection(
        [
            {
                "target": "temperature",
                "horizon_hours": 1,
                "production_model_name": "temp_prediction_1h_ElasticNet",
                "production_model_version": "20261210_020000",
                "shadow_model_name": "temp_prediction_1h_HistGradientBoostingRegressor",
                "shadow_model_version": "20261217_020000",
                "n_samples": 14,
                "temp_abs_delta_mean": 0.25,
                "temp_abs_delta_max": 0.62,
                "last_source_timestamp": now - timedelta(hours=1),
                "updated_at": now,
            },
            {
                "target": "rain",
                "horizon_hours": 1,
                "production_model_name": "rain_prediction_1h_RandomForest",
                "production_model_version": "20261210_020000",
                "shadow_model_name": "rain_prediction_1h_HistGradientBoostingClassifier",
                "shadow_model_version": "20261217_020000",
                "n_samples": 14,
                "rain_prob_delta_mean": 0.03,
                "rain_disagreement_rate": 0.07,
                "last_source_timestamp": now - timedelta(hours=1),
                "updated_at": now - timedelta(minutes=5),
            },
        ]
    )
    drift_coll = FakeMongoCollection(
        [
            {
                "generated_at": now,
                "window_days": 7,
                "features": {
                    "temperature": {
                        "psi": 0.14,
                        "ks_stat": 0.09,
                        "ks_pvalue": 0.08,
                        "wasserstein": 1.1,
                    },
                    "pressure_msl": {"psi": 0.04, "ks_stat": 0.03, "wasserstein": 0.7},
                },
            }
        ]
    )
    registry_coll = FakeMongoCollection(
        [
            {
                "model_name": "temp_prediction_1h_ElasticNet",
                "version": "20261210_020000",
                "stage": "production",
                "timestamp": now - timedelta(days=5),
                "diagnostics": {
                    "drift_psi": {"temperature": 0.08, "humidity": 0.29, "wind_speed": 0.05}
                },
            }
        ]
    )
    db = FakeMongoDb(
        model_registry=registry_coll,
        prediction_errors=errors_coll,
        model_shadow=shadow_coll,
        drift_reports=drift_coll,
    )
    app.dependency_overrides[get_model_repo] = lambda: ModelRepository(db)

    # 1. /models/verification
    ver = await client.get("/api/v1/models/verification", params={"days": 30})
    assert ver.status_code == 200
    assert "etag" in ver.headers
    vbody = ver.json()
    assert vbody["overall"]["n_samples"] == 3
    assert (
        vbody["overall"]["skill_score"] == 0.5
    )  # model abs err sum=4 vs persistence abs err sum=8
    assert vbody["overall"]["interval_n"] == 3
    assert vbody["overall"]["interval_coverage"] == round(2 / 3, 4)
    assert vbody["overall"]["rain_n"] == 2
    assert vbody["overall"]["rain_brier"] == 0.05
    assert [h["horizon_hours"] for h in vbody["by_horizon"]] == [1, 6]
    assert [c["city"] for c in vbody["by_city"]] == ["Barcelona", "Madrid"]
    assert len(vbody["recent_trend"]) >= 1

    # Filtered verification (horizon + city) and legacy /api alias
    ver_filtered = await client.get(
        "/api/models/verification", params={"days": 30, "horizon": 1, "city": "Madrid"}
    )
    assert ver_filtered.status_code == 200
    assert ver_filtered.json()["overall"]["n_samples"] == 2
    assert ver_filtered.json()["overall"]["bias"] == 0.0

    # 2. /models/shadow
    sh = await client.get("/api/v1/models/shadow", params={"limit": 10})
    assert sh.status_code == 200
    sbody = sh.json()
    assert sbody["count"] == 2
    assert sbody["summary"]["total_pairs"] == 2
    assert sbody["summary"]["total_samples"] == 28
    assert sbody["summary"]["mean_temp_abs_delta"] == 0.25
    assert sbody["summary"]["max_temp_abs_delta"] == 0.62
    assert sbody["summary"]["mean_rain_prob_delta"] == 0.03
    assert sbody["summary"]["mean_rain_disagreement_rate"] == 0.07

    # 3. /models/drift (merges live report + production registry PSI)
    dr = await client.get("/api/v1/models/drift")
    assert dr.status_code == 200
    dbody = dr.json()
    assert dbody["has_live_report"] is True
    assert dbody["status"] == "drift"  # humidity PSI 0.29 >= 0.25
    assert dbody["max_psi"] == 0.29
    feat_map = {item["feature"]: item for item in dbody["features"]}
    # Live report wins for temperature (carrying KS & Wasserstein), registry adds humidity!
    assert feat_map["temperature"]["source"] == "live_report"
    assert feat_map["temperature"]["psi"] == 0.14
    assert feat_map["temperature"]["ks_stat"] == 0.09
    assert feat_map["temperature"]["wasserstein"] == 1.1
    assert feat_map["humidity"]["source"] == "production_registry"
    assert feat_map["humidity"]["psi"] == 0.29
    assert feat_map["humidity"]["status"] == "drift"
    assert len(dbody["production_models"]) == 1


async def test_mlops_endpoints_handle_empty_collections_gracefully(client, app):
    empty_db = FakeMongoDb(model_registry=FakeMongoCollection([]))
    app.dependency_overrides[get_model_repo] = lambda: ModelRepository(empty_db)

    ver = await client.get("/api/v1/models/verification")
    assert ver.status_code == 200
    assert ver.json()["overall"]["n_samples"] == 0
    assert ver.json()["by_horizon"] == []
    assert ver.json()["by_city"] == []
    assert ver.json()["recent_trend"] == []

    sh = await client.get("/api/v1/models/shadow")
    assert sh.status_code == 200
    assert sh.json()["count"] == 0
    assert sh.json()["comparisons"] == []

    dr = await client.get("/api/v1/models/drift")
    assert dr.status_code == 200
    assert dr.json()["status"] == "unknown"
    assert dr.json()["has_live_report"] is False
    assert dr.json()["features"] == []
    assert dr.json()["production_models"] == []


async def test_models_drift_falls_back_to_production_registry_when_no_live_report(client, app):
    now = datetime.now(timezone.utc)
    db = FakeMongoDb(
        model_registry=FakeMongoCollection(
            [
                {
                    "model_name": "temp_prediction_1h_ElasticNet",
                    "stage": "production",
                    "timestamp": now,
                    "diagnostics": {"drift_psi": {"temperature": 0.12, "pressure": 0.03}},
                }
            ]
        )
    )
    app.dependency_overrides[get_model_repo] = lambda: ModelRepository(db)

    res = await client.get("/api/v1/models/drift")
    assert res.status_code == 200
    body = res.json()
    assert body["has_live_report"] is False
    assert body["live_report"] is None
    assert body["status"] == "warn"
    assert body["max_psi"] == 0.12
    assert [f["feature"] for f in body["features"]] == ["temperature", "pressure"]
