"""Tests for upstream resilience, 2000ms SLO bucket, Prometheus metrics, and Mongo indexes."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from app.core.config import Settings
from app.core.metrics import RequestMetrics
from app.core.resilience import CircuitBreaker
from app.db import mongo as mongo_module
from app.db.mongo import INDEXES, OBSOLETE_INDEXES, TTL_INDEXES, UNIQUE_INDEXES, ensure_indexes
from app.services.aemet import AemetService, validate_datos_url
from app.services.air_traffic import (
    AirTrafficService,
    AirTrafficUnavailable,
    BBox,
    get_air_traffic_service,
)
from app.services.geo import GeocodingError, GeocodingService

# ---------------------------------------------------------------------------
# AEMET SSRF allowlist, sanitization, single-flight, and circuit breaker
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        None,
        "http://opendata.aemet.es/datos/123",
        "https://evil.example/datos/123",
        "https://169.254.169.254/latest/meta-data",
        "https://user:pass@opendata.aemet.es/datos/123",
        "https://opendata.aemet.es.evil.test/datos",
    ],
)
def test_aemet_validate_datos_url_rejects_untrusted_or_non_https(bad_url):
    with pytest.raises(RuntimeError):
        validate_datos_url(bad_url, base_url="https://opendata.aemet.es/opendata/api")


def test_aemet_validate_datos_url_accepts_aemet_https():
    url = "https://opendata.aemet.es/opendata/sh/abc123"
    assert validate_datos_url(url, base_url="https://opendata.aemet.es/opendata/api") == url


async def test_aemet_sanitizes_httpx_errors_and_never_leaks_urls_or_keys():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(
            "failed connecting to https://opendata.aemet.es/secret?api_key=TOPSECRET_KEY",
            request=request,
        )

    service = AemetService(
        Settings(
            _env_file=None,
            aemet_api_key="TOPSECRET_KEY",
            aemet_retries=1,
            aemet_backoff_seconds=0.0,
        ),
        transport=httpx.MockTransport(handler),
    )
    try:
        forecast = await service.forecast("Madrid")
    finally:
        await service.aclose()

    assert forecast.available is False
    assert forecast.error is not None
    assert "TOPSECRET_KEY" not in forecast.error
    assert "https://" not in forecast.error


async def test_aemet_single_flight_and_circuit_breaker():
    calls = 0

    def failing_handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503, text="down")

    service = AemetService(
        Settings(_env_file=None, aemet_api_key="k", aemet_retries=1, aemet_backoff_seconds=0.0),
        transport=httpx.MockTransport(failing_handler),
    )
    try:
        # 3 consecutive failures open the circuit breaker.
        for _ in range(3):
            res = await service.forecast("Madrid")
            assert res.available is False
        assert calls == 3
        assert service.circuit_status()["state"] == "open"

        # 4th call fails fast without touching upstream transport.
        fast_fail = await service.forecast("Barcelona")
        assert fast_fail.available is False
        assert "circuit open" in (fast_fail.error or "")
        assert calls == 3
    finally:
        await service.aclose()


async def test_aemet_single_flight_coalesces_concurrent_city_requests():
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.01)
        if "municipio/horaria" in str(request.url):
            return httpx.Response(
                200,
                json={"estado": 200, "datos": "https://opendata.aemet.es/datos/28079"},
            )
        return httpx.Response(
            200,
            json=[
                {
                    "elaborado": "2026-09-23T06:00:00",
                    "prediccion": {
                        "dia": [
                            {
                                "fecha": "2026-09-23T00:00:00",
                                "temperatura": [{"periodo": "07", "value": "20"}],
                            }
                        ]
                    },
                }
            ],
        )

    service = AemetService(
        Settings(_env_file=None, aemet_api_key="k", aemet_retries=1, aemet_backoff_seconds=0.0),
        transport=httpx.MockTransport(handler),
    )
    try:
        results = await asyncio.gather(*(service.forecast("Madrid") for _ in range(4)))
    finally:
        await service.aclose()

    assert all(r.available for r in results)
    assert calls == 2  # 1 metadata + 1 datos shared across 4 concurrent callers


def test_circuit_breaker_release_half_open_clears_inflight_probe_slot():
    clock = {"now": 100.0}
    breaker = CircuitBreaker(failure_threshold=1, cooldown_seconds=10.0, clock=lambda: clock["now"])

    breaker.record_failure()
    assert breaker.state() == "open"
    assert breaker.allow_request() is False

    clock["now"] += 15.0
    assert breaker.state() == "half_open"
    assert breaker.allow_request() is True
    assert breaker.allow_request() is False  # probe already in flight

    breaker.release_half_open()
    assert breaker.state() == "half_open"
    assert breaker.allow_request() is True  # slot released, fresh probe permitted
    breaker.record_success()
    assert breaker.state() == "closed"


async def test_aemet_half_open_recovers_after_non_transient_error_and_cancellation():
    clock = {"now": 100.0}
    phase = {"mode": "fail_503"}
    hang_started = asyncio.Event()
    hang_gate = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        mode = phase["mode"]
        if mode == "fail_503":
            return httpx.Response(503, text="down")
        if mode == "estado_401":
            return httpx.Response(200, json={"estado": 401, "descripcion": "API key invalida"})
        if mode == "http_400":
            return httpx.Response(400, text="bad request")
        if mode == "hang":
            hang_started.set()
            await hang_gate.wait()
            return httpx.Response(500)
        if "municipio/horaria" in str(request.url):
            return httpx.Response(
                200, json={"estado": 200, "datos": "https://opendata.aemet.es/datos/28079"}
            )
        return httpx.Response(
            200,
            json=[
                {
                    "elaborado": "2026-09-23T06:00:00",
                    "prediccion": {
                        "dia": [
                            {
                                "fecha": "2026-09-23T00:00:00",
                                "temperatura": [{"periodo": "07", "value": "21"}],
                            }
                        ]
                    },
                }
            ],
        )

    service = AemetService(
        Settings(_env_file=None, aemet_api_key="k", aemet_retries=1, aemet_backoff_seconds=0.0),
        transport=httpx.MockTransport(handler),
    )
    service._breaker = CircuitBreaker(
        failure_threshold=1, cooldown_seconds=10.0, clock=lambda: clock["now"]
    )
    try:
        # Open the breaker, then advance past cooldown into half_open.
        assert (await service.forecast("Madrid")).available is False
        assert service.circuit_status()["state"] == "open"
        clock["now"] += 15.0
        assert service.circuit_status()["state"] == "half_open"

        # 1. Non-transient AEMET estado=401 must release the half-open slot.
        phase["mode"] = "estado_401"
        err_401 = await service.forecast("Madrid")
        assert err_401.available is False
        assert "estado=401" in (err_401.error or "")

        # 2. Non-transient HTTP 400 must also release the half-open slot.
        phase["mode"] = "http_400"
        err_400 = await service.forecast("Madrid")
        assert err_400.available is False
        assert "HTTP 400" in (err_400.error or "")

        # 3. Cancelled half-open probe must release the slot and clear inflight.
        phase["mode"] = "hang"
        probe_task = asyncio.create_task(service.forecast("Madrid"))
        await hang_started.wait()
        inflight = service._inflight["Madrid"]
        inflight.cancel()
        with pytest.raises(asyncio.CancelledError):
            await probe_task
        assert "Madrid" not in service._inflight

        # 4. Subsequent healthy call succeeds and closes the circuit!
        phase["mode"] = "ok"
        recovered = await service.forecast("Madrid")
        assert recovered.available is True
        assert service.circuit_status()["state"] == "closed"
    finally:
        await service.aclose()


async def test_aemet_half_open_coalesces_concurrent_city_callers():
    clock = {"now": 100.0}
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.01)
        if "municipio/horaria" in str(request.url):
            return httpx.Response(
                200, json={"estado": 200, "datos": "https://opendata.aemet.es/datos/28079"}
            )
        return httpx.Response(
            200,
            json=[
                {
                    "elaborado": "2026-09-23T06:00:00",
                    "prediccion": {
                        "dia": [
                            {
                                "fecha": "2026-09-23T00:00:00",
                                "temperatura": [{"periodo": "07", "value": "19"}],
                            }
                        ]
                    },
                }
            ],
        )

    service = AemetService(
        Settings(_env_file=None, aemet_api_key="k", aemet_retries=1, aemet_backoff_seconds=0.0),
        transport=httpx.MockTransport(handler),
    )
    service._breaker = CircuitBreaker(
        failure_threshold=1, cooldown_seconds=10.0, clock=lambda: clock["now"]
    )
    service._breaker.record_failure()
    clock["now"] += 15.0
    assert service.circuit_status()["state"] == "half_open"

    try:
        # Concurrent callers for the same city coalesce onto the single half-open
        # inflight probe rather than failing fast with "circuit open".
        results = await asyncio.gather(*(service.forecast("Madrid") for _ in range(3)))
    finally:
        await service.aclose()

    assert all(r.available for r in results)
    assert calls == 2
    assert service.circuit_status()["state"] == "closed"


# ---------------------------------------------------------------------------
# Geo sanitization + OpenSky 429 Retry-After cooldown
# ---------------------------------------------------------------------------


async def test_geo_error_message_never_leaks_raw_upstream_url():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(
            "connect failed for https://geocoding-api.open-meteo.com/v1/search?name=SECRET"
        )

    service = GeocodingService(
        Settings(_env_file=None, geo_timeout_seconds=1.0),
        transport=httpx.MockTransport(handler),
    )
    try:
        with pytest.raises(GeocodingError) as exc_info:
            await service.search("SECRET")
    finally:
        await service.aclose()

    assert "https://" not in str(exc_info.value)
    assert "SECRET" not in str(exc_info.value)


async def test_opensky_429_respects_retry_after_cooldown_and_propagates_header(client, app):
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            429,
            headers={"X-Rate-Limit-Retry-After-Seconds": "45"},
            json={"error": "rate limited"},
        )

    service = AirTrafficService(
        Settings(
            _env_file=None,
            air_traffic_timeout_seconds=1.0,
            air_traffic_provider="opensky",
        ),
        transport=httpx.MockTransport(handler),
    )
    app.dependency_overrides[get_air_traffic_service] = lambda: service

    first = await client.get("/api/v1/map/aircraft", params={"bbox": "-4.0,39.0,-3.0,40.0"})
    assert first.status_code == 503
    assert first.headers["retry-after"] == "45"
    assert calls == 1
    assert service.circuit_status()["state"] == "open"

    # Second call during cooldown fails fast with Retry-After without hitting OpenSky.
    second = await client.get("/api/v1/map/aircraft", params={"bbox": "-5.0,39.0,-4.0,40.0"})
    assert second.status_code == 503
    assert int(second.headers["retry-after"]) >= 1
    assert calls == 1


async def test_opensky_half_open_recovers_after_4xx_invalid_payload_and_cancellation():
    clock = {"now": 100.0}
    phase = {"mode": "429"}
    hang_started = asyncio.Event()
    hang_gate = asyncio.Event()
    bbox = BBox(min_lon=-4.0, min_lat=39.0, max_lon=-3.0, max_lat=40.0)

    async def handler(request: httpx.Request) -> httpx.Response:
        mode = phase["mode"]
        if mode == "429":
            return httpx.Response(429, headers={"Retry-After": "10"})
        if mode == "400":
            return httpx.Response(400, text="bad bbox")
        if mode == "bad_json":
            return httpx.Response(200, text="not-json{{{")
        if mode == "hang":
            hang_started.set()
            await hang_gate.wait()
            return httpx.Response(500)
        return httpx.Response(200, json={"time": 1700000000, "states": []})

    service = AirTrafficService(
        Settings(
            _env_file=None,
            air_traffic_timeout_seconds=1.0,
            air_traffic_provider="opensky",
        ),
        transport=httpx.MockTransport(handler),
    )
    service._breaker = CircuitBreaker(
        failure_threshold=1, cooldown_seconds=10.0, clock=lambda: clock["now"]
    )
    try:
        # Open via 429, advance past cooldown into half_open.
        with pytest.raises(AirTrafficUnavailable) as exc_429:
            await service.collect(bbox)
        assert exc_429.value.reason == "rate_limited"
        clock["now"] += 15.0
        assert service.circuit_status()["state"] == "half_open"

        # 1. HTTP 400 ("rejected") must release half-open slot.
        phase["mode"] = "400"
        with pytest.raises(AirTrafficUnavailable) as exc_400:
            await service.collect(bbox)
        assert exc_400.value.reason == "rejected"

        # 2. Invalid JSON payload ("invalid_payload") must release half-open slot.
        phase["mode"] = "bad_json"
        with pytest.raises(AirTrafficUnavailable) as exc_bad:
            await service.collect(bbox)
        assert exc_bad.value.reason == "invalid_payload"

        # 3. Cancelled half-open probe must release half-open slot.
        phase["mode"] = "hang"
        probe_task = asyncio.create_task(service.collect(bbox))
        await hang_started.wait()
        probe_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await probe_task

        # 4. Subsequent healthy call succeeds and closes the circuit!
        phase["mode"] = "ok"
        collection = await service.collect(bbox)
        assert collection.source == "opensky"
        assert collection.aircraft == []
        assert service.circuit_status()["state"] == "closed"
    finally:
        await service.aclose()


# ---------------------------------------------------------------------------
# Metrics: 2000ms SLO bucket precision + Prometheus exposition
# ---------------------------------------------------------------------------


def test_metrics_slo_2000ms_bucket_is_exact():
    for sample_ms, expected_p95, expected_met in (
        (1500.0, 1500.0, True),
        (1999.0, 2000.0, True),
        (2000.0, 2000.0, True),
        (2001.0, 2500.0, False),
    ):
        recorder = RequestMetrics(mount_prefixes=("/api/v1", "/api"))
        for _ in range(20):
            recorder.record(
                method="GET",
                route="/api/v1/weather/current",
                status_code=200,
                duration_ms=sample_ms,
                cache_hit=False,
            )
        slo = recorder.snapshot()["slo"]
        assert slo["p95_ms"] == expected_p95
        assert slo["met"] is expected_met


async def test_metrics_prometheus_text_exposition_via_accept_and_query(client, app):
    app.state.index_status = {"ok": True, "error": None}
    await client.get("/api/v1/cities")
    await client.get("/api/v1/cities")  # cache hit

    by_header = await client.get("/api/v1/metrics", headers={"Accept": "text/plain"})
    by_query = await client.get("/api/v1/metrics", params={"format": "prometheus"})

    for res in (by_header, by_query):
        assert res.status_code == 200
        assert res.headers["content-type"].startswith("text/plain")
        assert res.headers["cache-control"] == "no-store"
        text = res.text
        assert "# TYPE weather_api_requests_total counter" in text
        assert 'weather_api_request_duration_ms_bucket{le="2000"}' in text
        assert 'weather_api_cache_hits_total{pool="core"}' in text
        assert 'weather_api_cache_misses_total{pool="core"}' in text
        assert "weather_api_slo_met 1" in text
        assert "weather_api_db_indexes_ok 1" in text


# ---------------------------------------------------------------------------
# MongoDB create_client & ensure_indexes
# ---------------------------------------------------------------------------


def test_create_client_configures_timeouts_and_pool_bounds(monkeypatch):
    captured: dict = {}

    def fake_motor_client(uri, **kwargs):
        captured["uri"] = uri
        captured["kwargs"] = kwargs
        return object()

    monkeypatch.setattr(mongo_module, "AsyncIOMotorClient", fake_motor_client)
    settings = Settings(
        _env_file=None,
        mongo_uri="mongodb://atlas.test:27017",
        mongo_timeout_ms=4000,
        mongo_socket_timeout_ms=12000,
        mongo_max_pool_size=8,
    )
    mongo_module.create_client(settings)

    assert captured["uri"] == "mongodb://atlas.test:27017"
    assert captured["kwargs"] == {
        "serverSelectionTimeoutMS": 4000,
        "connectTimeoutMS": 4000,
        "socketTimeoutMS": 12000,
        "maxPoolSize": 8,
        "maxIdleTimeMS": 60_000,
        "retryReads": True,
        "tz_aware": True,
    }


class _IndexCollection:
    def __init__(self, name: str, existing: dict | None = None) -> None:
        self.name = name
        self._existing = dict(existing or {})
        self.created: list[tuple[list, dict]] = []
        self.dropped: list[str] = []
        self.commands: list[dict] = []
        self.database = self

    async def index_information(self):
        return self._existing

    async def create_index(self, spec, **kwargs):
        self.created.append((spec, kwargs))
        return "ok"

    async def drop_index(self, name: str):
        self.dropped.append(name)

    async def command(self, cmd: dict):
        self.commands.append(cmd)
        return {"ok": 1}


class _IndexDb:
    def __init__(self, collections: dict[str, _IndexCollection]) -> None:
        self._collections = collections

    def __getitem__(self, name: str) -> _IndexCollection:
        return self._collections.setdefault(name, _IndexCollection(name))


async def test_ensure_indexes_creates_all_indexes_drops_obsolete_and_reconciles_ttl():
    db = _IndexDb(
        {
            "cities": _IndexCollection(
                "cities", existing={"name_key_1": {"key": [("name_key", 1)]}}
            ),
            "raw_weather": _IndexCollection(
                "raw_weather", existing={"timestamp_1": {"expireAfterSeconds": 999}}
            ),
        }
    )

    await ensure_indexes(db)  # type: ignore[arg-type]

    # Every collection in INDEXES received its declared index specs.
    for collection, specs in INDEXES.items():
        created_specs = [spec for spec, kwargs in db[collection].created if not kwargs]
        for spec in specs:
            assert spec in created_specs, (collection, spec)

    # New benchmark + latest_per_city + model_registry + MLOps indexes are present.
    assert [("city", 1), ("horizon_hours", 1), ("source_timestamp", -1)] in INDEXES[
        "weather_predictions"
    ]
    assert [("horizon_hours", 1), ("city", 1), ("prediction_timestamp", -1)] in INDEXES[
        "weather_predictions"
    ]
    assert [("stage", 1), ("timestamp", -1)] in INDEXES["model_registry"]
    assert "prediction_errors" in INDEXES
    assert "model_shadow" in INDEXES
    assert "drift_reports" in INDEXES

    # Obsolete index dropped and unique index created on cities.
    assert db["cities"].dropped == OBSOLETE_INDEXES["cities"]
    assert any(
        spec == UNIQUE_INDEXES["cities"][0] and kwargs == {"unique": True}
        for spec, kwargs in db["cities"].created
    )

    # Existing TTL window updated via collMod, missing TTLs created.
    assert db["raw_weather"].commands == [
        {
            "collMod": "raw_weather",
            "index": {
                "name": "timestamp_1",
                "expireAfterSeconds": TTL_INDEXES["raw_weather"][0][1],
            },
        }
    ]
    assert any(
        spec == [("prediction_timestamp", 1)]
        and kwargs == {"expireAfterSeconds": TTL_INDEXES["weather_predictions"][0][1]}
        for spec, kwargs in db["weather_predictions"].created
    )
