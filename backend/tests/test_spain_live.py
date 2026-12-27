"""Zero-storage 120-city real-time Spain live weather mesh tests.

All upstream HTTP calls run against ``httpx.MockTransport``; nothing touches
the live network.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
import pytest

from app.core.config import Settings
from app.repositories.weather_repo import get_weather_repo
from app.services.spain_live import (
    SPAIN_LIVE_CITIES,
    SPAIN_LIVE_CURRENT_VARS,
    SpainLiveCity,
    SpainLiveService,
    SpainLiveUnavailable,
    get_spain_live_service,
)
from tests.fakes import FakeWeatherRepository

UTC = timezone.utc


def _open_meteo_item(
    city: SpainLiveCity,
    *,
    temperature: float = 18.5,
    observed_time: str | int = "2026-12-17T12:00",
    elevation: float | None = None,
) -> dict[str, Any]:
    return {
        "latitude": city.latitude,
        "longitude": city.longitude,
        "elevation": city.elevation if elevation is None else elevation,
        "current": {
            "time": observed_time,
            "temperature_2m": temperature,
            "relative_humidity_2m": 62,
            "apparent_temperature": temperature - 0.8,
            "rain": 0.2,
            "precipitation": 0.4,
            "weather_code": 3,
            "cloud_cover": 75,
            "pressure_msl": 1016.4,
            "wind_speed_10m": 14.5,
            "wind_direction_10m": 240,
            "wind_gusts_10m": 26.0,
        },
    }


def _full_batch_payload(
    cities: tuple[SpainLiveCity, ...] = SPAIN_LIVE_CITIES,
    *,
    observed_time: str | int = "2026-12-17T12:00",
) -> list[dict[str, Any]]:
    return [
        _open_meteo_item(
            city, temperature=round(10.0 + (idx % 20) * 0.5, 1), observed_time=observed_time
        )
        for idx, city in enumerate(cities)
    ]


def _install(
    app,
    handler,
    *,
    cities: tuple[SpainLiveCity, ...] = SPAIN_LIVE_CITIES,
    clock: Any = None,
    max_stale_seconds: int = 3600,
) -> SpainLiveService:
    kwargs: dict[str, Any] = {
        "cities": cities,
        "transport": httpx.MockTransport(handler),
    }
    if clock is not None:
        kwargs["clock"] = clock
    service = SpainLiveService(
        Settings(
            _env_file=None,
            spain_live_timeout_seconds=1.0,
            spain_live_max_stale_seconds=max_stale_seconds,
        ),
        **kwargs,
    )
    app.dependency_overrides[get_spain_live_service] = lambda: service
    app.state.spain_live = service
    return service


# ---------------------------------------------------------------------------
# 120-city Spanish catalog completeness
# ---------------------------------------------------------------------------


def test_catalog_has_120_unique_spanish_cities_covering_all_communities_and_islands():
    assert len(SPAIN_LIVE_CITIES) == 120

    names = [city.name for city in SPAIN_LIVE_CITIES]
    assert len(names) == len(set(names))
    assert len({name.casefold() for name in names}) == 120

    # All 19 Autonomous Communities and Autonomous Cities of Spain.
    communities = {city.community for city in SPAIN_LIVE_CITIES}
    assert communities == {
        "Andalucía",
        "Aragón",
        "Principado de Asturias",
        "Illes Balears",
        "Canarias",
        "Cantabria",
        "Castilla y León",
        "Castilla-La Mancha",
        "Cataluña",
        "Comunitat Valenciana",
        "Extremadura",
        "Galicia",
        "Comunidad de Madrid",
        "Región de Murcia",
        "Comunidad Foral de Navarra",
        "País Vasco",
        "La Rioja",
        "Ceuta",
        "Melilla",
    }

    name_set = set(names)
    # All 4 Balearic islands (Mallorca, Menorca, Ibiza/Eivissa, Formentera).
    assert {"Palma", "Alcúdia", "Maó", "Eivissa", "Sant Francesc Xavier"} <= name_set
    # All 7 Canary islands (Gran Canaria, Tenerife, Lanzarote, Fuerteventura,
    # La Palma, La Gomera, El Hierro).
    assert {
        "Las Palmas de Gran Canaria",
        "Maspalomas",
        "Santa Cruz de Tenerife",
        "Arrecife",
        "Puerto del Rosario",
        "Santa Cruz de La Palma",
        "San Sebastián de La Gomera",
        "Valverde",
    } <= name_set
    # Legacy names + mountain passes / cold poles / capes.
    assert {"Malaga", "El Ejido", "Paterna", "Ceuta", "Melilla"} <= name_set
    assert {"Navacerrada", "Sierra Nevada", "Molina de Aragón", "Finisterre", "Tarifa"} <= name_set

    # All coordinates fall inside Spain (Peninsula/Balearics/North Africa or Canaries).
    for city in SPAIN_LIVE_CITIES:
        assert city.province and city.community
        assert 0.0 <= city.elevation <= 3800.0
        in_canaries = 27.5 <= city.latitude <= 29.5 and -18.5 <= city.longitude <= -13.0
        in_iberia_balearics_africa = 35.0 <= city.latitude <= 44.0 and -9.5 <= city.longitude <= 4.6
        assert in_canaries or in_iberia_balearics_africa, city


# ---------------------------------------------------------------------------
# Happy path: 1 batched Open-Meteo call, zero MongoDB calls, 600s proxy_cache
# ---------------------------------------------------------------------------


async def test_spain_live_batches_120_cities_in_one_call_caches_and_touches_zero_mongo(
    client, app, weather_repo
):
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=_full_batch_payload())

    _install(app, handler)

    first = await client.get("/api/v1/map/spain-live")
    assert first.status_code == 200
    assert len(requests) == 1
    # Zero MongoDB reads on healthy path!
    assert weather_repo.calls == []

    # Verify Open-Meteo batch query parameters.
    params = requests[0].url.params
    assert params["forecast_days"] == "0"
    assert params["current"] == SPAIN_LIVE_CURRENT_VARS
    assert params["wind_speed_unit"] == "kmh"
    assert params["timezone"] == "UTC"
    assert len(params["latitude"].split(",")) == 120
    assert len(params["longitude"].split(",")) == 120

    # Verify HTTP headers (10-min TTL + data age + ETag).
    assert first.headers["cache-control"] == "public, max-age=600, stale-while-revalidate=600"
    assert int(first.headers["x-data-age-seconds"]) >= 0
    etag = first.headers["etag"]
    assert etag

    # Verify GeoJSON SpainLiveFeatureCollection contract.
    body = first.json()
    assert set(body) == {"type", "count", "fetched_at", "degraded", "source", "features"}
    assert body["type"] == "FeatureCollection"
    assert body["count"] == 120
    assert body["degraded"] is False
    assert body["source"] == "open-meteo"
    assert body["fetched_at"].endswith("Z")
    assert len(body["features"]) == 120

    madrid = body["features"][0]
    assert madrid["type"] == "Feature"
    assert madrid["geometry"] == {"type": "Point", "coordinates": [-3.7038, 40.4168]}
    assert set(madrid["properties"]) == {
        "name",
        "province",
        "community",
        "elevation",
        "temperature",
        "apparent_temperature",
        "humidity",
        "rain",
        "precipitation",
        "weather_code",
        "cloud_cover",
        "pressure",
        "wind_speed",
        "wind_direction",
        "wind_gusts",
        "observed_at",
    }
    assert madrid["properties"]["name"] == "Madrid"
    assert madrid["properties"]["province"] == "Madrid"
    assert madrid["properties"]["community"] == "Comunidad de Madrid"
    assert madrid["properties"]["elevation"] == 667.0
    assert madrid["properties"]["temperature"] == 10.0
    assert madrid["properties"]["humidity"] == 62.0
    assert madrid["properties"]["rain"] == 0.2
    assert madrid["properties"]["precipitation"] == 0.4
    assert madrid["properties"]["pressure"] == 1016.4
    assert madrid["properties"]["wind_speed"] == 14.5
    assert madrid["properties"]["wind_gusts"] == 26.0
    assert madrid["properties"]["observed_at"] == "2026-12-17T12:00:00Z"

    # Warm proxy_cache hit + legacy /api/map/spain-live alias share cache & ETag.
    legacy = await client.get("/api/map/spain-live")
    assert legacy.status_code == 200
    assert legacy.headers["etag"] == etag
    assert legacy.headers["deprecation"] == "true"
    assert legacy.headers["link"] == '</api/v1/map/spain-live>; rel="successor-version"'
    assert len(requests) == 1

    # Conditional 304 revalidation.
    revalidated = await client.get("/api/v1/map/spain-live", headers={"If-None-Match": etag})
    assert revalidated.status_code == 304
    assert revalidated.content == b""
    assert len(requests) == 1


async def test_spain_live_parses_unixtime_and_skips_malformed_items(client, app):
    sample_cities = SPAIN_LIVE_CITIES[:3]
    epoch = 1_765_972_800  # 2025-12-17T12:00:00Z

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=[
                _open_meteo_item(sample_cities[0], observed_time=epoch, elevation=665.5),
                {"broken": True},  # missing "current" -> skipped
                _open_meteo_item(sample_cities[2], observed_time="2026-12-17T13:30Z"),
            ],
        )

    _install(app, handler, cities=sample_cities)

    res = await client.get("/api/v1/map/spain-live")
    assert res.status_code == 200
    body = res.json()
    assert body["count"] == 2
    assert [f["properties"]["name"] for f in body["features"]] == [
        sample_cities[0].name,
        sample_cities[2].name,
    ]
    assert body["features"][0]["properties"]["elevation"] == 665.5
    assert body["features"][0]["properties"]["observed_at"] == (
        datetime.fromtimestamp(epoch, tz=UTC).isoformat().replace("+00:00", "Z")
    )
    assert body["features"][1]["properties"]["observed_at"] == "2026-12-17T13:30:00Z"


# ---------------------------------------------------------------------------
# Single-flight coalescing (_inflight)
# ---------------------------------------------------------------------------


async def test_spain_live_service_single_flight_coalesces_concurrent_fetches():
    calls = 0

    async def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.02)
        return httpx.Response(200, json=_full_batch_payload(SPAIN_LIVE_CITIES[:4]))

    service = SpainLiveService(
        Settings(_env_file=None, spain_live_timeout_seconds=1.0),
        cities=SPAIN_LIVE_CITIES[:4],
        transport=httpx.MockTransport(handler),
    )
    try:
        results = await asyncio.gather(*(service.collect() for _ in range(8)))
    finally:
        await service.aclose()

    assert calls == 1
    assert all(res.count == 4 and res.degraded is False for res in results)


# ---------------------------------------------------------------------------
# Graceful degraded fallbacks (stale cache -> persisted stations -> empty)
# ---------------------------------------------------------------------------


async def test_spain_live_falls_back_to_stale_cache_without_poisoning_proxy_cache(client, app):
    mode = {"fail": False}
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if mode["fail"]:
            return httpx.Response(503, text="upstream down")
        return httpx.Response(200, json=_full_batch_payload(SPAIN_LIVE_CITIES[:5]))

    service = _install(app, handler, cities=SPAIN_LIVE_CITIES[:5])

    # 1. Warm live snapshot succeeds.
    ok = await client.get("/api/v1/map/spain-live")
    assert ok.status_code == 200
    assert ok.json()["degraded"] is False
    assert ok.json()["source"] == "open-meteo"
    assert ok.json()["count"] == 5

    # 2. Expire dedicated response_cache and simulate Open-Meteo outage -> returns stale 200!
    service.response_cache.clear()
    mode["fail"] = True
    degraded = await client.get("/api/v1/map/spain-live")
    assert degraded.status_code == 200
    assert degraded.headers["cache-control"] == "no-store"
    assert int(degraded.headers["x-data-age-seconds"]) >= 0
    dbody = degraded.json()
    assert dbody["degraded"] is True
    assert dbody["source"] == "stale-cache"
    assert dbody["count"] == 5
    assert len(dbody["features"]) == 5

    # 3. Degraded response did NOT poison response_cache: once Open-Meteo recovers,
    # the very next call fetches fresh live data immediately!
    mode["fail"] = False
    recovered = await client.get("/api/v1/map/spain-live")
    assert recovered.status_code == 200
    assert recovered.json()["degraded"] is False
    assert recovered.json()["source"] == "open-meteo"
    assert calls == 3


async def test_spain_live_cold_outage_prefers_durable_120_city_snapshot(client, app):
    def healthy(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_full_batch_payload(SPAIN_LIVE_CITIES[:4]))

    service = _install(app, healthy, cities=SPAIN_LIVE_CITIES[:4])
    live = await service.collect()
    payload = live.model_dump(mode="json")

    class _FakeSnapshotCollection:
        def __init__(self, doc: dict[str, Any]) -> None:
            self._doc = doc

        async def find_one(self, _query: dict[str, Any]) -> dict[str, Any]:
            return self._doc

    class _FakeSnapshotDb:
        def __getitem__(self, _name: str) -> _FakeSnapshotCollection:
            return _FakeSnapshotCollection(
                {"_id": "latest", "count": payload["count"], "payload": payload}
            )

    app.state.db = _FakeSnapshotDb()

    def failing(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    _install(app, failing, cities=SPAIN_LIVE_CITIES[:4])

    res = await client.get("/api/v1/map/spain-live")

    assert res.status_code == 200
    assert res.headers["cache-control"] == "no-store"
    body = res.json()
    assert body["degraded"] is True
    assert body["source"] == "stale-cache"
    assert body["count"] == 4
    assert [f["properties"]["name"] for f in body["features"]] == [
        city.name for city in SPAIN_LIVE_CITIES[:4]
    ]


async def test_spain_live_cold_outage_falls_back_to_persisted_stations(client, app):
    def failing(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    _install(app, failing)

    res = await client.get("/api/v1/map/spain-live")
    assert res.status_code == 200
    assert res.headers["cache-control"] == "no-store"
    body = res.json()
    assert body["degraded"] is True
    assert body["source"] == "persisted-stations"
    # conftest weather_repo has Madrid -> enriched with catalog province/community/elevation.
    assert body["count"] == 1
    props = body["features"][0]["properties"]
    assert props["name"] == "Madrid"
    assert props["province"] == "Madrid"
    assert props["community"] == "Comunidad de Madrid"
    assert props["elevation"] == 667.0
    assert props["temperature"] == 22.0


async def test_spain_live_cold_outage_with_empty_repo_returns_empty_degraded_200(client, app):
    def failing(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, text="bad gateway")

    _install(app, failing)
    app.dependency_overrides[get_weather_repo] = lambda: FakeWeatherRepository([])

    res = await client.get("/api/v1/map/spain-live")
    assert res.status_code == 200
    assert res.headers["cache-control"] == "no-store"
    body = res.json()
    assert body["degraded"] is True
    assert body["source"] == "unavailable"
    assert body["count"] == 0
    assert body["features"] == []


# ---------------------------------------------------------------------------
# Circuit breaker, 429 Retry-After, half-open recovery, /metrics upstreams
# ---------------------------------------------------------------------------


async def test_spain_live_circuit_breaker_429_and_metrics_upstream_exposure(client, app):
    clock = {"now": 100.0}
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(429, headers={"Retry-After": "45"}, json={"reason": "rate limit"})

    service = _install(app, handler, clock=lambda: clock["now"])
    app.dependency_overrides[get_weather_repo] = lambda: FakeWeatherRepository([])

    # First call hits 429 -> trips circuit breaker immediately & propagates Retry-After.
    first = await client.get("/api/v1/map/spain-live")
    assert first.status_code == 200
    assert first.json()["degraded"] is True
    assert first.headers["retry-after"] == "45"
    assert calls == 1
    assert service.circuit_status()["state"] == "open"

    # Second call during cooldown fails fast without touching Open-Meteo.
    second = await client.get("/api/v1/map/spain-live")
    assert second.status_code == 200
    assert second.json()["degraded"] is True
    assert int(second.headers["retry-after"]) >= 1
    assert calls == 1

    # /api/v1/metrics exposes open_meteo circuit status in JSON and Prometheus!
    metrics_json = (await client.get("/api/v1/metrics")).json()
    assert "open_meteo" in metrics_json["upstreams"]
    assert metrics_json["upstreams"]["open_meteo"]["state"] == "open"
    assert metrics_json["upstreams"]["open_meteo"]["retry_after_seconds"] > 0

    prom = (await client.get("/api/v1/metrics", params={"format": "prometheus"})).text
    assert 'weather_api_upstream_circuit_open{upstream="open_meteo"} 1' in prom


async def test_spain_live_half_open_recovers_after_non_transient_and_cancellation():
    clock = {"now": 100.0}
    phase = {"mode": "429"}
    hang_started = asyncio.Event()
    hang_gate = asyncio.Event()
    subset = SPAIN_LIVE_CITIES[:2]

    async def handler(_request: httpx.Request) -> httpx.Response:
        mode = phase["mode"]
        if mode == "429":
            return httpx.Response(429, headers={"Retry-After": "10"})
        if mode == "400":
            return httpx.Response(400, text="bad params")
        if mode == "hang":
            hang_started.set()
            await hang_gate.wait()
            return httpx.Response(500)
        return httpx.Response(200, json=_full_batch_payload(subset))

    service = SpainLiveService(
        Settings(_env_file=None, spain_live_timeout_seconds=1.0),
        cities=subset,
        transport=httpx.MockTransport(handler),
        clock=lambda: clock["now"],
    )
    try:
        with pytest.raises(SpainLiveUnavailable) as exc_429:
            await service.collect()
        assert exc_429.value.reason == "rate_limited"
        assert service.circuit_status()["state"] == "open"

        clock["now"] += 15.0
        assert service.circuit_status()["state"] == "half_open"

        # 1. Non-transient 400 releases half-open slot cleanly.
        phase["mode"] = "400"
        with pytest.raises(SpainLiveUnavailable) as exc_400:
            await service.collect()
        assert exc_400.value.reason == "rejected"

        # 2. Cancelled probe releases half-open slot & clears _inflight.
        phase["mode"] = "hang"
        probe = asyncio.create_task(service.collect())
        await hang_started.wait()
        inflight = service._inflight["spain-live"]
        inflight.cancel()
        with pytest.raises(asyncio.CancelledError):
            await probe
        assert "spain-live" not in service._inflight

        # 3. Healthy probe succeeds and closes the circuit!
        phase["mode"] = "ok"
        res = await service.collect()
        assert res.count == 2
        assert res.degraded is False
        assert service.circuit_status()["state"] == "closed"
    finally:
        await service.aclose()


async def test_spain_live_disabled_and_rate_limited(client, app):
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=_full_batch_payload(SPAIN_LIVE_CITIES[:2]))

    _install(app, handler, cities=SPAIN_LIVE_CITIES[:2])

    # Disabled overlay returns 503 without calling upstream.
    app.state.settings.spain_live_enabled = False
    disabled = await client.get("/api/v1/map/spain-live")
    assert disabled.status_code == 503
    assert disabled.json()["error"]["code"] == "spain_live_disabled"
    assert calls == 0

    # Re-enable with a fresh bucket: 30 requests/min allowed, 31st returns 429.
    app.state.rate_limiter.clear()
    app.state.settings.spain_live_enabled = True
    for _ in range(30):
        ok = await client.get("/api/v1/map/spain-live")
        assert ok.status_code == 200
    assert calls == 1  # served from proxy_cache after first hit
    blocked = await client.get("/api/v1/map/spain-live")
    assert blocked.status_code == 429
    assert blocked.json()["error"]["code"] == "too_many_requests"


async def test_stale_snapshot_expires_after_max_stale_window():
    clock = {"now": 100.0}
    subset = SPAIN_LIVE_CITIES[:2]

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_full_batch_payload(subset))

    service = SpainLiveService(
        Settings(_env_file=None, spain_live_timeout_seconds=1.0, spain_live_max_stale_seconds=120),
        cities=subset,
        transport=httpx.MockTransport(handler),
        clock=lambda: clock["now"],
    )
    try:
        await service.collect()
        assert service.stale_snapshot() is not None
        clock["now"] += 121.0
        assert service.stale_snapshot() is None
    finally:
        await service.aclose()


async def test_single_city_dict_payload_is_supported():
    single = (SPAIN_LIVE_CITIES[0],)

    def handler(_request: httpx.Request) -> httpx.Response:
        # Open-Meteo returns a single dict (not a list) for 1 coordinate.
        return httpx.Response(200, json=_open_meteo_item(single[0]))

    service = SpainLiveService(
        Settings(_env_file=None, spain_live_timeout_seconds=1.0),
        cities=single,
        transport=httpx.MockTransport(handler),
    )
    try:
        res = await service.collect()
        assert res.count == 1
        assert res.features[0].properties.name == "Madrid"
        assert res.fetched_at >= datetime.now(UTC) - timedelta(seconds=10)
    finally:
        await service.aclose()


async def test_proxy_cache_flood_cannot_evict_spain_live_quota_cache(client, app):
    """Regression (P1-1): flooding proxy_cache with ?cities= cannot evict map:spain-live."""
    from app.repositories.analytics_repo import get_analytics_repo
    from app.schemas.analytics import DiurnalResponse

    class _StubAnalytics:
        async def diurnal(self, days: int, now: datetime, cities: list[str] | None = None):
            return DiurnalResponse(days=days, generated_at=now, cells=[])

    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=_full_batch_payload(SPAIN_LIVE_CITIES[:3]))

    _install(app, handler, cities=SPAIN_LIVE_CITIES[:3])
    app.dependency_overrides[get_analytics_repo] = lambda: _StubAnalytics()
    app.state.settings.rate_limit_enabled = False

    # 1. Warm the 600s Open-Meteo mesh cache.
    first = await client.get("/api/v1/map/spain-live")
    assert first.status_code == 200
    assert calls == 1

    # 2. Flood proxy_cache past capacity with arbitrary ?cities= traffic.
    for idx in range(app.state.proxy_cache.max_entries + 12):
        res = await client.get("/api/v1/analytics/diurnal", params={"cities": f"fake_{idx}"})
        assert res.status_code == 200
    assert len(app.state.proxy_cache) == app.state.proxy_cache.max_entries

    # 3. map:spain-live MUST remain cached (zero second Open-Meteo call!).
    second = await client.get("/api/v1/map/spain-live")
    assert second.status_code == 200
    assert second.headers["etag"] == first.headers["etag"]
    assert calls == 1
