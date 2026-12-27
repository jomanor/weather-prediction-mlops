"""Self-contained tests for ``/api/analytics/*`` (Batch 4, Contract 4).

The router is exercised through a stub ``AnalyticsRepository`` (its own fixture,
never the shared ``conftest``/``fakes``) plus a ``get_db`` override, so the suite
runs fully offline. The repository's own aggregation helpers and the diurnal
registry-driven aggregate are covered with a tiny in-file Mongo double.
"""

import asyncio
from datetime import datetime, timezone
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.db.mongo import get_db
from app.main import create_app
from app.repositories.analytics_repo import (
    AnalyticsRepository,
    _wind_sector,
    get_analytics_repo,
)
from app.schemas.analytics import (
    DiurnalCell,
    DiurnalResponse,
    WindRoseResponse,
    WindSector,
    WindSpeedBands,
)
from tests.fakes import FakeMongoCollection, FakeMongoDb

NOW = datetime(2026, 9, 25, 12, 0, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# Fixtures: stub repository + app/client, self-contained
# ---------------------------------------------------------------------------


class StubAnalyticsRepository:
    """Returns canned responses and records how the router called it."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.wind_rose_response: WindRoseResponse | None = None
        self.diurnal_response: DiurnalResponse | None = None
        #: Optional per-call delay + live concurrency, to prove the router's
        #: compute semaphore caps simultaneous repo work.
        self.delay = 0.0
        #: When set, repo calls park on it (instead of sleeping) so a test can
        #: assert real overlap without a wall-clock race.
        self.hold: asyncio.Event | None = None
        self.reached_two = asyncio.Event()
        self.active = 0
        self.max_concurrent = 0

    async def _gate(self) -> None:
        self.active += 1
        self.max_concurrent = max(self.max_concurrent, self.active)
        try:
            if self.hold is not None:
                if self.active >= 2:
                    self.reached_two.set()
                await self.hold.wait()
            elif self.delay:
                await asyncio.sleep(self.delay)
        finally:
            self.active -= 1

    async def wind_rose(self, city: str, days: int, now: datetime) -> WindRoseResponse:
        self.calls.append(("wind_rose", city, days))
        await self._gate()
        assert self.wind_rose_response is not None
        return self.wind_rose_response

    async def diurnal(
        self, days: int, now: datetime, cities: list[str] | None = None
    ) -> DiurnalResponse:
        if cities is None:
            self.calls.append(("diurnal", days))
        else:
            self.calls.append(("diurnal", days, tuple(cities)))
        await self._gate()
        assert self.diurnal_response is not None
        return self.diurnal_response


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        mongo_uri="mongodb://localhost:27017",
        cors_origins="http://localhost:5173",
    )


@pytest.fixture
def analytics_repo() -> StubAnalyticsRepository:
    return StubAnalyticsRepository()


@pytest.fixture
def app(settings, analytics_repo):
    application = create_app(settings)
    application.dependency_overrides[get_analytics_repo] = lambda: analytics_repo
    application.dependency_overrides[get_db] = lambda: object()
    return application


@pytest.fixture
async def client(app):
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as async_client:
        yield async_client


# ---------------------------------------------------------------------------
# Happy path + null tolerance + caching, per endpoint
# ---------------------------------------------------------------------------


async def test_wind_rose_returns_16_sectors_and_null_speed(client, analytics_repo):
    analytics_repo.wind_rose_response = WindRoseResponse(
        city="Madrid",
        days=90,
        generated_at=NOW,
        sectors=[WindSector(sector=index) for index in range(16)],
    )
    analytics_repo.wind_rose_response.sectors[0] = WindSector(
        sector=0,
        count=3,
        mean_speed=18.0,
        avg_speed=18.0,
        max_speed=24.0,
        bands=WindSpeedBands(light=1, moderate=2),
    )

    response = await client.get("/api/analytics/wind-rose", params={"city": "Madrid", "days": 90})

    assert response.status_code == 200
    body = response.json()
    assert len(body["sectors"]) == 16
    assert body["sectors"][0] == {
        "sector": 0,
        "count": 3,
        "mean_speed": 18.0,
        "avg_speed": 18.0,
        "max_speed": 24.0,
        "bands": {"calm": 0, "light": 1, "moderate": 2, "strong": 0, "gale": 0},
    }
    assert body["sectors"][1] == {
        "sector": 1,
        "count": 0,
        "mean_speed": None,
        "avg_speed": None,
        "max_speed": None,
        "bands": None,
    }


async def test_diurnal_returns_cells_and_null_city(client, analytics_repo):
    analytics_repo.diurnal_response = DiurnalResponse(
        days=90,
        generated_at=NOW,
        cells=[
            DiurnalCell(city="Madrid", hour=0, tmean=11.0, n=4),
            DiurnalCell(city="Madrid", hour=1),
        ],
    )

    response = await client.get("/api/analytics/diurnal", params={"days": 90})

    assert response.status_code == 200
    body = response.json()
    assert body["cells"][0] == {"city": "Madrid", "hour": 0, "tmean": 11.0, "n": 4}
    assert body["cells"][1] == {"city": "Madrid", "hour": 1, "tmean": None, "n": 0}


async def test_diurnal_is_cached_with_etag_and_304(client, analytics_repo):
    analytics_repo.diurnal_response = DiurnalResponse(
        days=90,
        generated_at=NOW,
        cells=[DiurnalCell(city="Madrid", hour=12, tmean=25.0, n=4)],
    )

    first = await client.get("/api/analytics/diurnal", params={"days": 90})

    assert first.status_code == 200
    assert first.json()["generated_at"].endswith("Z")
    assert "max-age=300" in first.headers["cache-control"]
    assert "stale-while-revalidate=300" in first.headers["cache-control"]

    second = await client.get(
        "/api/analytics/diurnal",
        params={"days": 90},
        headers={"If-None-Match": first.headers["etag"]},
    )
    assert second.status_code == 304
    assert analytics_repo.calls.count(("diurnal", 90)) == 1


async def test_openapi_documents_the_two_analytics_paths(client):
    schema = (await client.get("/openapi.json")).json()
    assert {
        "/api/analytics/wind-rose",
        "/api/analytics/diurnal",
    } <= set(schema["paths"])


async def test_openapi_omits_the_retired_analytics_paths(client):
    """Zero-caller endpoints stay deleted (audit finding 13)."""
    schema = (await client.get("/openapi.json")).json()
    retired = {
        "/api/analytics/daily",
        "/api/analytics/climatology",
        "/api/analytics/correlation",
        "/api/analytics/error-by-hour",
    }
    assert retired & set(schema["paths"]) == set()


async def test_analytics_bounds_concurrent_repo_computation(client, analytics_repo):
    analytics_repo.wind_rose_response = WindRoseResponse(
        city="Madrid", days=90, generated_at=NOW, sectors=[]
    )
    # Event-based gating: release only once two repo calls are provably in
    # flight. A sleep here would be a race on a loaded CI runner.
    analytics_repo.hold = asyncio.Event()

    # Three distinct cache keys (no single-flight coalescing): the module-level
    # semaphore is the only thing capping simultaneous repo work.
    requests = asyncio.gather(
        client.get("/api/analytics/wind-rose", params={"city": "Madrid", "days": 30}),
        client.get("/api/analytics/wind-rose", params={"city": "Madrid", "days": 90}),
        client.get("/api/analytics/wind-rose", params={"city": "Madrid", "days": 180}),
    )
    await asyncio.wait_for(analytics_repo.reached_two.wait(), timeout=2.0)
    assert analytics_repo.max_concurrent == 2

    analytics_repo.hold.set()
    responses = await requests

    assert [response.status_code for response in responses] == [200, 200, 200]
    assert analytics_repo.max_concurrent == 2


# ---------------------------------------------------------------------------
# Parameter validation, per endpoint
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("days", [0, -1, 366])
async def test_wind_rose_rejects_out_of_range_days(client, days):
    response = await client.get("/api/analytics/wind-rose", params={"city": "Madrid", "days": days})
    assert response.status_code == 422


@pytest.mark.parametrize("days", [1, 3, 7, 14, 30, 90, 365])
async def test_wind_rose_accepts_short_and_long_windows(client, analytics_repo, days):
    analytics_repo.wind_rose_response = WindRoseResponse(
        city="Madrid", days=days, generated_at=NOW, sectors=[]
    )
    response = await client.get(
        "/api/v1/analytics/wind-rose", params={"city": "Madrid", "days": days}
    )
    assert response.status_code == 200
    assert analytics_repo.calls[-1] == ("wind_rose", "Madrid", days)


async def test_wind_rose_defaults_to_14_days(client, analytics_repo):
    analytics_repo.wind_rose_response = WindRoseResponse(
        city="Madrid", days=14, generated_at=NOW, sectors=[]
    )
    response = await client.get("/api/v1/analytics/wind-rose", params={"city": "Madrid"})
    assert response.status_code == 200
    assert analytics_repo.calls[-1] == ("wind_rose", "Madrid", 14)


async def test_wind_rose_requires_city(client):
    assert (await client.get("/api/analytics/wind-rose")).status_code == 422


@pytest.mark.parametrize("days", [0, -1, 366])
async def test_diurnal_rejects_out_of_range_days(client, days):
    assert (await client.get("/api/analytics/diurnal", params={"days": days})).status_code == 422


@pytest.mark.parametrize("days", [1, 3, 7, 14, 30, 90, 365])
async def test_diurnal_accepts_boundary_days(client, analytics_repo, days):
    analytics_repo.diurnal_response = DiurnalResponse(days=days, generated_at=NOW, cells=[])
    response = await client.get("/api/analytics/diurnal", params={"days": days})
    assert response.status_code == 200


async def test_diurnal_defaults_to_14_days_and_supports_city_filter(client, analytics_repo):
    analytics_repo.diurnal_response = DiurnalResponse(
        days=14,
        generated_at=NOW,
        cells=[DiurnalCell(city="Madrid", hour=12, tmean=22.0, n=5)],
    )
    default_res = await client.get("/api/v1/analytics/diurnal")
    assert default_res.status_code == 200
    assert analytics_repo.calls[-1] == ("diurnal", 14)

    # Order- and case-insensitive cache key normalization for filtered cities
    first = await client.get(
        "/api/v1/analytics/diurnal", params={"days": 7, "cities": "Madrid, Barcelona"}
    )
    assert first.status_code == 200
    assert analytics_repo.calls[-1] == ("diurnal", 7, ("Madrid", "Barcelona"))

    second = await client.get(
        "/api/v1/analytics/diurnal",
        params={"days": 7, "cities": "barcelona,MADRID"},
        headers={"If-None-Match": first.headers["etag"]},
    )
    assert second.status_code == 304
    assert len(analytics_repo.calls) == 2

    # Whitespace/comma-only cities parameter falls back to unfiltered registry query
    blank = await client.get("/api/v1/analytics/diurnal", params={"days": 3, "cities": " , "})
    assert blank.status_code == 200
    assert analytics_repo.calls[-1] == ("diurnal", 3)


async def test_diurnal_rejects_overlong_or_excessive_cities_filter(client, analytics_repo):
    analytics_repo.diurnal_response = DiurnalResponse(days=14, generated_at=NOW, cells=[])

    overlong = await client.get("/api/v1/analytics/diurnal", params={"cities": "M" * 101})
    assert overlong.status_code == 422

    # All 54 persistent Spanish stations (and up to 60) fit in one filter call.
    cities_54 = ",".join(f"City{i}" for i in range(54))
    ok_54 = await client.get("/api/v1/analytics/diurnal", params={"cities": cities_54})
    assert ok_54.status_code == 200

    cities_60 = ",".join(f"City{i}" for i in range(60))
    ok_60 = await client.get("/api/v1/analytics/diurnal", params={"cities": cities_60})
    assert ok_60.status_code == 200

    too_many = ",".join(f"City{i}" for i in range(61))
    excessive = await client.get("/api/v1/analytics/diurnal", params={"cities": too_many})
    assert excessive.status_code == 422

    # Regression (P1-2): 5,000 duplicate Madrid entries (~35 KB) rejected by max_length=2048 -> 422.
    huge_dups = ",".join(["Madrid"] * 5000)
    assert (
        await client.get("/api/v1/analytics/diurnal", params={"cities": huge_dups})
    ).status_code == 422

    # Short duplicates exceeding 60 raw comma-separated parts rejected BEFORE dedup -> 422.
    short_dups_61 = ",".join(["A"] * 61)
    assert len(short_dups_61) < 2048
    assert (
        await client.get("/api/v1/analytics/diurnal", params={"cities": short_dups_61})
    ).status_code == 422


# ---------------------------------------------------------------------------
# Pure computation helpers
# ---------------------------------------------------------------------------


def test_wind_sector_maps_and_handles_missing():
    assert _wind_sector(0.0) == 0
    assert _wind_sector(90.0) == 4
    assert _wind_sector(180.0) == 8
    assert _wind_sector(270.0) == 12
    assert _wind_sector(360.0) == 0
    assert _wind_sector(None) is None


# ---------------------------------------------------------------------------
# Repository end-to-end (tiny in-file Mongo double)
# ---------------------------------------------------------------------------


class _Cursor:
    def __init__(self, documents: list[dict[str, Any]]) -> None:
        self._documents = documents
        self.max_time_ms_value: int | None = None

    def sort(self, spec, direction=None):  # noqa: ANN001, ANN201 - duck-typed
        return self

    def max_time_ms(self, max_time_ms: int):
        self.max_time_ms_value = max_time_ms
        return self

    def __aiter__(self):
        self._iterator = iter(self._documents)
        return self

    async def __anext__(self):
        try:
            return next(self._iterator)
        except StopIteration:
            raise StopAsyncIteration from None


def _matches(document: dict[str, Any], query: dict[str, Any]) -> bool:
    for key, expected in query.items():
        actual = document.get(key)
        if isinstance(expected, dict):
            if "$gte" in expected and not (actual is not None and actual >= expected["$gte"]):
                return False
            if "$lte" in expected and not (actual is not None and actual <= expected["$lte"]):
                return False
        elif actual != expected:
            return False
    return True


class _Collection:
    def __init__(self, documents: list[dict[str, Any]]) -> None:
        self.documents = documents
        self.last_cursor: _Cursor | None = None

    def find(self, query, projection=None):  # noqa: ANN001, ANN201 - duck-typed
        self.last_cursor = _Cursor([doc for doc in self.documents if _matches(doc, query)])
        return self.last_cursor


class _Db:
    def __init__(self, features: list[dict]) -> None:
        self._collections = {
            "weather_features": _Collection(features),
            "cities": _Collection([]),  # unseeded: the repositories use the seed list
        }

    def __getitem__(self, name: str) -> _Collection:
        return self._collections[name]


async def test_repository_wind_rose_buckets_and_converts_ms_to_kmh():
    features = [
        {
            "city": "Madrid",
            "timestamp": datetime(2026, 9, 20, hour, tzinfo=timezone.utc),
            "wind_direction": direction,
            "wind_speed": 1.0,  # m/s
        }
        for hour, direction in enumerate((0.0, 90.0, 180.0, 270.0, None))
    ]
    db = _Db(features)
    repo = AnalyticsRepository(db)

    result = await repo.wind_rose("Madrid", 90, NOW)

    from app.db.mongo import DEFAULT_QUERY_MAX_TIME_MS

    assert db["weather_features"].last_cursor is not None
    assert db["weather_features"].last_cursor.max_time_ms_value == DEFAULT_QUERY_MAX_TIME_MS

    assert len(result.sectors) == 16
    assert result.sectors[0].count == 1 and result.sectors[0].mean_speed == 3.6
    assert result.sectors[0].avg_speed == 3.6
    assert result.sectors[0].max_speed == 3.6
    assert result.sectors[0].bands == WindSpeedBands(calm=1)
    assert result.sectors[4].mean_speed == 3.6
    assert result.sectors[8].mean_speed == 3.6
    assert result.sectors[12].mean_speed == 3.6
    assert sum(sector.count for sector in result.sectors) == 4  # null direction skipped
    assert result.sectors[1].mean_speed is None
    assert result.sectors[1].avg_speed is None
    assert result.sectors[1].max_speed is None
    assert result.sectors[1].bands == WindSpeedBands()


async def test_repository_wind_rose_classifies_speed_bands_and_max_speed():
    # Speeds in m/s that map to exact km/h band boundaries:
    # 0.0 -> 0.0 (calm <5), 1.388 -> ~5.0 -> use clear values:
    # 1.0 m/s = 3.6 km/h (calm), 2.5 m/s = 9.0 km/h (light),
    # 5.0 m/s = 18.0 km/h (moderate), 10.0 m/s = 36.0 km/h (strong),
    # 15.0 m/s = 54.0 km/h (gale), plus None (counted in count, excluded from bands/stats)
    speeds_ms = (1.0, 2.5, 5.0, 10.0, 15.0, None)
    features = [
        {
            "city": "Bilbao",
            "timestamp": datetime(2026, 9, 25, hour, tzinfo=timezone.utc),
            "wind_direction": 0.0,
            "wind_speed": speed,
        }
        for hour, speed in enumerate(speeds_ms)
    ]
    repo = AnalyticsRepository(_Db(features))

    result = await repo.wind_rose("Bilbao", 1, NOW)
    north = result.sectors[0]

    assert north.count == 6
    expected_mean = (3.6 + 9.0 + 18.0 + 36.0 + 54.0) / 5
    assert north.mean_speed == pytest.approx(expected_mean)
    assert north.avg_speed == pytest.approx(expected_mean)
    assert north.max_speed == pytest.approx(54.0)
    assert north.bands == WindSpeedBands(calm=1, light=1, moderate=1, strong=1, gale=1)


# ---------------------------------------------------------------------------
# The aggregate city set is the Mongo registry, not a code constant (finding 4)
# ---------------------------------------------------------------------------


def _registry(*names: str) -> FakeMongoCollection:
    """A ``cities`` collection holding just these stations."""
    return FakeMongoCollection([{"name": name, "name_key": name.casefold()} for name in names])


def _hourly(city: str, hour: int, temperature: float) -> dict:
    return {
        "city": city,
        "timestamp": datetime(2026, 9, 25, hour, 0, tzinfo=timezone.utc),
        "hour": hour,
        "temperature": temperature,
    }


async def test_diurnal_covers_the_registry_not_the_seed_list():
    features = FakeMongoCollection(
        [
            _hourly("Madrid", 12, 25.0),
            _hourly("Barcelona", 12, 22.0),
            _hourly("Alicante", 12, 30.0),  # rows, but not a registered station
        ]
    )
    registry = _registry("Madrid", "Barcelona")
    db = FakeMongoDb(weather_features=features, cities=registry)

    result = await AnalyticsRepository(db).diurnal(1, NOW)

    assert sorted({cell.city for cell in result.cells}) == ["Barcelona", "Madrid"]
    assert len(result.cells) == 2 * 24
    # The registry is read once; the table is then read with ONE aggregation
    # (a cursor per city pulled ~30k rows and measured 2.6-3.4 s on the free tier).
    assert registry.find_calls == [({}, {"name": 1})]
    assert features.find_calls == []
    (aggregate,) = features.aggregate_calls
    assert aggregate["allowDiskUse"] is True
    match, group = aggregate["pipeline"]
    assert match["$match"]["city"]["$in"] == ["Barcelona", "Madrid"]
    assert group["$group"]["_id"] == {"city": "$city", "hour": "$hour"}


async def test_station_deleted_from_the_registry_stops_being_reported():
    features = FakeMongoCollection([_hourly("Madrid", 12, 25.0), _hourly("Barcelona", 12, 22.0)])
    registry = _registry("Madrid", "Barcelona")
    db = FakeMongoDb(weather_features=features, cities=registry)

    before = await AnalyticsRepository(db).diurnal(1, NOW)
    assert {cell.city for cell in before.cells} == {"Barcelona", "Madrid"}

    # ``DELETE /cities/Barcelona``: the station's rows stay, the station goes.
    registry.documents = [{"name": "Madrid", "name_key": "madrid"}]

    after = await AnalyticsRepository(db).diurnal(1, NOW)
    assert {cell.city for cell in after.cells} == {"Madrid"}


async def test_diurnal_filters_requested_cities_against_active_registry():
    features = FakeMongoCollection(
        [
            _hourly("Madrid", 12, 25.0),
            _hourly("Barcelona", 12, 22.0),
            _hourly("Valencia", 12, 27.0),
            _hourly("Pasadena", 12, 30.0),  # unregistered / deleted
        ]
    )
    registry = _registry("Barcelona", "Madrid", "Valencia")
    db = FakeMongoDb(weather_features=features, cities=registry)
    repo = AnalyticsRepository(db)

    filtered = await repo.diurnal(7, NOW, cities=["valencia", "MADRID", "Pasadena"])
    assert sorted({cell.city for cell in filtered.cells}) == ["Madrid", "Valencia"]
    assert len(filtered.cells) == 2 * 24
    assert features.aggregate_calls[-1]["pipeline"][0]["$match"]["city"]["$in"] == [
        "Madrid",
        "Valencia",
    ]
    noon = {cell.city: cell.tmean for cell in filtered.cells if cell.hour == 12}
    assert noon == {"Madrid": 25.0, "Valencia": 27.0}

    # Unknown-only filter short-circuits cleanly with zero Mongo aggregation
    calls_before = len(features.aggregate_calls)
    empty = await repo.diurnal(7, NOW, cities=["Atlantis"])
    assert empty.cells == []
    assert len(features.aggregate_calls) == calls_before
