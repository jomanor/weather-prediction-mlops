"""Real-time aircraft overlay: bbox validation, caching, clamping and failures.

The upstream is an ``httpx.MockTransport``; nothing here touches the network.
"""

from datetime import datetime, timezone

import httpx
import pytest

from app.core.config import Settings
from app.services.air_traffic import AirTrafficService, get_air_traffic_service

BBOX = "-4.0,39.0,-3.0,40.0"


def state_row(
    icao24: str,
    *,
    callsign: str = "IBE123 ",
    lon: float = -3.5,
    lat: float = 39.5,
    altitude: float | None = 10_000.0,
    on_ground: bool = False,
    velocity: float | None = 240.0,
    heading: float | None = 90.0,
) -> list[object]:
    """An OpenSky state array in upstream column order."""
    return [
        icao24,
        callsign,
        "Spain",
        0,
        0,
        lon,
        lat,
        altitude,
        on_ground,
        velocity,
        heading,
    ]


def payload(*rows: object, epoch: int = 1_767_225_600) -> dict[str, object]:
    return {"time": epoch, "states": list(rows)}


def install(app, handler, *, provider: str = "opensky") -> AirTrafficService:
    service = AirTrafficService(
        Settings(
            _env_file=None,
            air_traffic_timeout_seconds=1.0,
            air_traffic_provider=provider,
        ),
        transport=httpx.MockTransport(handler),
    )
    app.dependency_overrides[get_air_traffic_service] = lambda: service
    return service


async def test_cache_hit_does_not_call_upstream_again(client, app):
    calls: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url)
        return httpx.Response(200, json=payload(state_row("abc123")))

    install(app, handler)

    responses = [await client.get("/api/map/aircraft", params={"bbox": BBOX}) for _ in range(5)]

    assert [response.status_code for response in responses] == [200] * 5
    assert len(calls) == 1
    body = responses[0].json()
    assert body["source"] == "opensky"
    assert body["aircraft"][0]["icao24"] == "abc123"
    # The body is ISO-8601 UTC, matching the rest of the API.
    assert datetime.fromisoformat(body["updated_at"].replace("Z", "+00:00")).tzinfo == timezone.utc
    assert responses[0].headers["cache-control"].startswith("public, max-age=60")


async def test_warm_cache_never_touches_the_network(client, app):
    calls: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url)
        # A second upstream call would fail the test loudly: the cache must be
        # the only path once the first response is stored.
        assert len(calls) == 1, "cache hit reached OpenSky"
        return httpx.Response(200, json=payload(state_row("abc123")))

    install(app, handler)

    first = await client.get("/api/map/aircraft", params={"bbox": BBOX})
    assert first.status_code == 200

    for _ in range(3):
        response = await client.get("/api/map/aircraft", params={"bbox": BBOX})
        assert response.status_code == 200
        assert response.json()["aircraft"][0]["icao24"] == "abc123"

    assert len(calls) == 1


async def test_bbox_is_rounded_before_the_cache_key_and_upstream_query(client, app):
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json=payload(state_row("abc123")))

    install(app, handler)

    await client.get("/api/map/aircraft", params={"bbox": "-4.04,39.02,-3.01,40.00"})
    await client.get("/api/map/aircraft", params={"bbox": "-4.0,39.0,-3.0,40.0"})

    assert len(calls) == 1
    assert calls[0].url.params["lomin"] == "-4.0"
    assert calls[0].url.params["lamax"] == "40.0"


async def test_bbox_wider_than_ten_degrees_is_rejected(client, app):
    calls: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover - must not run
        calls.append(request.url)
        return httpx.Response(200, json=payload())

    install(app, handler)

    wide = await client.get("/api/map/aircraft", params={"bbox": "-10,35,10,45"})
    assert wide.status_code == 400
    assert wide.json()["error"]["code"] == "bbox_too_large"
    assert calls == []


async def test_malformed_bbox_is_rejected(client, app):
    def handler(_request: httpx.Request) -> httpx.Response:  # pragma: no cover - must not run
        raise AssertionError("invalid bbox reached OpenSky")

    install(app, handler)

    for bbox in ("1,2,3", "a,b,c,d", "3,2,1,4", "0,0,1,1,2"):
        response = await client.get("/api/map/aircraft", params={"bbox": bbox})
        assert response.status_code == 400, bbox
        assert response.json()["error"]["code"] in {"invalid_bbox", "bbox_too_large"}


@pytest.mark.parametrize(
    ("name", "handler"),
    [
        (
            "429",
            lambda request: httpx.Response(429, json={"error": "rate limit"}),
        ),
        ("500", lambda request: httpx.Response(500, text="boom")),
        (
            "timeout",
            lambda request: (_ for _ in ()).throw(httpx.ReadTimeout("timed out", request=request)),
        ),
    ],
)
async def test_upstream_failures_become_a_machine_readable_503(client, app, name, handler):
    install(app, handler)

    response = await client.get("/api/map/aircraft", params={"bbox": BBOX})

    assert response.status_code == 503, name
    body = response.json()
    assert body["error"]["code"] == "air_traffic_unavailable"
    assert body["error"]["message"]
    assert body["error"]["request_id"]


async def test_failed_upstream_is_not_cached(client, app):
    calls: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url)
        if len(calls) == 1:
            return httpx.Response(503, text="boom")
        return httpx.Response(200, json=payload(state_row("abc123")))

    install(app, handler)

    failed = await client.get("/api/map/aircraft", params={"bbox": BBOX})
    assert failed.status_code == 503
    recovered = await client.get("/api/map/aircraft", params={"bbox": BBOX})
    assert recovered.status_code == 200
    assert len(calls) == 2


async def test_malformed_upstream_rows_are_skipped(client, app):
    rows = [
        state_row("good01"),
        ["short"],
        state_row("noloc", lon=None),  # type: ignore[arg-type]
        state_row("badground", on_ground="yes"),  # type: ignore[arg-type]
        state_row("good02", lat=None),  # type: ignore[arg-type]
        state_row("good03", on_ground=True),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload(*rows))

    install(app, handler)

    response = await client.get("/api/map/aircraft", params={"bbox": BBOX})

    assert response.status_code == 200
    aircraft = response.json()["aircraft"]
    assert [plane["icao24"] for plane in aircraft] == ["good01", "good03"]
    assert aircraft[1]["on_ground"] is True
    # Whitespace in the callsign is trimmed; empty would be null.
    assert aircraft[0]["callsign"] == "IBE123"


async def test_result_is_clamped_to_the_two_hundred_nearest(client, app):
    rows: list[list[object]] = []
    for index in range(200):
        rows.append(state_row(f"near{index:03d}", lon=index * 0.01, lat=40.0))
    for index in range(50):
        rows.append(state_row(f"far{index:03d}", lon=4.0 + index * 0.01, lat=40.0))

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload(*rows))

    install(app, handler)

    response = await client.get("/api/map/aircraft", params={"bbox": "-5,35,5,45"})

    assert response.status_code == 200
    aircraft = response.json()["aircraft"]
    assert len(aircraft) == 200
    ids = {plane["icao24"] for plane in aircraft}
    assert all(f"near{index:03d}" in ids for index in range(200))
    assert not any(icao.startswith("far") for icao in ids)


async def test_adsblol_provider_maps_aircraft_and_filters_to_bbox(client, app):
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(
            200,
            json={
                "now": 1_767_225_600_000,
                "ac": [
                    {
                        "hex": "abc123",
                        "flight": "IBE123  ",
                        "lat": 39.5,
                        "lon": -3.5,
                        "alt_baro": 30000,
                        "gs": 250,
                        "track": 90,
                    },
                    {
                        "hex": "def456",
                        "flight": "",
                        "lat": 39.5,
                        "lon": -3.5,
                        "alt_baro": "ground",
                    },
                    # Outside the requested viewport, even inside the radius.
                    {"hex": "outside", "lat": 45.0, "lon": -3.5, "alt_baro": 30000},
                ],
            },
        )

    install(app, handler, provider="adsblol")

    response = await client.get("/api/map/aircraft", params={"bbox": BBOX})

    assert response.status_code == 200
    body = response.json()
    assert body["source"] == "adsblol"
    assert [plane["icao24"] for plane in body["aircraft"]] == ["abc123", "def456"]
    first = body["aircraft"][0]
    assert first["callsign"] == "IBE123"
    assert first["altitude_m"] == pytest.approx(9144.0, abs=0.1)
    assert first["velocity_ms"] == pytest.approx(128.6, abs=0.1)
    assert body["aircraft"][1]["on_ground"] is True
    assert len(calls) == 1
    assert calls[0].url.path.startswith("/aviation/adsblol/v2/lat/39.5")
    assert "/dist/" in calls[0].url.path


async def test_adsbfi_provider_parses_aircraft_and_seconds_timestamp(client, app):
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(
            200,
            json={
                "now": 1_767_225_600.0,
                "aircraft": [
                    {
                        "hex": "abc123",
                        "flight": "IBE123  ",
                        "lat": 39.5,
                        "lon": -3.5,
                        "alt_baro": 30000,
                        "gs": 250,
                        "track": 90,
                    }
                ],
            },
        )

    install(app, handler, provider="adsbfi")

    response = await client.get("/api/map/aircraft", params={"bbox": BBOX})

    assert response.status_code == 200
    body = response.json()
    assert body["source"] == "adsbfi"
    assert body["aircraft"][0]["icao24"] == "abc123"
    assert len(calls) == 1
    assert calls[0].url.host == "meteoml.netlify.app"
    assert calls[0].url.path.startswith("/aviation/adsbfi/v2/lat/39.5")


async def test_auto_provider_falls_back_from_adsbfi_to_adsblol(client, app):
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if "/adsbfi/" in request.url.path:
            return httpx.Response(503, text="adsb.fi temporarily unavailable")
        return httpx.Response(
            200,
            json={
                "now": 1_767_225_600_000,
                "ac": [
                    {
                        "hex": "abc123",
                        "flight": "IBE123  ",
                        "lat": 39.5,
                        "lon": -3.5,
                        "alt_baro": 30000,
                        "gs": 250,
                        "track": 90,
                    }
                ],
            },
        )

    install(app, handler, provider="auto")

    response = await client.get("/api/map/aircraft", params={"bbox": BBOX})

    assert response.status_code == 200
    assert response.json()["source"] == "adsblol"
    assert len(seen) == 2
    assert seen[0].startswith("/aviation/adsbfi/")
    assert seen[1].startswith("/aviation/adsblol/")


async def test_disabled_overlay_answers_503_without_upstream(client, app):
    calls: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover - must not run
        calls.append(request.url)
        return httpx.Response(200, json=payload())

    install(app, handler)
    app.state.settings.air_traffic_enabled = False

    response = await client.get("/api/map/aircraft", params={"bbox": BBOX})

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "air_traffic_disabled"
    assert calls == []
