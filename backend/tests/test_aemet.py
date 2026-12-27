"""AEMET service: parser, two-step flow, retries, decoding, cache, failure modes."""

import json
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest

from app.core.config import Settings
from app.services.aemet import AEMET_INE_CODES, AemetService, parse_forecast

FIXTURE = Path(__file__).parent / "fixtures" / "aemet_almeria_horaria.json"
UTC = timezone.utc


def _settings(**overrides) -> Settings:
    values = {
        "aemet_api_key": "test-key",
        "aemet_retries": 3,
        "aemet_backoff_seconds": 0.0,
        "aemet_cache_ttl_seconds": 3600,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


@pytest.fixture
def fixture_bytes() -> bytes:
    return FIXTURE.read_bytes()


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def test_fixture_is_really_iso_8859_15(fixture_bytes):
    assert b"\xc3\xad" not in fixture_bytes  # not UTF-8
    assert b"\xed" in fixture_bytes  # "í" in ISO-8859-15
    assert "Almería" in fixture_bytes.decode("iso-8859-15")


def test_parse_forecast_maps_hours_and_skips_blanks(fixture_bytes):
    payload = json.loads(fixture_bytes.decode("iso-8859-15"))

    issued_at, temps = parse_forecast(payload)

    # elaborado 2026-09-23T06:00 local (CEST, UTC+2)
    assert issued_at == datetime(2026, 9, 23, 4, 0, tzinfo=UTC)
    # hour 0 local -> 22:00Z the previous day
    assert temps[datetime(2026, 9, 22, 22, 0, tzinfo=UTC)] == 15.0
    # hour 14 local -> 12:00Z
    assert temps[datetime(2026, 9, 23, 12, 0, tzinfo=UTC)] == 28.0
    # hours 12 and 13 are empty strings: dropped, never 0
    assert datetime(2026, 9, 23, 10, 0, tzinfo=UTC) not in temps
    assert datetime(2026, 9, 23, 11, 0, tzinfo=UTC) not in temps


def test_parse_forecast_indexes_hours_without_metadata(fixture_bytes):
    payload = json.loads(fixture_bytes.decode("iso-8859-15"))

    _, temps = parse_forecast(payload)

    # second day has no "hora": values are 10..33 by index, hour = index
    assert temps[datetime(2026, 9, 24, 3, 0, tzinfo=UTC)] == 15.0  # local 05:00, value 15
    assert temps[datetime(2026, 9, 24, 21, 0, tzinfo=UTC)] == 33.0  # local 23:00, value 33
    assert len(temps) == 24 + 24 - 2  # two blank values dropped


def test_parse_forecast_accepts_periodo_value_variant():
    payload = [
        {
            "elaborado": "2026-09-23T06:00:00",
            "prediccion": {
                "dia": [
                    {
                        "fecha": "2026-09-23T00:00:00",
                        "temperatura": [
                            {"periodo": "07", "value": "18"},
                            {"periodo": "08", "value": "19.5"},
                            {"periodo": "09", "value": ""},
                        ],
                    }
                ]
            },
        }
    ]

    _, temps = parse_forecast(payload)

    assert temps[datetime(2026, 9, 23, 5, 0, tzinfo=UTC)] == 18.0
    assert temps[datetime(2026, 9, 23, 6, 0, tzinfo=UTC)] == 19.5
    assert len(temps) == 2


def test_parse_forecast_on_garbage_returns_empty():
    assert parse_forecast(None) == (None, {})
    assert parse_forecast([]) == (None, {})
    assert parse_forecast(["nope"]) == (None, {})
    assert (
        parse_forecast([{"prediccion": {"dia": [{"fecha": "bad", "temperatura": {"dato": [1]}}]}}])[
            1
        ]
        == {}
    )


# ---------------------------------------------------------------------------
# Two-step flow
# ---------------------------------------------------------------------------


def _handler(calls: list[str], fixture_bytes: bytes, datos_failures: int = 0):
    remaining = {"failures": datos_failures}

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if "municipio/horaria" in str(request.url):
            assert request.headers["api_key"] == "test-key"
            return httpx.Response(
                200,
                json={
                    "descripcion": "Éxito",
                    "estado": 200,
                    "datos": "https://opendata.aemet.es/datos/28079",
                    "metadatos": "https://opendata.aemet.es/metadatos/28079",
                },
            )
        if remaining["failures"]:
            remaining["failures"] -= 1
            return httpx.Response(404, text="Not Found")
        return httpx.Response(200, content=fixture_bytes, headers={"content-type": "text/plain"})

    return handler


async def test_forecast_retries_then_decodes_iso_8859_15(fixture_bytes):
    calls: list[str] = []
    service = AemetService(
        _settings(), transport=httpx.MockTransport(_handler(calls, fixture_bytes, datos_failures=2))
    )
    try:
        forecast = await service.forecast("Almería")
    finally:
        await service.aclose()

    assert forecast.available is True
    assert forecast.error is None
    assert forecast.temps[datetime(2026, 9, 22, 22, 0, tzinfo=UTC)] == 15.0
    assert len(calls) == 4  # 1 metadata + 2 failed datos + 1 success


async def test_forecast_uses_the_municipality_code(fixture_bytes):
    calls: list[str] = []
    service = AemetService(
        _settings(), transport=httpx.MockTransport(_handler(calls, fixture_bytes))
    )
    try:
        await service.forecast("Madrid")
    finally:
        await service.aclose()

    assert AEMET_INE_CODES["Madrid"] == "28079"
    assert calls[0].endswith("/prediccion/especifica/municipio/horaria/28079")


async def test_forecast_is_cached(fixture_bytes):
    calls: list[str] = []
    service = AemetService(
        _settings(), transport=httpx.MockTransport(_handler(calls, fixture_bytes))
    )
    try:
        first = await service.forecast("Madrid")
        second = await service.forecast("Madrid")
    finally:
        await service.aclose()

    assert first.available and second.available
    assert len(calls) == 2  # metadata + datos, once


async def test_forecast_without_api_key_does_not_call_the_api():
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover - must not run
        raise AssertionError("AEMET must not be called without a key")

    service = AemetService(_settings(aemet_api_key=None), transport=httpx.MockTransport(handler))
    try:
        forecast = await service.forecast("Madrid")
    finally:
        await service.aclose()

    assert forecast.available is False
    assert forecast.error == "AEMET_API_KEY is not configured"
    assert forecast.temps == {}
    assert service.configured is False


async def test_forecast_unknown_city_reports_it():
    service = AemetService(_settings())
    try:
        forecast = await service.forecast("Atlantis")
    finally:
        await service.aclose()

    assert forecast.available is False
    assert "Atlantis" in forecast.error


async def test_forecast_reports_api_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"estado": 429, "descripcion": "Too many requests"})

    service = AemetService(_settings(), transport=httpx.MockTransport(handler))
    try:
        forecast = await service.forecast("Madrid")
    finally:
        await service.aclose()

    assert forecast.available is False
    assert "429" in forecast.error
    assert forecast.temps == {}


async def test_forecast_gives_up_after_retries():
    def handler(request: httpx.Request) -> httpx.Response:
        if "municipio/horaria" in str(request.url):
            return httpx.Response(
                200, json={"estado": 200, "datos": "https://opendata.aemet.es/datos/28079"}
            )
        return httpx.Response(200, content=b"")

    service = AemetService(_settings(aemet_retries=2), transport=httpx.MockTransport(handler))
    try:
        forecast = await service.forecast("Madrid")
    finally:
        await service.aclose()

    assert forecast.available is False
    assert "2 attempts" in forecast.error


async def test_forecast_reports_empty_payload_as_error():
    def handler(request: httpx.Request) -> httpx.Response:
        if "municipio/horaria" in str(request.url):
            return httpx.Response(
                200, json={"estado": 200, "datos": "https://opendata.aemet.es/datos/28079"}
            )
        return httpx.Response(200, content=b"[]", headers={"content-type": "text/plain"})

    service = AemetService(_settings(), transport=httpx.MockTransport(handler))
    try:
        forecast = await service.forecast("Madrid")
    finally:
        await service.aclose()

    assert forecast.available is False
    assert "no hourly temperatures" in forecast.error


def test_aemet_ine_codes_cover_all_54_spanish_stations_and_52_provinces():
    assert len(AEMET_INE_CODES) == 54
    assert all(len(code) == 5 and code.isdigit() for code in AEMET_INE_CODES.values())
    # All 52 INE province prefixes 01..52 covered.
    provinces = {code[:2] for code in AEMET_INE_CODES.values()}
    assert provinces == {f"{num:02d}" for num in range(1, 53)}
    # Verified critical official codes + legacy stations.
    assert AEMET_INE_CODES["Las Palmas de Gran Canaria"] == "35016"
    assert AEMET_INE_CODES["Huelva"] == "21041"
    assert AEMET_INE_CODES["Ceuta"] == "51001"
    assert AEMET_INE_CODES["Melilla"] == "52001"
    assert AEMET_INE_CODES["Malaga"] == "29067"
    assert AEMET_INE_CODES["El Ejido"] == "04079"
    assert AEMET_INE_CODES["Paterna"] == "46190"


async def test_aemet_step2_http_429_does_not_retry_or_overwrite_retry_after_cooldown():
    """Regression (P1-3): datos HTTP 429 trips Retry-After cooldown once with zero retries."""
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if "municipio/horaria" in str(request.url):
            return httpx.Response(
                200,
                json={"estado": 200, "datos": "https://opendata.aemet.es/datos/28079"},
            )
        return httpx.Response(429, headers={"Retry-After": "300"}, text="Too Many Requests")

    service = AemetService(_settings(aemet_retries=3), transport=httpx.MockTransport(handler))
    try:
        forecast = await service.forecast("Madrid")
        status = service.circuit_status()
        fast_fail = await service.forecast("Barcelona")
    finally:
        await service.aclose()

    assert forecast.available is False
    assert "429" in (forecast.error or "")
    # Exactly 1 metadata + 1 datos call; no retries through the tripped cooldown!
    assert len(calls) == 2
    assert status["state"] == "open"
    assert status["retry_after_seconds"] > 250.0
    assert fast_fail.available is False
    assert "circuit open" in (fast_fail.error or "")
    assert len(calls) == 2


async def test_aemet_step1_estado_429_and_http_429_trip_cooldown_without_retries():
    """Regression (P1-3): step-1 estado=429 and HTTP 429 trip cooldown immediately."""
    estado_calls: list[str] = []

    def estado_handler(request: httpx.Request) -> httpx.Response:
        estado_calls.append(str(request.url))
        return httpx.Response(200, json={"estado": 429, "descripcion": "Limite superado"})

    service_estado = AemetService(
        _settings(aemet_retries=3), transport=httpx.MockTransport(estado_handler)
    )
    try:
        res_estado = await service_estado.forecast("Madrid")
        status_estado = service_estado.circuit_status()
        blocked_estado = await service_estado.forecast("Valencia")
    finally:
        await service_estado.aclose()

    assert res_estado.available is False
    assert "429" in (res_estado.error or "")
    assert len(estado_calls) == 1
    assert status_estado["state"] == "open"
    assert status_estado["retry_after_seconds"] > 50.0
    assert "circuit open" in (blocked_estado.error or "")
    assert len(estado_calls) == 1

    http_calls: list[str] = []

    def http_429_handler(request: httpx.Request) -> httpx.Response:
        http_calls.append(str(request.url))
        return httpx.Response(429, headers={"Retry-After": "180"}, text="Too Many Requests")

    service_http = AemetService(
        _settings(aemet_retries=3), transport=httpx.MockTransport(http_429_handler)
    )
    try:
        res_http = await service_http.forecast("Madrid")
        status_http = service_http.circuit_status()
    finally:
        await service_http.aclose()

    assert res_http.available is False
    assert "429" in (res_http.error or "")
    assert len(http_calls) == 1
    assert status_http["state"] == "open"
    assert status_http["retry_after_seconds"] > 150.0
