"""Behavioural tests for ``scripts/ingest_weather.py``.

These cover the bounded transport retry that keeps one provider stall from
costing a whole data cycle: at most two attempts, retried only for
``requests.Timeout`` / ``requests.ConnectionError``, with HTTP errors and
unparseable payloads still failing on the first attempt. Nothing here touches
the network or MongoDB, and no test sleeps for real (``provider_http._sleep``
is patched to record the backoff).

The exit-code contract is pinned end to end: ``ingest()`` returns 0 iff at
least one observation was stored.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone

import bson
import pytest
import requests
from pymongo.errors import BulkWriteError

from tests.conftest import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts"))

import ingest_weather as ig  # noqa: E402
import provider_http  # noqa: E402
import spain_cities as sc  # noqa: E402

UTC = timezone.utc
BASE_TS = int(datetime(2026, 1, 1, 0, 0, tzinfo=UTC).timestamp())


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeResponse:
    """Minimal ``requests.Response``: optional status error, fixed payload."""

    def __init__(self, payload: dict | None = None, status_error: Exception | None = None):
        self.payload = payload
        self.status_error = status_error

    def raise_for_status(self):
        if self.status_error is not None:
            raise self.status_error

    def json(self):
        if self.payload is None:
            raise ValueError("Expecting value: line 1 column 1 (char 0)")
        return self.payload


class FakeSession:
    """Records ``get`` calls and replays one scripted outcome per call.

    An outcome that is an exception instance is raised by ``get`` (transport
    failure); anything else is returned as the response.
    """

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls: list[tuple[str, dict, int]] = []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, dict(params or {}), timeout))
        if not self.outcomes:
            raise AssertionError("unexpected extra GET")
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


class FakeCollection:
    def __init__(self, docs=(), *, support_bulk: bool = True, bulk_error: Exception | None = None):
        self.docs = list(docs)
        self.writes: list[tuple[dict, dict, bool]] = []
        self.bulk_calls: list[tuple[list, bool]] = []
        self._support_bulk = support_bulk
        self._bulk_error = bulk_error

    def find(self, *args, **kwargs):
        return list(self.docs)

    def replace_one(self, selector, document, upsert=False):
        self.writes.append((dict(selector), document, upsert))

    def bulk_write(self, operations, ordered=True):
        if not self._support_bulk:
            raise TypeError(
                "BulkOperationBuilder.add_replace() got an unexpected keyword argument 'sort'"
            )
        ops = list(operations)
        self.bulk_calls.append((ops, ordered))
        if self._bulk_error is not None:
            raise self._bulk_error
        for op in ops:
            self.writes.append((dict(op._filter), op._doc, bool(op._upsert)))
        return None


class FakeDatabase:
    def __init__(self, cities: FakeCollection, raw: FakeCollection):
        self.collections = {ig.CITIES_COLLECTION: cities, ig.RAW_COLLECTION: raw}

    def __getitem__(self, name):
        return self.collections[name]


class FakeClient:
    def __init__(self, db: FakeDatabase):
        self.db = db

    def __getitem__(self, name):
        assert name == ig.DB_NAME, f"unexpected database {name!r}"
        return self.db


def _payload(city: str = "Madrid", timestamp: int = BASE_TS) -> dict:
    return {"city": city, "latitude": 40.4168, "current": {"time": timestamp}}


def _payload_without_time() -> dict:
    return {"city": "Madrid", "current": {}}


@pytest.fixture
def no_sleep(monkeypatch) -> list[float]:
    """Record requested backoffs instead of sleeping."""
    slept: list[float] = []
    monkeypatch.setattr(provider_http, "_sleep", slept.append)
    return slept


def _install(monkeypatch, session, cities: list[dict]) -> FakeCollection:
    """Point ``ingest()`` at the fake session and a fake ``raw_weather``."""
    raw = FakeCollection()
    db = FakeDatabase(FakeCollection(cities), raw)
    monkeypatch.setenv("MONGO_URI", "mongodb://fake")
    monkeypatch.setattr(ig.requests, "Session", lambda: session)
    monkeypatch.setattr(ig, "MongoClient", lambda uri, **kwargs: FakeClient(db))
    return raw


MADRID = [{"name": "Madrid", "latitude": 40.4168, "longitude": -3.7038}]


# ---------------------------------------------------------------------------
# The retry helper
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "error",
    [requests.ReadTimeout("read timeout=30"), requests.ConnectTimeout("connect timeout=30")],
)
def test_transport_errors_are_retried_once(error, no_sleep):
    session = FakeSession(error, FakeResponse(_payload()))

    response = ig._get_with_retry(session, ig.OPEN_METEO_URL, {"latitude": 1.0})

    assert response.payload["city"] == "Madrid"
    assert len(session.calls) == 2
    assert session.calls[0][0] == ig.OPEN_METEO_URL
    assert session.calls[0][2] == ig.REQUEST_TIMEOUT_S
    assert no_sleep == [ig.RETRY_BACKOFF_S]


def test_gives_up_after_two_attempts_even_if_a_third_would_succeed(no_sleep):
    session = FakeSession(
        requests.ReadTimeout("read timeout=30"),
        requests.ReadTimeout("read timeout=30"),
        FakeResponse(_payload()),
    )

    with pytest.raises(requests.ReadTimeout):
        ig._get_with_retry(session, ig.OPEN_METEO_URL, {})

    assert len(session.calls) == 2
    # The scripted successful third call is still pending: it was never made.
    assert len(session.outcomes) == 1
    assert no_sleep == [ig.RETRY_BACKOFF_S]


def test_http_error_is_not_retried(no_sleep):
    session = FakeSession(FakeResponse(status_error=requests.HTTPError("503 Server Error")))

    with pytest.raises(requests.HTTPError):
        ig.fetch_current(session, "Madrid", 40.4168, -3.7038)

    assert len(session.calls) == 1
    assert no_sleep == []


# ---------------------------------------------------------------------------
# ingest(): exit-code contract preserved
# ---------------------------------------------------------------------------


def test_timeout_once_then_success_stores_one_observation(monkeypatch, no_sleep):
    session = FakeSession(requests.ReadTimeout("read timeout=30"), FakeResponse(_payload()))
    raw = _install(monkeypatch, session, MADRID)

    assert ig.ingest() == 0

    assert len(session.calls) == 2
    assert no_sleep == [ig.RETRY_BACKOFF_S]
    assert len(raw.writes) == 1
    _, document, upsert = raw.writes[0]
    assert upsert is True
    assert document["_id"] == f"Madrid_{BASE_TS}"
    assert document["city"] == "Madrid"
    assert document["source"] == "live"


def test_every_attempt_timing_out_returns_one(monkeypatch, no_sleep, capsys):
    session = FakeSession(
        requests.ReadTimeout("read timeout=30"),
        requests.ReadTimeout("read timeout=30"),
    )
    raw = _install(monkeypatch, session, MADRID)

    assert ig.ingest() == 1

    assert len(session.calls) == 2
    assert no_sleep == [ig.RETRY_BACKOFF_S]
    assert raw.writes == []
    captured = capsys.readouterr()
    assert f"Stored 0/1 observation(s) in {ig.RAW_COLLECTION}." in captured.out
    assert "failed - Madrid:" in captured.err


def test_http_error_fails_first_attempt_and_returns_one(monkeypatch, no_sleep, capsys):
    session = FakeSession(FakeResponse(status_error=requests.HTTPError("503 Server Error")))
    raw = _install(monkeypatch, session, MADRID)

    assert ig.ingest() == 1

    assert len(session.calls) == 1
    assert no_sleep == []
    assert raw.writes == []
    assert "failed - Madrid: 503 Server Error" in capsys.readouterr().err


def test_unparseable_payload_is_not_retried(monkeypatch, no_sleep, capsys):
    session = FakeSession(FakeResponse(payload=None))
    raw = _install(monkeypatch, session, MADRID)

    assert ig.ingest() == 1

    assert len(session.calls) == 1
    assert no_sleep == []
    assert raw.writes == []
    assert "failed - Madrid: Expecting value" in capsys.readouterr().err


def test_empty_registry_returns_one_without_network(monkeypatch, capsys):
    def no_session():
        raise AssertionError("empty registry must not open a network session")

    monkeypatch.setenv("MONGO_URI", "mongodb://fake")
    monkeypatch.setattr(ig.requests, "Session", no_session)
    monkeypatch.setattr(
        ig,
        "MongoClient",
        lambda uri, **kwargs: FakeClient(FakeDatabase(FakeCollection(), FakeCollection())),
    )

    assert ig.ingest() == 1

    assert f"No stations in {ig.DB_NAME}.{ig.CITIES_COLLECTION}" in capsys.readouterr().err


def test_missing_timestamp_is_reported_without_writing(monkeypatch, no_sleep, capsys):
    session = FakeSession(FakeResponse(_payload_without_time()))
    raw = _install(monkeypatch, session, MADRID)

    assert ig.ingest() == 1

    assert len(session.calls) == 1
    assert raw.writes == []
    assert "response had no current.timestamp" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Batched multi-city ingest, graceful fallback, and lean raw_weather BSON
# ---------------------------------------------------------------------------


def _full_open_meteo_payload(
    city: str = "Madrid",
    lat: float = 40.4168,
    lon: float = -3.7038,
    timestamp: int = BASE_TS,
) -> dict:
    """Realistic uncompacted Open-Meteo response (~1,355 B BSON before compaction)."""
    return {
        "city": city,
        "latitude": lat,
        "longitude": lon,
        "generationtime_ms": 0.42,
        "utc_offset_seconds": 3600,
        "timezone": "Europe/Madrid",
        "timezone_abbreviation": "CET",
        "elevation": 667.0,
        "current_units": {
            "time": "unixtime",
            "interval": "seconds",
            "temperature_2m": "degC",
            "relative_humidity_2m": "%",
            "apparent_temperature": "degC",
            "is_day": "",
            "wind_speed_10m": "m/s",
            "wind_direction_10m": "deg",
            "wind_gusts_10m": "m/s",
            "precipitation": "mm",
            "rain": "mm",
            "showers": "mm",
            "weather_code": "wmo code",
            "cloud_cover": "%",
            "pressure_msl": "hPa",
            "surface_pressure": "hPa",
            "snowfall": "cm",
            "visibility": "m",
            "shortwave_radiation": "W/m2",
            "dew_point_2m": "degC",
            "uv_index": "",
            "cape": "J/kg",
            "wind_speed_80m": "m/s",
            "wind_direction_80m": "deg",
        },
        "current": {
            "time": timestamp,
            "interval": 900,
            "temperature_2m": 22.5,
            "relative_humidity_2m": 65.0,
            "apparent_temperature": 21.8,
            "is_day": 1.0,
            "wind_speed_10m": 4.2,
            "wind_direction_10m": 225.0,
            "wind_gusts_10m": 7.8,
            "precipitation": 0.0,
            "rain": 0.0,
            "showers": 0.0,
            "weather_code": 1.0,
            "cloud_cover": 20.0,
            "pressure_msl": 1015.2,
            "surface_pressure": 1014.1,
            "snowfall": 0.0,
            "visibility": 24000.0,
            "shortwave_radiation": 620.0,
            "dew_point_2m": 15.6,
            "uv_index": 5.2,
            "cape": 10.0,
            "wind_speed_80m": 6.1,
            "wind_direction_80m": 230.0,
        },
    }


def test_batched_54_city_ingest_uses_single_http_call_and_single_bulk_write(monkeypatch, no_sleep):
    registry = [
        {"name": city.name, "latitude": city.latitude, "longitude": city.longitude}
        for city in sc.SPAIN_CITIES
    ]
    sorted_cities = sorted((c["name"], c["latitude"], c["longitude"]) for c in registry)
    batch_response = [
        _full_open_meteo_payload(name, lat, lon, BASE_TS) for name, lat, lon in sorted_cities
    ]
    session = FakeSession(FakeResponse(batch_response))
    raw = _install(monkeypatch, session, registry)

    assert ig.ingest() == 0

    # All 54 cities fetched in ONE HTTP call and written in ONE unordered bulk_write!
    assert len(session.calls) == 1
    url, params, _timeout = session.calls[0]
    assert url == ig.OPEN_METEO_URL
    assert params["forecast_days"] == 0
    assert len(params["latitude"].split(",")) == 54
    assert len(params["longitude"].split(",")) == 54
    assert len(raw.bulk_calls) == 1
    ops, ordered = raw.bulk_calls[0]
    assert ordered is False
    assert len(ops) == 54
    assert len(raw.writes) == 54


def test_batched_ingest_chunks_when_registry_exceeds_max_batch_size(monkeypatch, no_sleep):
    monkeypatch.setattr(ig, "MAX_BATCH_SIZE", 2)
    three_cities = [
        {"name": "Alicante", "latitude": 38.3452, "longitude": -0.4810},
        {"name": "Bilbao", "latitude": 43.2630, "longitude": -2.9350},
        {"name": "Madrid", "latitude": 40.4168, "longitude": -3.7038},
    ]
    session = FakeSession(
        FakeResponse(
            [
                _full_open_meteo_payload("Alicante", 38.3452, -0.4810),
                _full_open_meteo_payload("Bilbao", 43.2630, -2.9350),
            ]
        ),
        FakeResponse(_full_open_meteo_payload("Madrid", 40.4168, -3.7038)),
    )
    raw = _install(monkeypatch, session, three_cities)

    assert ig.ingest() == 0
    assert len(session.calls) == 2
    assert len(raw.writes) == 3


def test_batch_failure_gracefully_falls_back_to_per_city_requests(monkeypatch, no_sleep, capsys):
    two_cities = [
        {"name": "Bilbao", "latitude": 43.2630, "longitude": -2.9350},
        {"name": "Madrid", "latitude": 40.4168, "longitude": -3.7038},
    ]
    # First call is the batched GET (503 -> triggers fallback);
    # next two are per-city fallback GETs (one succeeds, one fails -> partial ok).
    session = FakeSession(
        FakeResponse(status_error=requests.HTTPError("503 Batch Error")),
        FakeResponse(_full_open_meteo_payload("Bilbao", 43.2630, -2.9350)),
        FakeResponse(status_error=requests.HTTPError("500 City Error")),
    )
    monkeypatch.setattr(ig, "MAX_WORKERS", 1)
    raw = _install(monkeypatch, session, two_cities)

    assert ig.ingest() == 0

    assert len(session.calls) == 3
    assert len(raw.writes) == 1
    assert raw.writes[0][1]["city"] == "Bilbao"
    err = capsys.readouterr().err
    assert "falling back to per-city requests" in err
    assert "failed - Madrid:" in err


def test_batch_length_mismatch_falls_back_to_per_city_requests(monkeypatch, no_sleep):
    two_cities = [
        {"name": "Bilbao", "latitude": 43.2630, "longitude": -2.9350},
        {"name": "Madrid", "latitude": 40.4168, "longitude": -3.7038},
    ]
    # Batched response returns only 1 item instead of 2 -> triggers per-city fallback.
    session = FakeSession(
        FakeResponse([_full_open_meteo_payload("Bilbao", 43.2630, -2.9350)]),
        FakeResponse(_full_open_meteo_payload("Bilbao", 43.2630, -2.9350)),
        FakeResponse(_full_open_meteo_payload("Madrid", 40.4168, -3.7038)),
    )
    monkeypatch.setattr(ig, "MAX_WORKERS", 1)
    raw = _install(monkeypatch, session, two_cities)

    assert ig.ingest() == 0
    assert len(raw.writes) == 2


def test_compact_document_strips_metadata_and_cuts_bson_size_to_632_bytes():
    raw_response = _full_open_meteo_payload("Madrid", 40.4168, -3.7038, BASE_TS)
    uncompacted_doc = {
        "_id": f"Madrid_{BASE_TS}",
        "city": "Madrid",
        "fetched_at": datetime(2026, 1, 1, 0, 0, tzinfo=UTC),
        "timestamp": datetime(2026, 1, 1, 0, 0, tzinfo=UTC),
        "source": "live",
        "payload": raw_response,
    }
    compact_doc = ig.build_document(raw_response)
    assert compact_doc is not None

    payload = compact_doc["payload"]
    # Metadata stripped
    for stripped in (
        "current_units",
        "generationtime_ms",
        "timezone",
        "timezone_abbreviation",
        "city",
    ):
        assert stripped not in payload
    for stripped_cur in ("time", "interval", "showers", "uv_index"):
        assert stripped_cur not in payload["current"]

    # Every field read by pipeline/features.py & backend weather_repo.py preserved
    assert set(payload["current"]) == set(ig.CURRENT_VARIABLES)
    assert payload["latitude"] == 40.4168
    assert payload["longitude"] == -3.7038
    assert payload["utc_offset_seconds"] == 3600
    assert payload["elevation"] == 667
    assert type(payload["elevation"]) is int
    assert type(payload["current"]["relative_humidity_2m"]) is int
    assert type(payload["current"]["is_day"]) is int
    assert type(payload["current"]["weather_code"]) is int

    before_bytes = len(bson.BSON.encode(uncompacted_doc))
    after_bytes = len(bson.BSON.encode(compact_doc))
    assert before_bytes > 1300
    assert after_bytes <= 632
    assert after_bytes < before_bytes * 0.50


def test_partial_bulk_write_error_reports_failed_city_and_returns_zero():
    raw = FakeCollection(
        bulk_error=BulkWriteError({"writeErrors": [{"index": 1, "code": 121, "errmsg": "invalid"}]})
    )
    valid = [
        ("Bilbao", ig.build_document(_full_open_meteo_payload("Bilbao"))),
        ("Madrid", ig.build_document(_full_open_meteo_payload("Madrid"))),
    ]

    stored, failures = ig._write_documents(raw, valid)

    assert stored == 1
    assert len(failures) == 1
    assert failures[0].startswith("Madrid:")
