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

import pytest
import requests

from tests.conftest import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts"))

import ingest_weather as ig  # noqa: E402
import provider_http  # noqa: E402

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
    def __init__(self, docs=()):
        self.docs = list(docs)
        self.writes: list[tuple[dict, dict, bool]] = []

    def find(self, *args, **kwargs):
        return list(self.docs)

    def replace_one(self, selector, document, upsert=False):
        self.writes.append((dict(selector), document, upsert))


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
