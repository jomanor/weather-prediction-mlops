"""Contract tests for the reusable conditional-JSON response helper."""

from __future__ import annotations

import re

from starlette.requests import Request

from app.core.http_cache import ETAG_HEX_LENGTH, conditional_json, serialize_payload
from app.schemas.city import City

MADRID = City(name="Madrid", country="ES", latitude=40.4168, longitude=-3.7038)


def _request(headers: dict[str, str] | None = None) -> Request:
    raw = [
        (key.lower().encode("latin-1"), value.encode("latin-1"))
        for key, value in (headers or {}).items()
    ]
    return Request({"type": "http", "method": "GET", "path": "/", "headers": raw})


def test_payload_serialisation_is_byte_stable() -> None:
    assert serialize_payload({"b": 2, "a": 1}) == b'{"a":1,"b":2}'
    assert serialize_payload(MADRID) == MADRID.model_dump_json().encode("utf-8")


def test_200_has_a_strong_etag_and_canonicalises_a_dict_body() -> None:
    response = conditional_json(_request(), {"b": 2, "a": 1})

    assert response.status_code == 200
    assert response.body == b'{"a":1,"b":2}'
    assert response.headers["content-type"] == "application/json"
    assert response.headers["cache-control"] == "public, max-age=0, must-revalidate"
    etag = response.headers["etag"]
    assert re.fullmatch(r'"[0-9a-f]{%d}"' % ETAG_HEX_LENGTH, etag)


def test_two_consecutive_responses_have_identical_bytes_and_etag() -> None:
    first = conditional_json(_request(), MADRID)
    second = conditional_json(_request(), MADRID)

    assert first.status_code == second.status_code == 200
    assert first.body == second.body
    assert first.headers["etag"] == second.headers["etag"]


def test_matching_if_none_match_returns_304_without_a_body() -> None:
    first = conditional_json(_request(), MADRID)

    second = conditional_json(_request({"If-None-Match": first.headers["etag"]}), MADRID)

    assert second.status_code == 304
    assert second.body == b""
    assert second.headers["etag"] == first.headers["etag"]
    assert second.headers["cache-control"] == first.headers["cache-control"]


def test_if_none_match_accepts_a_list_and_a_weak_tag() -> None:
    etag = conditional_json(_request(), MADRID).headers["etag"]

    listed = conditional_json(_request({"If-None-Match": f'"bogus",  {etag}'}), MADRID)
    weak = conditional_json(_request({"If-None-Match": f"W/{etag}"}), MADRID)
    star = conditional_json(_request({"If-None-Match": "*"}), MADRID)

    assert listed.status_code == weak.status_code == star.status_code == 304


def test_a_different_if_none_match_returns_the_full_body() -> None:
    first = conditional_json(_request(), MADRID)

    second = conditional_json(_request({"If-None-Match": '"bogus", "other"'}), MADRID)

    assert second.status_code == 200
    assert second.body == first.body


def test_max_age_is_configurable() -> None:
    response = conditional_json(_request(), MADRID, max_age=300)

    assert response.headers["cache-control"] == "public, max-age=300, must-revalidate"


async def test_head_returns_the_get_headers_and_no_body(client):
    """A monitor probing ``curl -I`` must see what a GET returns, not 405.

    FastAPI does not register HEAD for ``@router.get``; ``HeadToGet`` routes it
    as GET and drops the body, keeping Content-Length and the validator.
    """
    get = await client.get("/api/models")
    head = await client.head("/api/models")

    assert get.status_code == 200
    assert head.status_code == 200
    assert head.content == b""
    assert head.headers["content-length"] == get.headers["content-length"]
    assert head.headers["etag"] == get.headers["etag"]
