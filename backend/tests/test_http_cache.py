"""Contract tests for the reusable conditional-JSON response helper."""

from __future__ import annotations

import re

from starlette.requests import Request

from app.core.http_cache import ETAG_HEX_LENGTH, HeadToGet, conditional_json, serialize_payload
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


def test_if_none_match_strips_proxy_gzip_suffix_and_emits_vary() -> None:
    first = conditional_json(_request(), MADRID)
    etag = first.headers["etag"]
    gzip_etag = f'{etag[:-1]}-gzip"'

    assert first.headers["vary"] == "Accept-Encoding"

    strong_gz = conditional_json(_request({"If-None-Match": gzip_etag}), MADRID)
    weak_gz = conditional_json(_request({"If-None-Match": f"W/{gzip_etag}"}), MADRID)
    listed_gz = conditional_json(_request({"If-None-Match": f'"other", {gzip_etag}'}), MADRID)
    mismatched_gz = conditional_json(_request({"If-None-Match": '"deadbeef-gzip"'}), MADRID)

    for res in (strong_gz, weak_gz, listed_gz):
        assert res.status_code == 304
        assert res.body == b""
        assert res.headers["etag"] == etag
        assert res.headers["vary"] == "Accept-Encoding"

    assert mismatched_gz.status_code == 200
    assert mismatched_gz.body == first.body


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
    # Legacy deprecation headers still fire on HEAD because route propagates before start.
    assert head.headers["deprecation"] == "true"
    assert head.headers["link"] == '</api/v1/models>; rel="successor-version"'


async def test_head_to_get_preserves_outer_scope_method_and_propagates_route():
    """Uvicorn inspects the outer ``scope["method"]`` inside ``send()``.

    Mutating ``scope["method"] = "GET"`` in place makes Uvicorn raise
    ``RuntimeError: Response content shorter than Content-Length`` on real HEAD
    requests; ``HeadToGet`` must pass a copied inner scope and copy ``route``
    back onto the outer scope.
    """
    import pytest

    fake_route = object()
    outer_scope: dict[str, object] = {
        "type": "http",
        "method": "HEAD",
        "path": "/api/v1/models",
        "state": {},
    }
    observed_during_send: list[tuple[str, object, object, bytes | None]] = []

    async def inner_app(scope, receive, send):
        assert scope is not outer_scope
        assert scope["method"] == "GET"
        assert outer_scope["method"] == "HEAD"
        scope["route"] = fake_route
        scope["state"]["cache_hit"] = True
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-length", b"11")],
            }
        )
        await send({"type": "http.response.body", "body": b"hello world", "more_body": False})

    async def outer_send(message):
        observed_during_send.append(
            (
                str(message["type"]),
                outer_scope["method"],
                outer_scope.get("route"),
                message.get("body"),
            )
        )

    async def receive():
        return {"type": "http.request", "body": b""}

    middleware = HeadToGet(inner_app)
    await middleware(outer_scope, receive, outer_send)

    assert observed_during_send == [
        ("http.response.start", "HEAD", fake_route, None),
        ("http.response.body", "HEAD", fake_route, b""),
    ]
    assert outer_scope["method"] == "HEAD"
    assert outer_scope["route"] is fake_route
    assert outer_scope["state"] == {"cache_hit": True}

    # Even if the inner app raises after route matching, route is copied back
    # in ``finally:`` and outer method remains HEAD.
    error_scope: dict[str, object] = {"type": "http", "method": "HEAD", "path": "/api/v1/boom"}

    async def failing_app(scope, receive, send):
        scope["route"] = fake_route
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        await HeadToGet(failing_app)(error_scope, receive, outer_send)

    assert error_scope["method"] == "HEAD"
    assert error_scope["route"] is fake_route


async def test_gzip_compresses_large_responses_and_preserves_head_etag_and_vary(client):
    """P0-1: GZipMiddleware sits inside HeadToGet so GET/HEAD share Content-Length & ETag."""
    get = await client.get(
        "/api/v1/models",
        headers={"Accept-Encoding": "gzip", "Origin": "http://example.com"},
    )
    head = await client.head(
        "/api/v1/models",
        headers={"Accept-Encoding": "gzip", "Origin": "http://example.com"},
    )

    assert get.status_code == head.status_code == 200
    assert len(get.content) >= 500
    assert get.headers["content-encoding"] == "gzip"
    assert head.headers["content-encoding"] == "gzip"
    assert int(get.headers["content-length"]) < len(get.content)
    assert head.headers["content-length"] == get.headers["content-length"]
    assert head.headers["etag"] == get.headers["etag"]
    assert head.content == b""

    # Vary contains Accept-Encoding and Origin with zero duplicate tokens.
    vary_tokens = [token.strip().lower() for token in get.headers["vary"].split(",")]
    assert vary_tokens.count("accept-encoding") == 1
    assert vary_tokens.count("origin") == 1
    assert head.headers["vary"] == get.headers["vary"]

    # Small responses (<500 B) stay uncompressed without burning CPU.
    small = await client.get("/api/v1/health", headers={"Accept-Encoding": "gzip"})
    assert small.status_code == 200
    assert len(small.content) < 500
    assert "content-encoding" not in small.headers

    # 304 revalidation works for both exact ETag and proxy-appended -gzip ETag,
    # and emits Vary: Accept-Encoding cleanly without duplicates.
    etag = get.headers["etag"]
    proxy_gzip_etag = f'W/{etag[:-1]}-gzip"'
    for validator in (etag, proxy_gzip_etag):
        revalidated = await client.get(
            "/api/v1/models",
            headers={"If-None-Match": validator, "Accept-Encoding": "gzip"},
        )
        assert revalidated.status_code == 304
        assert revalidated.content == b""
        assert revalidated.headers["etag"] == etag
        reval_vary = [token.strip().lower() for token in revalidated.headers["vary"].split(",")]
        assert reval_vary.count("accept-encoding") == 1
