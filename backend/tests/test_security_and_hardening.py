"""Security hardening, CORS-preserving 500s, rate limits, cache partitioning, and coercion."""

from __future__ import annotations

import math

import pytest
from httpx import ASGITransport, AsyncClient

from app.core import cache as cache_module
from app.core.cache import TTLCache
from app.core.coerce import sanitize_json_value, to_float, to_int
from app.core.config import Settings
from app.core.rate_limit import TokenBucketLimiter, caller_key
from app.main import create_app
from app.repositories.city_repo import get_city_repo
from tests.conftest import CITY_WRITES_TOKEN

# ---------------------------------------------------------------------------
# CORS-preserving 500 + Security Headers + Tightened CORS
# ---------------------------------------------------------------------------


async def test_unhandled_500_preserves_cors_and_security_headers(app):
    async def boom() -> None:
        raise RuntimeError("SECRET-db-password")

    app.add_api_route("/api/v1/boom-cors", boom, methods=["GET"])

    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        allowed = await client.get("/api/v1/boom-cors", headers={"Origin": "http://example.com"})
        denied = await client.get("/api/v1/boom-cors", headers={"Origin": "http://evil.test"})

    assert allowed.status_code == 500
    assert allowed.headers.get("access-control-allow-origin") == "http://example.com"
    assert allowed.headers.get("x-content-type-options") == "nosniff"
    assert allowed.headers.get("x-frame-options") == "DENY"
    assert allowed.headers.get("referrer-policy") == "strict-origin-when-cross-origin"
    assert "geolocation=()" in allowed.headers.get("permissions-policy", "")
    body = allowed.json()
    assert body["error"]["code"] == "internal_error"
    assert body["error"]["message"] == "Internal server error"
    assert body["error"]["request_id"] == allowed.headers["x-request-id"]
    assert "SECRET-db-password" not in allowed.text

    assert denied.status_code == 500
    assert "access-control-allow-origin" not in denied.headers


async def test_security_headers_present_on_success_and_404(client):
    for path, expected_status in (("/api/v1/health", 200), ("/api/v1/missing", 404)):
        res = await client.get(path)
        assert res.status_code == expected_status
        assert res.headers["x-content-type-options"] == "nosniff"
        assert res.headers["x-frame-options"] == "DENY"
        assert res.headers["referrer-policy"] == "strict-origin-when-cross-origin"
        assert res.headers["permissions-policy"] == "geolocation=(), camera=(), microphone=()"


async def test_cors_tightened_no_credentials_and_explicit_methods(client):
    res = await client.options(
        "/api/v1/cities",
        headers={
            "Origin": "http://example.com",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Authorization, Content-Type",
        },
    )
    assert res.status_code == 200
    assert "access-control-allow-credentials" not in res.headers
    allowed_methods = {m.strip() for m in res.headers["access-control-allow-methods"].split(",")}
    assert allowed_methods == {"GET", "HEAD", "POST", "DELETE", "OPTIONS"}

    get_res = await client.get("/api/v1/health", headers={"Origin": "http://example.com"})
    exposed = get_res.headers["access-control-expose-headers"].lower()
    assert "x-ratelimit-remaining" in exposed
    assert "retry-after" in exposed


# ---------------------------------------------------------------------------
# Rate limiting (unit + route integration)
# ---------------------------------------------------------------------------


def test_token_bucket_refills_and_evicts_lru():
    clock = {"now": 100.0}
    limiter = TokenBucketLimiter(max_buckets=2, clock=lambda: clock["now"])

    allowed, rem, retry = limiter.allow("s", "k1", capacity=2, refill_per_second=1.0)
    assert (allowed, rem, retry) == (True, 1, 0)
    allowed, rem, retry = limiter.allow("s", "k1", capacity=2, refill_per_second=1.0)
    assert (allowed, rem, retry) == (True, 0, 0)
    allowed, rem, retry = limiter.allow("s", "k1", capacity=2, refill_per_second=1.0)
    assert allowed is False and rem == 0 and retry >= 1

    # Refill after 1.1s allows another request.
    clock["now"] += 1.1
    allowed, rem, _ = limiter.allow("s", "k1", capacity=2, refill_per_second=1.0)
    assert allowed is True and rem == 0

    # LRU cap: inserting two more distinct keys evicts the oldest.
    limiter.allow("s", "k2", capacity=2, refill_per_second=1.0)
    limiter.allow("s", "k3", capacity=2, refill_per_second=1.0)
    assert len(limiter._buckets) == 2


def test_caller_key_hashes_client_ip_without_storing_raw_ip():
    from starlette.requests import Request

    req = Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/",
            "headers": [(b"x-forwarded-for", b"203.0.113.42, 10.0.0.1")],
        }
    )
    key = caller_key(req)
    assert len(key) == 16
    assert "203.0.113.42" not in key
    assert "10.0.0.1" not in key


def test_caller_key_selects_rightmost_trusted_proxy_hop_and_falls_back_cleanly():
    from starlette.requests import Request

    def _req(
        xff: list[bytes] | None = None,
        client: tuple[str, int] | None = ("198.51.100.10", 54321),
    ) -> Request:
        headers = [(b"x-forwarded-for", val) for val in (xff or [])]
        scope: dict = {"type": "http", "method": "GET", "path": "/", "headers": headers}
        if client is not None:
            scope["client"] = client
        return Request(scope)

    # Single trusted proxy (default=1): leftmost spoofed hops are ignored; real
    # rightmost hop appended by proxy wins.
    direct_from_proxy = caller_key(_req([b"198.51.100.7"]))
    spoofed_one = caller_key(_req([b"1.1.1.1, 198.51.100.7"]))
    spoofed_chain = caller_key(_req([b"2.2.2.2, 3.3.3.3, 198.51.100.7"]))
    multi_header = caller_key(_req([b"4.4.4.4", b"198.51.100.7"]))
    assert direct_from_proxy == spoofed_one == spoofed_chain == multi_header

    # Two trusted proxies: parts[-2] selects the client IP behind the outer proxy.
    two_hops = caller_key(_req([b"9.9.9.9, 198.51.100.7, 10.0.0.5"]), trusted_proxy_hops=2)
    assert two_hops == direct_from_proxy

    # trusted_proxy_hops=0 ignores XFF completely and uses request.client.host.
    client_key = caller_key(_req(None, client=("198.51.100.10", 1234)), trusted_proxy_hops=1)
    assert caller_key(_req([b"1.2.3.4"]), trusted_proxy_hops=0) == client_key

    # Blank XFF or fewer hops than trusted_proxy_hops falls back cleanly to client.host.
    assert caller_key(_req([b" ,  "]), trusted_proxy_hops=1) == client_key
    assert caller_key(_req([b"198.51.100.7"]), trusted_proxy_hops=2) == client_key
    assert caller_key(_req(None, client=None), trusted_proxy_hops=1) != client_key


async def test_rotating_spoofed_leftmost_xff_cannot_bypass_rate_limit(app, client, write_auth):
    # Behind 1 trusted proxy appending real client IP 198.51.100.99 on the right,
    # rotating fake leftmost XFF IPs must share one bucket and still hit 429 on #11.
    for index in range(10):
        res = await client.delete(
            f"/api/v1/cities/Spoof{index}",
            headers={**write_auth, "X-Forwarded-For": f"192.0.2.{index + 1}, 198.51.100.99"},
        )
        assert res.status_code == 404

    blocked = await client.delete(
        "/api/v1/cities/Spoof10",
        headers={**write_auth, "X-Forwarded-For": "192.0.2.250, 198.51.100.99"},
    )
    assert blocked.status_code == 429
    assert blocked.json()["error"]["code"] == "too_many_requests"
    assert len(app.state.rate_limiter._buckets) == 1


async def test_two_trusted_proxy_hops_isolates_netlify_pop_visitors(app, client):
    """Netlify Edge -> Render LB appends 2 hops; users on one PoP must not share a bucket."""
    app.state.settings.trusted_proxy_hops = 2
    app.state.rate_limiter.clear()

    netlify_pop = "54.230.10.20"
    # Visitor A exhausts all 30 req/min on /geo/search behind the shared Netlify PoP.
    for _ in range(30):
        res = await client.get(
            "/api/v1/geo/search",
            params={"q": "Madrid"},
            headers={"X-Forwarded-For": f"198.51.100.11, {netlify_pop}"},
        )
        assert res.status_code == 200

    # Rotating spoofed leftmost IPs still hits Visitor A's exhausted bucket.
    blocked_a = await client.get(
        "/api/v1/geo/search",
        params={"q": "Madrid"},
        headers={"X-Forwarded-For": f"192.0.2.99, 198.51.100.11, {netlify_pop}"},
    )
    assert blocked_a.status_code == 429

    # Visitor B behind the exact same Netlify PoP gets an independent bucket.
    allowed_b = await client.get(
        "/api/v1/geo/search",
        params={"q": "Madrid"},
        headers={"X-Forwarded-For": f"198.51.100.22, {netlify_pop}"},
    )
    assert allowed_b.status_code == 200
    assert len(app.state.rate_limiter._buckets) == 2


async def test_rate_limit_on_city_writes_returns_429_envelope(client, write_auth):
    # 10 writes/min allowed; 11th returns 429 with Retry-After before hitting repo.
    for index in range(10):
        res = await client.delete(f"/api/v1/cities/Nope{index}", headers=write_auth)
        assert res.status_code == 404
        assert "x-ratelimit-remaining" in res.headers

    blocked = await client.delete("/api/v1/cities/Nope10", headers=write_auth)
    assert blocked.status_code == 429
    assert blocked.json()["error"]["code"] == "too_many_requests"
    assert int(blocked.headers["retry-after"]) >= 1
    assert blocked.headers["x-ratelimit-remaining"] == "0"


async def test_rate_limit_on_geo_search_and_can_be_disabled(client, city_repo):
    for _ in range(30):
        res = await client.get("/api/v1/geo/search", params={"q": "Valencia"})
        assert res.status_code == 200
    blocked = await client.get("/api/v1/geo/search", params={"q": "Valencia"})
    assert blocked.status_code == 429
    assert blocked.json()["error"]["code"] == "too_many_requests"

    # Explicit disable flag bypasses throttling cleanly.
    unthrottled = create_app(
        Settings(_env_file=None, city_writes_token=CITY_WRITES_TOKEN, rate_limit_enabled=False)
    )
    unthrottled.dependency_overrides[get_city_repo] = lambda: city_repo
    async with AsyncClient(transport=ASGITransport(app=unthrottled), base_url="http://test") as c:
        for index in range(12):
            res = await c.delete(
                f"/api/v1/cities/Missing{index}",
                headers={"Authorization": f"Bearer {CITY_WRITES_TOKEN}"},
            )
            assert res.status_code == 404


# ---------------------------------------------------------------------------
# Path/query length bounds + partitioned proxy_cache + single-serialize cached_json
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        f"/api/v1/weather/current/{'M' * 101}",
        f"/api/v1/weather/history/{'M' * 101}",
        f"/api/v1/predictions/{'M' * 101}",
        f"/api/v1/benchmark/{'M' * 101}",
        f"/api/v1/geo/search?q={'M' * 101}",
    ],
)
async def test_overlong_city_or_query_is_rejected_with_422_envelope(client, url):
    res = await client.get(url)
    assert res.status_code == 422
    assert res.json()["error"]["code"] == "validation_error"


async def test_proxy_cache_flood_cannot_evict_core_caches(app, client, city_repo):
    app.state.settings.rate_limit_enabled = False
    # Prime core cache.
    assert (await client.get("/api/v1/cities")).status_code == 200
    assert (await client.get("/api/v1/weather/current")).status_code == 200
    assert city_repo.calls.count("list") == 1

    # Flood external proxy route with more unique queries than proxy_cache capacity.
    for index in range(150):
        res = await client.get("/api/v1/geo/search", params={"q": f"place-{index}"})
        assert res.status_code == 200

    assert len(app.state.proxy_cache) == app.state.proxy_cache.max_entries
    # Core cache entry survived completely untouched.
    assert (await client.get("/api/v1/cities")).status_code == 200
    assert city_repo.calls.count("list") == 1


async def test_high_cardinality_parameterized_routes_use_proxy_cache_not_core_cache(
    app, client, weather_repo, city_repo
):
    """Regression (P1-1): diurnal/verification/benchmark/shadow floods cannot evict core_cache."""
    from datetime import datetime

    from app.repositories.analytics_repo import get_analytics_repo
    from app.schemas.analytics import DiurnalResponse

    class _StubAnalytics:
        async def diurnal(self, days: int, now: datetime, cities: list[str] | None = None):
            return DiurnalResponse(days=days, generated_at=now, cells=[])

    app.dependency_overrides[get_analytics_repo] = lambda: _StubAnalytics()
    app.state.settings.rate_limit_enabled = False

    # Prime core hot routes.
    assert (await client.get("/api/v1/weather/current")).status_code == 200
    assert (await client.get("/api/v1/cities")).status_code == 200
    weather_calls_before = weather_repo.calls.count("latest_per_city")
    assert weather_calls_before == 1
    assert city_repo.calls.count("list") == 1

    # Flood high-cardinality integer routes past core_cache max_entries (128).
    for days in range(1, 135):
        res = await client.get("/api/v1/analytics/diurnal", params={"days": days})
        assert res.status_code == 200
    for days in range(1, 15):
        res = await client.get("/api/v1/models/verification", params={"days": days})
        assert res.status_code == 200
    for hours in range(1, 15):
        res = await client.get("/api/v1/benchmark", params={"hours": hours})
        assert res.status_code == 200
    for limit in range(1, 15):
        res = await client.get("/api/v1/models/shadow", params={"limit": limit})
        assert res.status_code == 200

    # None of these high-cardinality prefixes ever entered core_cache.
    core_keys = list(app.state.ttl_cache._entries)
    assert not any(
        key.startswith(
            ("analytics:diurnal:", "models:verification:", "benchmark:summary:", "models:shadow:")
        )
        for key in core_keys
    )
    assert len(app.state.proxy_cache) == app.state.proxy_cache.max_entries

    # Core hot routes survived without a single eviction (zero extra repo calls on re-read).
    weather_calls_after_flood = weather_repo.calls.count("latest_per_city")
    city_calls_after_flood = city_repo.calls.count("list")
    assert weather_calls_after_flood == weather_calls_before
    assert (await client.get("/api/v1/weather/current")).status_code == 200
    assert (await client.get("/api/v1/cities")).status_code == 200
    assert weather_repo.calls.count("latest_per_city") == weather_calls_after_flood
    assert city_repo.calls.count("list") == city_calls_after_flood
    assert app.state.ttl_cache.stats()["evictions"] == 0


async def test_models_stage_rejects_bogus_values_with_422_and_never_enters_core_cache(
    app, client, model_repo, city_repo
):
    # Prime core cache with /cities.
    assert (await client.get("/api/v1/cities")).status_code == 200
    assert city_repo.calls.count("list") == 1

    # Valid stages succeed.
    for stage in ("production", "staging", "superseded"):
        ok = await client.get("/api/v1/models", params={"stage": stage})
        assert ok.status_code == 200
    calls_before = model_repo.calls.count("list_models")

    # Arbitrary stage values fail fast with 422 before touching repo or core_cache.
    for index in range(15):
        bad = await client.get("/api/v1/models", params={"stage": f"bogus-{index}"})
        assert bad.status_code == 422
        assert bad.json()["error"]["code"] == "validation_error"

    assert model_repo.calls.count("list_models") == calls_before
    assert not any("bogus" in key for key in app.state.ttl_cache._entries)
    # Core /cities entry was never evicted.
    assert (await client.get("/api/v1/cities")).status_code == 200
    assert city_repo.calls.count("list") == 1


async def test_cached_json_serializes_once_across_cold_hit_and_304(client, monkeypatch):
    calls = 0
    real_serialize = cache_module.serialize_payload

    def counting_serialize(payload):
        nonlocal calls
        calls += 1
        return real_serialize(payload)

    monkeypatch.setattr(cache_module, "serialize_payload", counting_serialize)

    first = await client.get("/api/v1/models")
    second = await client.get("/api/v1/models")
    third = await client.get("/api/v1/models", headers={"If-None-Match": first.headers["etag"]})

    assert first.status_code == 200
    assert second.status_code == 200
    assert second.content == first.content
    assert third.status_code == 304
    assert calls == 1


def test_ttl_cache_clear_drops_inflight_and_tracks_stats():
    cache = TTLCache(max_entries=1)
    assert cache.get("missing") is None
    cache.set("a", {"x": 1}, '"e1"', 60, body=b'{"x":1}')
    assert cache.get_entry("a") == ({"x": 1}, b'{"x":1}', '"e1"')
    cache.set("b", {"x": 2}, '"e2"', 60, body=b'{"x":2}')  # evicts "a"
    stats = cache.stats()
    assert stats == {"entries": 1, "max_entries": 1, "hits": 1, "misses": 1, "evictions": 1}

    cache._inflight["pending"] = object()  # type: ignore[assignment]
    cache.clear()
    assert len(cache) == 0
    assert cache._inflight == {}


# ---------------------------------------------------------------------------
# Non-finite float guard (NaN / Inf)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [float("nan"), float("inf"), float("-inf"), "NaN", "nan", "Infinity", "-inf", "inf"],
)
def test_coerce_rejects_non_finite_floats(raw):
    assert to_float(raw) is None
    assert to_int(raw) is None


def test_sanitize_json_value_cleans_nested_non_finite_values():
    cleaned = sanitize_json_value(
        {
            "ok": 1.5,
            "nan": math.nan,
            "inf": math.inf,
            "nested": [1, float("-inf"), {"bad": math.nan, "flag": True}],
        }
    )
    assert cleaned == {
        "ok": 1.5,
        "nan": None,
        "inf": None,
        "nested": [1, None, {"bad": None, "flag": True}],
    }


# ---------------------------------------------------------------------------
# Settings DI on /health, per-app analytics semaphore, legacy Deprecation, OpenAPI
# ---------------------------------------------------------------------------


async def test_health_reads_app_state_settings_not_global_singleton():
    custom = Settings(_env_file=None, service_name="custom-weather", app_version="9.9.9")
    application = create_app(custom)
    async with AsyncClient(transport=ASGITransport(app=application), base_url="http://test") as c:
        res = await c.get("/api/v1/health")
    assert res.status_code == 200
    assert res.json()["service"] == "custom-weather"
    assert res.json()["version"] == "9.9.9"


def test_analytics_semaphore_is_isolated_per_app_instance():
    app_a = create_app(Settings(_env_file=None))
    app_b = create_app(Settings(_env_file=None))
    assert app_a.state.analytics_semaphore is not app_b.state.analytics_semaphore


async def test_legacy_api_mount_emits_rfc8594_deprecation_and_successor_link(client):
    legacy = await client.get("/api/health")
    canonical = await client.get("/api/v1/health")

    assert legacy.headers["deprecation"] == "true"
    assert legacy.headers["link"] == '</api/v1/health>; rel="successor-version"'
    assert "deprecation" not in canonical.headers
    assert "link" not in canonical.headers


async def test_legacy_link_header_blocks_crlf_and_rfc8288_injection(client):
    # Unmatched legacy paths must not emit Deprecation or Link headers at all.
    for raw_path in (
        "/api/foo%0d%0aSet-Cookie:%20pwn=1",
        "/api/foo%3E;rel=%22evil%22",
    ):
        unmatched = await client.get(raw_path)
        assert unmatched.status_code == 404
        assert "deprecation" not in unmatched.headers
        assert "link" not in unmatched.headers
        assert "set-cookie" not in unmatched.headers

    # Matched legacy paths with attacker-controlled path params must strictly
    # percent-encode control, angle-bracket, semicolon, and quote characters.
    crlf = await client.get("/api/weather/current/foo%0d%0aSet-Cookie:%20pwn=1")
    assert crlf.headers["deprecation"] == "true"
    crlf_link = crlf.headers["link"]
    assert "\r" not in crlf_link and "\n" not in crlf_link
    assert "set-cookie" not in crlf.headers
    assert (
        crlf_link
        == '</api/v1/weather/current/foo%0D%0ASet-Cookie%3A%20pwn%3D1>; rel="successor-version"'
    )

    angle = await client.get("/api/weather/current/foo%3E;rel=%22evil%22")
    assert angle.headers["deprecation"] == "true"
    assert (
        angle.headers["link"]
        == '</api/v1/weather/current/foo%3E%3Brel%3D%22evil%22>; rel="successor-version"'
    )
    assert angle.headers["link"].count(">") == 1


async def test_openapi_uses_error_envelope_for_422_and_types_metrics_and_ready(client):
    schema = (await client.get("/openapi.json")).json()
    schemas = schema["components"]["schemas"]

    assert "ErrorEnvelope" in schemas
    assert "ErrorDetail" in schemas
    assert "ValidationFieldError" in schemas
    assert "MetricsResponse" in schemas
    assert "ReadyResponse" in schemas
    assert "HTTPValidationError" not in schemas

    # Every 422 response across the spec points to ErrorEnvelope.
    found_422 = 0
    for path_item in schema["paths"].values():
        for operation in path_item.values():
            if not isinstance(operation, dict):
                continue
            resp = operation.get("responses", {}).get("422")
            if resp is not None:
                found_422 += 1
                ref = resp["content"]["application/json"]["schema"]["$ref"]
                assert ref == "#/components/schemas/ErrorEnvelope"
    assert found_422 > 0
