"""Bounded-memory in-process token-bucket rate limiter for writes and external proxies.

Keys are truncated SHA-256 digests of the caller IP (the rightmost proxy-appended
``X-Forwarded-For`` hop selected by ``trusted_proxy_hops``, falling back to
``request.client.host``), so raw IP addresses are never stored in memory or
logged and attacker-supplied leftmost hops cannot bypass throttling.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

from fastapi import Request

from app.core.errors import APIError

DEFAULT_MAX_BUCKETS = 512

#: Write throttle (``POST /cities``, ``DELETE /cities/{name}``): brute-force
#: defense on the shared ``CITY_WRITES_TOKEN``.
CITY_WRITES_LIMIT_PER_MINUTE = 10
#: External proxy throttle (``/geo/search``, ``/map/aircraft``): protects
#: OpenSky's 400 credits/day budget and Render's 0.1-CPU instance.
PROXY_LIMIT_PER_MINUTE = 30


@dataclass
class _Bucket:
    tokens: float
    updated_at: float


def caller_key(request: Request, *, trusted_proxy_hops: int = 1) -> str:
    """Privacy-preserving caller key (truncated SHA-256 of client IP).

    Selects the proxy-appended entry ``parts[-trusted_proxy_hops]`` from
    ``X-Forwarded-For`` when ``trusted_proxy_hops > 0`` and enough hops are
    present, so an attacker rotating spoofed leftmost hops cannot bypass rate
    limits or evict LRU buckets. Falls back to ``request.client.host`` when
    ``trusted_proxy_hops <= 0`` or the header has fewer hops than expected.
    """
    raw_ip: str | None = None
    if trusted_proxy_hops > 0:
        parts = [
            part.strip()
            for header in request.headers.getlist("x-forwarded-for")
            for part in header.split(",")
            if part.strip()
        ]
        if len(parts) >= trusted_proxy_hops:
            raw_ip = parts[-trusted_proxy_hops]
    if not raw_ip:
        if request.client is not None and request.client.host:
            raw_ip = request.client.host
        else:
            raw_ip = "unknown"
    return hashlib.sha256(raw_ip.encode("utf-8")).hexdigest()[:16]


class TokenBucketLimiter:
    """LRU-bounded token bucket keyed by ``(scope, hashed_caller_ip)``."""

    def __init__(
        self,
        *,
        max_buckets: int = DEFAULT_MAX_BUCKETS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_buckets = max(1, max_buckets)
        self._clock = clock
        self._buckets: OrderedDict[tuple[str, str], _Bucket] = OrderedDict()

    def allow(
        self,
        scope: str,
        key: str,
        *,
        capacity: int,
        refill_per_second: float,
    ) -> tuple[bool, int, int]:
        """Consume 1 token if available.

        Returns ``(allowed, remaining_tokens, retry_after_seconds)``.
        """
        now = self._clock()
        bucket_key = (scope, key)
        bucket = self._buckets.get(bucket_key)
        if bucket is None:
            tokens = float(capacity)
        else:
            elapsed = max(0.0, now - bucket.updated_at)
            tokens = min(float(capacity), bucket.tokens + elapsed * refill_per_second)

        if tokens >= 1.0:
            tokens -= 1.0
            self._buckets[bucket_key] = _Bucket(tokens=tokens, updated_at=now)
            self._buckets.move_to_end(bucket_key)
            while len(self._buckets) > self._max_buckets:
                self._buckets.popitem(last=False)
            return True, int(tokens), 0

        self._buckets[bucket_key] = _Bucket(tokens=tokens, updated_at=now)
        self._buckets.move_to_end(bucket_key)
        while len(self._buckets) > self._max_buckets:
            self._buckets.popitem(last=False)
        retry_after = max(1, math.ceil((1.0 - tokens) / refill_per_second))
        return False, 0, retry_after

    def clear(self) -> None:
        self._buckets.clear()


def _enforce(request: Request, *, scope: str, per_minute: int) -> None:
    settings = request.app.state.settings
    if not settings.rate_limit_enabled:
        return
    limiter: TokenBucketLimiter = request.app.state.rate_limiter
    allowed, remaining, retry_after = limiter.allow(
        scope,
        caller_key(request, trusted_proxy_hops=settings.trusted_proxy_hops),
        capacity=per_minute,
        refill_per_second=per_minute / 60.0,
    )
    request.state.rate_limit_remaining = remaining
    if not allowed:
        raise APIError(
            429,
            "too_many_requests",
            "Rate limit exceeded; retry later",
            headers={
                "Retry-After": str(retry_after),
                "X-RateLimit-Remaining": "0",
            },
        )


def rate_limit_city_writes(request: Request) -> None:
    """FastAPI dependency throttling ``POST/DELETE /cities``."""
    _enforce(request, scope="cities:write", per_minute=CITY_WRITES_LIMIT_PER_MINUTE)


def rate_limit_geo_search(request: Request) -> None:
    """FastAPI dependency throttling ``GET /geo/search``."""
    _enforce(request, scope="geo:search", per_minute=PROXY_LIMIT_PER_MINUTE)


def rate_limit_aircraft(request: Request) -> None:
    """FastAPI dependency throttling ``GET /map/aircraft``."""
    _enforce(request, scope="map:aircraft", per_minute=PROXY_LIMIT_PER_MINUTE)


def rate_limit_spain_live(request: Request) -> None:
    """FastAPI dependency throttling ``GET /map/spain-live``."""
    _enforce(request, scope="map:spain-live", per_minute=PROXY_LIMIT_PER_MINUTE)
