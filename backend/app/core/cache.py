"""Single-process TTL cache + HTTP validators (ETag / Cache-Control / 304).

The API runs on exactly one Render instance, so there is no second process to
coordinate with: the cache is an ``OrderedDict`` with an expiry epoch per entry
and no locking or invalidation bus. Explicitness matters here — the absence of
thread-safety is deliberate, not an oversight. FastAPI executes all handlers for
a given app on a single event loop, so no lock is needed; if the deployment ever
grows a second worker or a thread pool, this has to change.

Eviction is LRU with a hard entry bound. Keys are partly caller-controlled (a
``city`` path segment), so without the bound a client walking names would grow
the process map without limit on a memory-constrained free instance. Both a
``get`` hit and a ``set`` mark an entry as most recently used.

Cold misses are single-flighted per key: concurrent callers of ``cached()`` for
the same key share one loader task instead of each hitting Mongo. The in-flight
map lives on the ``TTLCache`` instance (not the module) so separate apps/tests
cannot leak work into each other. ``delete()`` drops both the cached value and
the registration of a load racing with it, and a loader only stores its result
while it is still the registered load for its key — so an invalidation cannot be
undone by a loader that started before it.

ETags are derived from the serialized payload. A cache hit therefore never
touches Mongo to recompute its validator.
"""

from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, TypeVar

from fastapi import Request, Response

from app.core.http_cache import (
    conditional_bytes,
    etag_for,
    etag_from_bytes,
    if_none_match,
    serialize_payload,
)

T = TypeVar("T")

#: Entry bound for the process-wide core cache.
DEFAULT_MAX_ENTRIES = 128
#: Entry bound for caller-parameterized proxy/detail caches, isolated so
#: arbitrary queries on ``/geo/search`` or ``/map/aircraft`` cannot evict
#: core weather/model caches. Sized conservatively for 512 MB Render Free.
PROXY_MAX_ENTRIES = 64

#: TTL of a read whose payload changes as the hourly writers land rows
#: (``/weather/current``, ``/weather/series``). Short, so an observation is at
#: most one writer cycle plus this window old.
CACHE_TTL_LIVE_SECONDS = 30
#: TTL of a read that computes over a bounded window (``/weather/quality``, the
#: ``/analytics/*`` routes). The window moves slowly and the compute is the
#: expensive part, so it is cached ten times longer than a live read.
CACHE_TTL_AGGREGATE_SECONDS = 300


@dataclass(slots=True)
class _Entry:
    expires_at: float
    value: Any
    etag: str
    body: bytes | None = None


class TTLCache:
    """``OrderedDict`` of key -> (expiry_epoch, value, etag, body), LRU-bounded.

    Insertion order is recency: the oldest entry is at the front and is the one
    evicted when ``max_entries`` is exceeded.
    """

    def __init__(self, max_entries: int = DEFAULT_MAX_ENTRIES) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self._entries: OrderedDict[str, _Entry] = OrderedDict()
        #: key -> running cold-miss loader task, so concurrent callers coalesce.
        self._inflight: dict[str, asyncio.Task[Any]] = {}
        self._max_entries = max_entries
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    @property
    def max_entries(self) -> int:
        return self._max_entries

    def __len__(self) -> int:
        return len(self._entries)

    def stats(self) -> dict[str, int]:
        """Current occupancy and process-lifetime hit/miss/eviction counters."""
        return {
            "entries": len(self._entries),
            "max_entries": self._max_entries,
            "hits": self._hits,
            "misses": self._misses,
            "evictions": self._evictions,
        }

    def _lookup(self, key: str) -> _Entry | None:
        entry = self._entries.get(key)
        if entry is None:
            self._misses += 1
            return None
        if entry.expires_at <= time.monotonic():
            del self._entries[key]
            self._misses += 1
            return None
        self._entries.move_to_end(key)
        self._hits += 1
        return entry

    def get(self, key: str) -> tuple[Any, str] | None:
        """Return ``(value, etag)`` when fresh, else None (expired entries are dropped)."""
        entry = self._lookup(key)
        if entry is None:
            return None
        return entry.value, entry.etag

    def get_entry(self, key: str) -> tuple[Any, bytes, str] | None:
        """Return ``(value, body_bytes, etag)`` when fresh, else None."""
        entry = self._lookup(key)
        if entry is None:
            return None
        if entry.body is None:
            entry.body = serialize_payload(entry.value)
        return entry.value, entry.body, entry.etag

    def _purge_expired(self, now: float) -> int:
        """Drop all entries whose TTL has already elapsed."""
        expired = [key for key, entry in self._entries.items() if entry.expires_at <= now]
        for key in expired:
            del self._entries[key]
        return len(expired)

    def set(
        self,
        key: str,
        value: Any,
        etag: str,
        ttl_seconds: float,
        *,
        body: bytes | None = None,
    ) -> None:
        now = time.monotonic()
        self._purge_expired(now)
        self._entries[key] = _Entry(now + ttl_seconds, value, etag, body)
        # Overwriting an existing key keeps its position unless we move it; a
        # fresh load is by definition the most recently used entry.
        self._entries.move_to_end(key)
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)
            self._evictions += 1

    def clear(self) -> None:
        self._entries.clear()
        self._inflight.clear()

    def delete(self, key: str) -> None:
        """Drop ``key``: the cached entry and the registration of any cold load for it.

        Used by the registry writes to make ``cities:list`` honest immediately
        instead of up to one TTL later. Unregistering the in-flight load matters
        as much as dropping the value: a load that started *before* the write
        would otherwise store the pre-write payload and hide the write for a full
        TTL (see :func:`_run_loader`, which only stores while it is still the
        registered load). Callers already awaiting that load still receive its
        result; it is just not cached.
        """
        self._entries.pop(key, None)
        self._inflight.pop(key, None)


def cache_headers(ttl_seconds: int, etag: str) -> dict[str, str]:
    return {
        "ETag": etag,
        "Cache-Control": (f"public, max-age={ttl_seconds}, stale-while-revalidate={ttl_seconds}"),
    }


def _consume_result(task: asyncio.Task[Any]) -> None:
    """Retrieve an otherwise-unobserved loader exception (no asyncio warning)."""
    if not task.cancelled():
        task.exception()


async def _run_loader(
    cache: TTLCache,
    key: str,
    ttl_seconds: int,
    loader: Callable[[], Awaitable[T]],
    *,
    retain_value: bool = True,
) -> tuple[Any, bytes, str]:
    """The single runner for a cold miss: run, serialize once, hash once, store, unregister.

    When ``retain_value`` is ``False``, only the serialized ``body`` bytes and
    ``etag`` are stored and returned (``value=None``), freeing the duplicate
    Python/Pydantic object graph immediately on memory-constrained instances.
    """
    task = asyncio.current_task()
    try:
        value = await loader()
        body = serialize_payload(value)
        etag = etag_from_bytes(body)
        stored_value: Any = value if retain_value else None
        del value
        # Store only while this task is still the registered load for ``key``:
        # ``TTLCache.delete`` unregisters it, and a load that started before the
        # write which invalidated the key must not re-cache what it replaced.
        if cache._inflight.get(key) is task:
            cache.set(key, stored_value, etag, ttl_seconds, body=body)
        return stored_value, body, etag
    finally:
        # Always unregister, success or failure: a raising loader must not poison
        # the key for later callers. Guarded on identity so this task cannot
        # unregister a newer load that ``delete`` let start in the meantime.
        if cache._inflight.get(key) is task:
            cache._inflight.pop(key, None)


async def _load_once(
    cache: TTLCache,
    key: str,
    ttl_seconds: int,
    loader: Callable[[], Awaitable[T]],
    *,
    retain_value: bool = True,
) -> tuple[Any, bytes, str]:
    """Return the in-flight cold-miss loader for ``key``, or start one.

    Callers await a ``shield``ed task, so a waiter being cancelled never cancels
    the shared computation for the others.
    """
    task = cache._inflight.get(key)
    if task is None:
        task = asyncio.ensure_future(
            _run_loader(cache, key, ttl_seconds, loader, retain_value=retain_value)
        )
        task.add_done_callback(_consume_result)
        cache._inflight[key] = task
    return await asyncio.shield(task)


async def _cached_entry_with_body(
    request: Request,
    cache: TTLCache,
    key: str,
    ttl_seconds: int,
    loader: Callable[[], Awaitable[T]],
    *,
    retain_value: bool = True,
) -> tuple[Any, bytes, str]:
    """Return ``(value, body_bytes, etag)`` from the cache, single-flighting a cold miss."""
    hit = cache.get_entry(key)
    request.state.cache_hit = hit is not None
    if hit is None:
        return await _load_once(cache, key, ttl_seconds, loader, retain_value=retain_value)
    return hit


async def cached(
    request: Request,
    response: Response,
    cache: TTLCache,
    key: str,
    ttl_seconds: int,
    loader: Callable[[], Awaitable[T]],
) -> T | Response:
    """Serve ``loader`` through ``cache`` with ETag/Cache-Control and If-None-Match -> 304."""
    value, _body, etag = await _cached_entry_with_body(request, cache, key, ttl_seconds, loader)

    headers = cache_headers(ttl_seconds, etag)
    if if_none_match(request, etag):
        return Response(status_code=304, headers={**headers, "Vary": "Accept-Encoding"})

    response.headers.update(headers)
    return value


async def cached_value(
    request: Request,
    cache: TTLCache,
    key: str,
    ttl_seconds: int,
    loader: Callable[[], Awaitable[T]],
) -> T:
    """The cached payload without the HTTP response layer."""
    value, _body, _etag = await _cached_entry_with_body(request, cache, key, ttl_seconds, loader)
    return value


async def cached_json(
    request: Request,
    cache: TTLCache,
    key: str,
    ttl_seconds: int,
    loader: Callable[[], Awaitable[T]],
    *,
    stale_while_revalidate: bool = False,
    headers_fn: Callable[[T], dict[str, str]] | None = None,
) -> Response:
    """Serve ``loader`` through ``cache`` directly from cached JSON bytes and ETag.

    Eliminates double JSON serialization and double SHA-256 hashing on cache
    hits and 304 revalidations: ``_run_loader`` computes the canonical JSON
    bytes and ETag once on cold miss, and every subsequent hit returns either a
    304 or the cached ``bytes`` directly. When ``headers_fn`` is ``None``, the
    Python/Pydantic ``value`` is dropped from the cache entry so only the
    compact UTF-8 ``body`` bytes and ``etag`` occupy RAM.
    """
    value, body, etag = await _cached_entry_with_body(
        request,
        cache,
        key,
        ttl_seconds,
        loader,
        retain_value=headers_fn is not None,
    )
    extra_headers = headers_fn(value) if headers_fn is not None else None
    return conditional_bytes(
        request,
        body,
        etag,
        max_age=ttl_seconds,
        stale_while_revalidate=stale_while_revalidate,
        extra_headers=extra_headers,
    )


def get_cache(request: Request) -> TTLCache:
    """The process-wide core cache, stored on ``app.state`` by ``create_app``."""
    return request.app.state.ttl_cache


def get_proxy_cache(request: Request) -> TTLCache:
    """Partitioned cache for caller-parameterized proxy and per-city routes."""
    return request.app.state.proxy_cache


__all__ = [
    "CACHE_TTL_AGGREGATE_SECONDS",
    "CACHE_TTL_LIVE_SECONDS",
    "DEFAULT_MAX_ENTRIES",
    "PROXY_MAX_ENTRIES",
    "TTLCache",
    "cache_headers",
    "cached",
    "cached_json",
    "cached_value",
    "etag_for",
    "get_cache",
    "get_proxy_cache",
]
