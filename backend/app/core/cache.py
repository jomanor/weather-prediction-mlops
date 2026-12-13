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

from app.core.http_cache import etag_for, if_none_match

T = TypeVar("T")

#: Entry bound for the process-wide cache. Every cached route keys on a bounded
#: input (window days, a fixed route name) except the per-city ones; 256 covers
#: all of them several times over at the 15-station registry size, so eviction
#: is a safety valve rather than a normal path.
DEFAULT_MAX_ENTRIES = 256

#: TTL of a read whose payload changes as the hourly writers land rows
#: (``/weather/current``, ``/weather/series``). Short, so an observation is at
#: most one writer cycle plus this window old.
CACHE_TTL_LIVE_SECONDS = 30
#: TTL of a read that computes over a bounded window (``/weather/quality``, the
#: ``/analytics/*`` routes). The window moves slowly and the compute is the
#: expensive part, so it is cached ten times longer than a live read.
CACHE_TTL_AGGREGATE_SECONDS = 300


@dataclass
class _Entry:
    expires_at: float
    value: Any
    etag: str


class TTLCache:
    """``OrderedDict`` of key -> (expiry_epoch, value, etag), LRU-bounded.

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

    @property
    def max_entries(self) -> int:
        return self._max_entries

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, key: str) -> tuple[Any, str] | None:
        """Return ``(value, etag)`` when fresh, else None (expired entries are dropped)."""
        entry = self._entries.get(key)
        if entry is None:
            return None
        if entry.expires_at <= time.monotonic():
            del self._entries[key]
            return None
        self._entries.move_to_end(key)
        return entry.value, entry.etag

    def set(self, key: str, value: Any, etag: str, ttl_seconds: float) -> None:
        self._entries[key] = _Entry(time.monotonic() + ttl_seconds, value, etag)
        # Overwriting an existing key keeps its position unless we move it; a
        # fresh load is by definition the most recently used entry.
        self._entries.move_to_end(key)
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)

    def clear(self) -> None:
        self._entries.clear()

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
) -> tuple[T, str]:
    """The single runner for a cold miss: run, store in the TTL cache, unregister."""
    task = asyncio.current_task()
    try:
        value = await loader()
        etag = etag_for(value)
        # Store only while this task is still the registered load for ``key``:
        # ``TTLCache.delete`` unregisters it, and a load that started before the
        # write which invalidated the key must not re-cache what it replaced.
        if cache._inflight.get(key) is task:
            cache.set(key, value, etag, ttl_seconds)
        return value, etag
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
) -> tuple[T, str]:
    """Return the in-flight cold-miss loader for ``key``, or start one.

    Callers await a ``shield``ed task, so a waiter being cancelled never cancels
    the shared computation for the others.
    """
    task = cache._inflight.get(key)
    if task is None:
        task = asyncio.ensure_future(_run_loader(cache, key, ttl_seconds, loader))
        task.add_done_callback(_consume_result)
        cache._inflight[key] = task
    return await asyncio.shield(task)


async def _cached_entry(
    request: Request,
    cache: TTLCache,
    key: str,
    ttl_seconds: int,
    loader: Callable[[], Awaitable[T]],
) -> tuple[T, str]:
    """Return ``(value, etag)`` from the cache, single-flighting a cold miss."""
    hit = cache.get(key)
    request.state.cache_hit = hit is not None
    if hit is None:
        return await _load_once(cache, key, ttl_seconds, loader)
    return hit


async def cached(
    request: Request,
    response: Response,
    cache: TTLCache,
    key: str,
    ttl_seconds: int,
    loader: Callable[[], Awaitable[T]],
) -> T | Response:
    """Serve ``loader`` through ``cache`` with ETag/Cache-Control and If-None-Match -> 304.

    On a hit the loader (and therefore Mongo) is not called: the ETag comes from
    the cached payload. A cold miss is single-flighted per key: concurrent
    callers share one loader execution and all get its value. Returns a bare
    ``Response(304)`` on a validator match, otherwise the value, with headers
    written onto the injected ``response``.

    Either way ``request.state.cache_hit`` records whether this request was
    served from the cache, which is the value the access-log line reports. A
    304 derived from a cached validator counts as a hit, because no loader ran.
    """
    value, etag = await _cached_entry(request, cache, key, ttl_seconds, loader)

    headers = cache_headers(ttl_seconds, etag)
    if if_none_match(request, etag):
        return Response(status_code=304, headers=headers)

    response.headers.update(headers)
    return value


async def cached_value(
    request: Request,
    cache: TTLCache,
    key: str,
    ttl_seconds: int,
    loader: Callable[[], Awaitable[T]],
) -> T:
    """The cached payload without the HTTP response layer.

    Routes that build their own conditional response (for example with
    :func:`app.core.http_cache.conditional_json`) use this so a cache hit still
    skips the loader, while the response helper owns the bytes and headers.
    ``request.state.cache_hit`` is recorded exactly as :func:`cached` does.
    """
    value, _ = await _cached_entry(request, cache, key, ttl_seconds, loader)
    return value


def get_cache(request: Request) -> TTLCache:
    """The process-wide cache, stored on ``app.state`` by ``create_app``."""
    return request.app.state.ttl_cache
