"""Analytics endpoints: ``/api/v1/analytics/*``.

Both routes are read-only and share the process TTL caches
(``CACHE_TTL_AGGREGATE_SECONDS`` = 300 s -> ETag / ``Cache-Control``) via
``cached_json``. Concurrency is bounded per app instance via
``app.state.analytics_semaphore`` (never a module-level global).
"""

import asyncio
from collections.abc import Awaitable
from datetime import datetime, timezone
from typing import TypeVar

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response

from app.core.cache import (
    CACHE_TTL_AGGREGATE_SECONDS,
    TTLCache,
    cached_json,
    get_proxy_cache,
)
from app.repositories.analytics_repo import AnalyticsRepository, get_analytics_repo
from app.routers.cities import MAX_NAME_LENGTH
from app.schemas.analytics import DiurnalResponse, WindRoseResponse

router = APIRouter(prefix="/analytics", tags=["analytics"])

#: Render free tier = one uvicorn worker / 0.1 CPU. Bound concurrent analytics
#: aggregations per app instance so a burst cannot saturate the event loop.
ANALYTICS_MAX_CONCURRENCY = 2

#: Upper bound on comma-separated city filters passed to ``/analytics/diurnal``.
MAX_DIURNAL_CITIES = 60

T = TypeVar("T")


async def _bounded(semaphore: asyncio.Semaphore, awaitable: Awaitable[T]) -> T:
    """Run one analytics repo call under the app-scoped compute semaphore."""
    async with semaphore:
        return await awaitable


def _parse_optional_cities(raw: str | None) -> list[str] | None:
    """Parse optional comma-separated city filter, validating name count and length."""
    if raw is None:
        return None
    raw_parts = raw.split(",")
    if len(raw_parts) > MAX_DIURNAL_CITIES:
        raise HTTPException(
            status_code=422,
            detail=f"cities must contain at most {MAX_DIURNAL_CITIES} names",
        )
    names = list(dict.fromkeys(part.strip() for part in raw_parts if part.strip()))
    if not names:
        return None
    if any(len(name) > MAX_NAME_LENGTH for name in names):
        raise HTTPException(
            status_code=422,
            detail=f"city names must be at most {MAX_NAME_LENGTH} characters",
        )
    return names


CITY_QUERY = Query(..., min_length=1, max_length=MAX_NAME_LENGTH, description="City name")
WIND_DAYS_QUERY = Query(default=14, ge=1, le=365, description="Lookback window in days (1-365)")
DIURNAL_DAYS_QUERY = Query(default=14, ge=1, le=365, description="Lookback window in days (1-365)")
DIURNAL_CITIES_QUERY = Query(
    default=None,
    max_length=2048,
    description="Optional comma-separated city names filtered against the active station registry",
)


@router.get("/wind-rose", response_model=WindRoseResponse)
async def analytics_wind_rose(
    request: Request,
    city: str = CITY_QUERY,
    days: int = WIND_DAYS_QUERY,
    repo: AnalyticsRepository = Depends(get_analytics_repo),
    cache: TTLCache = Depends(get_proxy_cache),
) -> Response:
    """16-sector wind rose: count, mean/max speed (km/h), and Beaufort speed bands."""
    semaphore: asyncio.Semaphore = request.app.state.analytics_semaphore
    return await cached_json(
        request,
        cache,
        f"analytics:wind-rose:{city}:{days}",
        CACHE_TTL_AGGREGATE_SECONDS,
        lambda: _bounded(semaphore, repo.wind_rose(city, days, datetime.now(timezone.utc))),
        stale_while_revalidate=True,
    )


@router.get("/diurnal", response_model=DiurnalResponse)
async def analytics_diurnal(
    request: Request,
    days: int = DIURNAL_DAYS_QUERY,
    cities: str | None = DIURNAL_CITIES_QUERY,
    repo: AnalyticsRepository = Depends(get_analytics_repo),
    proxy_cache: TTLCache = Depends(get_proxy_cache),
) -> Response:
    """Active registry cities (optionally filtered) x local hour 0..23 mean temperature."""
    semaphore: asyncio.Semaphore = request.app.state.analytics_semaphore
    parsed_cities = _parse_optional_cities(cities)
    if parsed_cities is None:
        return await cached_json(
            request,
            proxy_cache,
            f"analytics:diurnal:{days}",
            CACHE_TTL_AGGREGATE_SECONDS,
            lambda: _bounded(semaphore, repo.diurnal(days, datetime.now(timezone.utc))),
            stale_while_revalidate=True,
        )
    normalized = ",".join(sorted(name.casefold() for name in parsed_cities))
    return await cached_json(
        request,
        proxy_cache,
        f"analytics:diurnal:{days}:cities:{normalized}",
        CACHE_TTL_AGGREGATE_SECONDS,
        lambda: _bounded(
            semaphore, repo.diurnal(days, datetime.now(timezone.utc), cities=parsed_cities)
        ),
        stale_while_revalidate=True,
    )
