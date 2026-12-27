"""Benchmark endpoints: ``/api/v1/benchmark`` and ``/api/v1/benchmark/{city}``."""

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request, Response

from app.core.cache import (
    CACHE_TTL_AGGREGATE_SECONDS,
    TTLCache,
    cached_json,
    get_proxy_cache,
)
from app.routers.cities import MAX_NAME_LENGTH
from app.schemas.benchmark import BenchmarkResponse, BenchmarkSummary
from app.services.benchmark import BenchmarkService, CityDataNotFound, get_benchmark_service

router = APIRouter(prefix="/benchmark", tags=["benchmark"])

HOURS_QUERY = Query(default=24, ge=1, le=168, description="Hours to compare (max 168)")
HORIZON_QUERY = Query(
    default=1, ge=1, le=24, description="Forecast horizon to benchmark (hours, 1-24)"
)
CITY_PATH = Path(..., min_length=1, max_length=MAX_NAME_LENGTH, description="City name")

BENCHMARK_CITY_TTL_SECONDS = 120


@router.get("", response_model=BenchmarkSummary)
async def benchmark_summary(
    request: Request,
    hours: int = HOURS_QUERY,
    horizon: int = HORIZON_QUERY,
    service: BenchmarkService = Depends(get_benchmark_service),
    cache: TTLCache = Depends(get_proxy_cache),
) -> Response:
    return await cached_json(
        request,
        cache,
        f"benchmark:summary:{hours}:{horizon}",
        CACHE_TTL_AGGREGATE_SECONDS,
        lambda: service.summary(hours=hours, horizon=horizon),
        stale_while_revalidate=True,
    )


@router.get("/{city}", response_model=BenchmarkResponse)
async def benchmark_for_city(
    request: Request,
    city: str = CITY_PATH,
    hours: int = HOURS_QUERY,
    horizon: int = HORIZON_QUERY,
    service: BenchmarkService = Depends(get_benchmark_service),
    cache: TTLCache = Depends(get_proxy_cache),
) -> Response:
    async def load() -> BenchmarkResponse:
        try:
            return await service.city_benchmark(city, hours=hours, horizon=horizon)
        except CityDataNotFound:
            raise HTTPException(
                status_code=404,
                detail=f"No observations or predictions found for city '{city}'",
            ) from None

    return await cached_json(
        request,
        cache,
        f"benchmark:city:{city}:{hours}:{horizon}",
        BENCHMARK_CITY_TTL_SECONDS,
        load,
        stale_while_revalidate=True,
    )
