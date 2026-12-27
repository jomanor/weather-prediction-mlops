"""Weather endpoints: ``/api/v1/weather/*``."""

from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request, Response

from app.core.cache import (
    CACHE_TTL_AGGREGATE_SECONDS,
    CACHE_TTL_LIVE_SECONDS,
    TTLCache,
    cached_json,
    get_cache,
    get_proxy_cache,
)
from app.core.coerce import as_utc
from app.repositories.weather_repo import WeatherRepository, get_weather_repo
from app.routers.cities import MAX_NAME_LENGTH
from app.schemas.quality import WeatherQuality
from app.schemas.weather import (
    WEATHER_FIELDS,
    CitySeries,
    CurrentWeather,
    CurrentWeatherList,
    HistoryResponse,
    SeriesResponse,
    WeatherPoint,
)

router = APIRouter(prefix="/weather", tags=["weather"])

CITY_PATH = Path(..., min_length=1, max_length=MAX_NAME_LENGTH, description="City name")
HOURS_QUERY = Query(default=24, ge=1, le=168, description="Hours of data (max 168 = 1 week)")

MAX_BULK_CITIES = 60

CITIES_QUERY = Query(
    ...,
    max_length=2048,
    description="Comma-separated city names (1-60)",
)
FIELDS_QUERY = Query(
    default=None,
    max_length=256,
    description="Comma-separated weather fields to project (defaults to all)",
)
STEP_HOURS_QUERY = Query(
    default=1,
    ge=1,
    le=24,
    description="Downsample to at most one point per N hours (1-24)",
)
DAYS_QUERY = Query(default=7, ge=1, le=30, description="Quality lookback window in days (1-30)")


def _parse_cities(raw: str) -> list[str]:
    raw_parts = raw.split(",")
    if len(raw_parts) > MAX_BULK_CITIES:
        raise HTTPException(
            status_code=422,
            detail=f"cities must contain between 1 and {MAX_BULK_CITIES} names",
        )
    names = list(dict.fromkeys(part.strip() for part in raw_parts if part.strip()))
    if not 1 <= len(names) <= MAX_BULK_CITIES:
        raise HTTPException(
            status_code=422,
            detail=f"cities must contain between 1 and {MAX_BULK_CITIES} names",
        )
    # Same cap the registry applies to a city name (reused, not re-declared):
    # an unbounded name would go straight into the ``$in``.
    if any(len(name) > MAX_NAME_LENGTH for name in names):
        raise HTTPException(
            status_code=422,
            detail=f"city names must be at most {MAX_NAME_LENGTH} characters",
        )
    return names


def _parse_fields(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    raw_parts = raw.split(",")
    if len(raw_parts) > MAX_BULK_CITIES:
        raise HTTPException(
            status_code=422,
            detail=f"fields must contain at most {MAX_BULK_CITIES} entries",
        )
    fields = [part.strip() for part in raw_parts if part.strip()]
    unknown = sorted(set(fields) - WEATHER_FIELDS)
    if unknown:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown field(s): {', '.join(unknown)}",
        )
    return fields or None


def _data_age_headers(observed_at: datetime | None) -> dict[str, str]:
    utc = as_utc(observed_at)
    if utc is None:
        return {}
    age = max(0, int((datetime.now(timezone.utc) - utc).total_seconds()))
    return {"X-Data-Age-Seconds": str(age)}


@router.get("/current", response_model=CurrentWeatherList)
async def current_weather(
    request: Request,
    repo: WeatherRepository = Depends(get_weather_repo),
    cache: TTLCache = Depends(get_cache),
) -> Response:
    async def load() -> CurrentWeatherList:
        stations = await repo.latest_per_city()
        return CurrentWeatherList(count=len(stations), stations=stations)

    return await cached_json(
        request,
        cache,
        "weather:current",
        CACHE_TTL_LIVE_SECONDS,
        load,
        stale_while_revalidate=True,
        headers_fn=lambda payload: _data_age_headers(
            max((station.observed_at for station in payload.stations), default=None)
        ),
    )


@router.get("/current/{city}", response_model=CurrentWeather)
async def current_weather_for_city(
    request: Request,
    city: str = CITY_PATH,
    repo: WeatherRepository = Depends(get_weather_repo),
    cache: TTLCache = Depends(get_proxy_cache),
) -> Response:
    async def load() -> CurrentWeather:
        station = await repo.latest_for_city(city)
        if station is None:
            raise HTTPException(status_code=404, detail=f"City '{city}' not found")
        return station

    return await cached_json(
        request,
        cache,
        f"weather:current:{city}",
        CACHE_TTL_LIVE_SECONDS,
        load,
        stale_while_revalidate=True,
        headers_fn=lambda payload: _data_age_headers(payload.observed_at),
    )


@router.get("/history/{city}", response_model=HistoryResponse)
async def weather_history(
    request: Request,
    city: str = CITY_PATH,
    hours: int = HOURS_QUERY,
    limit: int = Query(default=200, ge=1, le=1000, description="Maximum number of records"),
    repo: WeatherRepository = Depends(get_weather_repo),
    cache: TTLCache = Depends(get_proxy_cache),
) -> Response:
    async def load() -> HistoryResponse:
        now = datetime.now(timezone.utc)
        points = await repo.find_range(
            city, now - timedelta(hours=hours), now, limit=limit, newest_first=True
        )
        if not points:
            raise HTTPException(
                status_code=404, detail=f"No historical data found for city '{city}'"
            )
        # Query newest-first so ``limit`` keeps the most recent window, then flip to
        # chronological order: charts read left-to-right from oldest to newest.
        return HistoryResponse(
            city=city, hours=hours, count=len(points), points=list(reversed(points))
        )

    return await cached_json(
        request,
        cache,
        f"weather:history:{city}:{hours}:{limit}",
        CACHE_TTL_LIVE_SECONDS,
        load,
    )


@router.get("/series", response_model=SeriesResponse)
async def weather_series(
    request: Request,
    cities: str = CITIES_QUERY,
    hours: int = HOURS_QUERY,
    fields: str | None = FIELDS_QUERY,
    step_hours: int = STEP_HOURS_QUERY,
    repo: WeatherRepository = Depends(get_weather_repo),
    cache: TTLCache = Depends(get_proxy_cache),
) -> Response:
    """One bulk query for up to 60 cities; one compact series per city."""
    names = _parse_cities(cities)
    selected = _parse_fields(fields)
    key = _series_key(names, hours, selected, step_hours)

    async def load() -> SeriesResponse:
        now = datetime.now(timezone.utc)
        points = await repo.find_many_in_range(
            names, now - timedelta(hours=hours), now, fields=selected, step_hours=step_hours
        )
        return SeriesResponse(
            hours=hours,
            count=len(names),
            cities=[_city_series(name, points) for name in names],
        )

    return await cached_json(
        request,
        cache,
        key,
        CACHE_TTL_LIVE_SECONDS,
        load,
        stale_while_revalidate=True,
    )


def _series_key(names: list[str], hours: int, fields: list[str] | None, step_hours: int) -> str:
    """Cache key covering every parameter that changes the ``/series`` payload."""
    return (
        f"weather:series:{','.join(names)}"
        f":{hours}:{','.join(sorted(fields)) if fields else 'all'}:{step_hours}"
    )


def _city_series(name: str, points: list[WeatherPoint]) -> CitySeries:
    series = [point for point in points if point.city == name]
    return CitySeries(
        city=name,
        count=len(series),
        latest_timestamp=max((point.observed_at for point in series), default=None),
        points=series,
    )


@router.get("/quality", response_model=WeatherQuality)
async def weather_quality(
    request: Request,
    days: int = DAYS_QUERY,
    repo: WeatherRepository = Depends(get_weather_repo),
    cache: TTLCache = Depends(get_cache),
) -> Response:
    """Per-city completeness/gap/null/age meter over ``weather_features``."""

    async def load() -> WeatherQuality:
        now = datetime.now(timezone.utc)
        return WeatherQuality(
            generated_at=now,
            days=days,
            cities=await repo.quality_report(days, now),
        )

    return await cached_json(
        request,
        cache,
        f"weather:quality:{days}",
        CACHE_TTL_AGGREGATE_SECONDS,
        load,
    )
