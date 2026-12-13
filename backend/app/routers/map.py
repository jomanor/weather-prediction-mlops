"""Map endpoints: station GeoJSON and the real-time aircraft overlay."""

from fastapi import APIRouter, Depends, Query, Request, Response

from app.core.cache import CACHE_TTL_LIVE_SECONDS, TTLCache, cached, get_cache
from app.core.config import Settings
from app.core.errors import APIError
from app.repositories.weather_repo import WeatherRepository, get_weather_repo
from app.schemas.map import (
    AircraftCollection,
    StationCollection,
    StationFeature,
    StationPoint,
    StationProperties,
)
from app.services.air_traffic import (
    AirTrafficService,
    AirTrafficUnavailable,
    BBoxTooLarge,
    InvalidBBox,
    get_air_traffic_service,
    parse_bbox,
)

router = APIRouter(prefix="/map", tags=["map"])


@router.get("/stations", response_model=StationCollection)
async def map_stations(
    request: Request,
    response: Response,
    repo: WeatherRepository = Depends(get_weather_repo),
    cache: TTLCache = Depends(get_cache),
) -> StationCollection | Response:
    """Latest observation per city, joined against station coordinates."""
    return await cached(
        request,
        response,
        cache,
        "map:stations",
        CACHE_TTL_LIVE_SECONDS,
        lambda: _collect(repo),
    )


@router.get(
    "/aircraft",
    response_model=AircraftCollection,
    responses={
        400: {"description": "Malformed or too-wide bbox"},
        503: {"description": "OpenSky unavailable or the overlay is disabled"},
    },
)
async def map_aircraft(
    request: Request,
    response: Response,
    bbox: str = Query(
        ...,
        description="Viewport as minLon,minLat,maxLon,maxLat (at most 10° on each axis).",
    ),
    cache: TTLCache = Depends(get_cache),
    service: AirTrafficService = Depends(get_air_traffic_service),
) -> AircraftCollection | Response:
    """Live aircraft over the viewport, proxied from OpenSky Network.

    OpenSky's anonymous budget is **400 credits/day** with a state-vector
    resolution of **10 seconds**; a ``/states/all`` call spends several of those
    credits. The bbox is rounded to one decimal and cached for
    ``AIR_TRAFFIC_TTL_SECONDS`` (60 s) per process, so repeated polling of the
    same view is free. A cache hit never touches the network.

    A viewport wider than 10° on either axis is rejected with 400
    (``bbox_too_large``) instead of paying for a continental query. Upstream
    429/5xx/timeout/invalid payloads become a machine-readable 503
    (``air_traffic_unavailable``); the handler never lets an OpenSky exception
    escape.
    """
    settings: Settings = request.app.state.settings
    if not settings.air_traffic_enabled:
        raise APIError(
            503,
            "air_traffic_disabled",
            "The aircraft overlay is disabled",
        )
    try:
        viewport = parse_bbox(bbox)
    except BBoxTooLarge as exc:
        raise APIError(400, "bbox_too_large", str(exc)) from exc
    except InvalidBBox as exc:
        raise APIError(400, "invalid_bbox", str(exc)) from exc

    async def load() -> AircraftCollection:
        try:
            return await service.collect(viewport)
        except AirTrafficUnavailable as exc:
            raise APIError(
                503,
                "air_traffic_unavailable",
                f"OpenSky is unavailable ({exc.reason})",
            ) from exc

    return await cached(
        request,
        response,
        cache,
        viewport.cache_key(),
        settings.air_traffic_ttl_seconds,
        load,
    )


async def _collect(repo: WeatherRepository) -> StationCollection:
    stations = await repo.latest_per_city()
    features: list[StationFeature] = []
    for station in stations:
        if station.latitude is None or station.longitude is None:
            continue
        features.append(
            StationFeature(
                geometry=StationPoint(coordinates=[station.longitude, station.latitude]),
                properties=StationProperties(
                    city=station.city,
                    temperature=station.temperature,
                    apparent_temperature=station.apparent_temperature,
                    relative_humidity=station.humidity,
                    wind_speed=station.wind_speed,
                    wind_direction=station.wind_direction,
                    precipitation=station.precipitation,
                    weather_code=station.weather_code,
                    is_day=station.is_day,
                    observed_at=station.observed_at,
                ),
            )
        )
    return StationCollection(features=features)
