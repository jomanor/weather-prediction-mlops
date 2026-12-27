"""Map endpoints: enriched station GeoJSON, aircraft overlay, and 120-city Spain live mesh."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Query, Request, Response

from app.core.cache import (
    CACHE_TTL_LIVE_SECONDS,
    TTLCache,
    cached_json,
    get_cache,
    get_proxy_cache,
)
from app.core.coerce import as_utc
from app.core.config import Settings
from app.core.errors import APIError
from app.core.http_cache import serialize_payload
from app.core.rate_limit import rate_limit_aircraft, rate_limit_spain_live
from app.core.thresholds import PREDICTION_STALE_AFTER_HOURS
from app.repositories.prediction_repo import PredictionRepository, get_prediction_repo
from app.repositories.weather_repo import WeatherRepository, get_weather_repo
from app.schemas.map import (
    AircraftCollection,
    SpainLiveFeature,
    SpainLiveFeatureCollection,
    SpainLiveProperties,
    StationCollection,
    StationFeature,
    StationPoint,
    StationProperties,
)
from app.schemas.predictions import Prediction, freshness_fields
from app.services.air_traffic import (
    AirTrafficService,
    AirTrafficUnavailable,
    BBoxTooLarge,
    InvalidBBox,
    get_air_traffic_service,
    parse_bbox,
)
from app.services.spain_live import (
    SPAIN_LIVE_CITY_BY_KEY,
    SpainLiveService,
    SpainLiveUnavailable,
    get_spain_live_service,
)
from app.services.spain_live_snapshot import SNAPSHOT_COLLECTION, SNAPSHOT_ID

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/map", tags=["map"])

STATION_HORIZON_QUERY = Query(
    default=1,
    ge=1,
    le=24,
    description="Forecast horizon (hours) joined onto each station feature",
)


def _data_age_headers(payload: StationCollection) -> dict[str, str]:
    newest = max((feature.properties.observed_at for feature in payload.features), default=None)
    if newest is None:
        return {}
    utc = as_utc(newest)
    if utc is None:
        return {}
    age = max(0, int((datetime.now(timezone.utc) - utc).total_seconds()))
    return {"X-Data-Age-Seconds": str(age)}


@router.get("/stations", response_model=StationCollection)
async def map_stations(
    request: Request,
    horizon: int = STATION_HORIZON_QUERY,
    repo: WeatherRepository = Depends(get_weather_repo),
    prediction_repo: PredictionRepository = Depends(get_prediction_repo),
    cache: TTLCache = Depends(get_cache),
) -> Response:
    """Latest observation per registered city joined against latest ML forecast."""
    return await cached_json(
        request,
        cache,
        f"map:stations:{horizon}",
        CACHE_TTL_LIVE_SECONDS,
        lambda: _collect(repo, prediction_repo, horizon=horizon),
        stale_while_revalidate=True,
        headers_fn=_data_age_headers,
    )


@router.get(
    "/aircraft",
    response_model=AircraftCollection,
    dependencies=[Depends(rate_limit_aircraft)],
    responses={
        400: {"description": "Malformed or too-wide bbox"},
        429: {"description": "Caller rate limit exceeded"},
        503: {"description": "OpenSky unavailable or the overlay is disabled"},
    },
)
async def map_aircraft(
    request: Request,
    bbox: str = Query(
        ...,
        max_length=128,
        description="Viewport as minLon,minLat,maxLon,maxLat (at most 10 deg on each axis).",
    ),
    cache: TTLCache = Depends(get_proxy_cache),
    service: AirTrafficService = Depends(get_air_traffic_service),
) -> Response:
    """Live aircraft over the viewport, proxied from OpenSky Network."""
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
            headers = {"Retry-After": str(exc.retry_after)} if exc.retry_after is not None else None
            raise APIError(
                503,
                "air_traffic_unavailable",
                f"Aircraft upstream is unavailable ({exc.reason})",
                headers=headers,
            ) from exc

    return await cached_json(
        request,
        cache,
        viewport.cache_key(),
        settings.air_traffic_ttl_seconds,
        load,
        stale_while_revalidate=True,
    )


def _spain_live_age_headers(payload: SpainLiveFeatureCollection) -> dict[str, str]:
    newest = max((feature.properties.observed_at for feature in payload.features), default=None)
    anchor = as_utc(newest) or as_utc(payload.fetched_at)
    if anchor is None:
        return {}
    age = max(0, int((datetime.now(timezone.utc) - anchor).total_seconds()))
    return {"X-Data-Age-Seconds": str(age)}


async def _persisted_spain_live_fallback(request: Request) -> list[SpainLiveFeature]:
    """Best-effort persisted station fallback used ONLY when Open-Meteo is down."""
    override = request.app.dependency_overrides.get(get_weather_repo)
    repo: WeatherRepository | None = None
    if override is not None:
        try:
            repo = override()
        except Exception:  # noqa: BLE001 - degraded fallback must never raise
            logger.warning("Could not resolve overridden weather repo for spain-live fallback")
            return []
    else:
        db = getattr(request.app.state, "db", None)
        if db is not None:
            repo = WeatherRepository(db)
    if repo is None:
        return []

    try:
        stations = await repo.latest_per_city()
    except Exception:  # noqa: BLE001 - degraded fallback must never raise
        logger.warning("Persisted station fallback failed for spain-live", exc_info=True)
        return []

    features: list[SpainLiveFeature] = []
    for station in stations:
        if station.latitude is None or station.longitude is None:
            continue
        meta = SPAIN_LIVE_CITY_BY_KEY.get(station.city.casefold())
        features.append(
            SpainLiveFeature(
                geometry=StationPoint(coordinates=(station.longitude, station.latitude)),
                properties=SpainLiveProperties(
                    name=station.city,
                    province=meta.province if meta else station.city,
                    community=meta.community if meta else "España",
                    elevation=meta.elevation if meta else None,
                    temperature=station.temperature,
                    apparent_temperature=station.apparent_temperature,
                    humidity=station.humidity,
                    rain=station.precipitation,
                    precipitation=station.precipitation,
                    weather_code=station.weather_code,
                    cloud_cover=station.cloud_cover,
                    pressure=station.pressure,
                    wind_speed=station.wind_speed,
                    wind_direction=station.wind_direction,
                    wind_gusts=None,
                    observed_at=station.observed_at,
                ),
            )
        )
    return features


async def _snapshot_spain_live_fallback(request: Request) -> SpainLiveFeatureCollection | None:
    """Last durable 120-city snapshot written by the scheduled GitHub job."""
    db = getattr(request.app.state, "db", None)
    if db is None:
        return None
    try:
        doc = await db[SNAPSHOT_COLLECTION].find_one({"_id": SNAPSHOT_ID})
    except Exception:  # noqa: BLE001 - degraded fallback must never raise
        logger.warning("Spain live snapshot fallback failed", exc_info=True)
        return None
    if not isinstance(doc, dict) or not isinstance(doc.get("payload"), dict):
        return None
    try:
        snapshot = SpainLiveFeatureCollection.model_validate(doc["payload"])
    except Exception:  # noqa: BLE001
        return None
    if snapshot.count <= 0 or not snapshot.features:
        return None
    return snapshot.model_copy(update={"degraded": True, "source": "stale-cache"})


async def _spain_live_degraded_payload(
    request: Request, service: SpainLiveService
) -> SpainLiveFeatureCollection:
    stale = service.stale_snapshot()
    if stale is not None:
        return stale

    persisted_snapshot = await _snapshot_spain_live_fallback(request)
    if persisted_snapshot is not None:
        return persisted_snapshot

    now = datetime.now(timezone.utc)
    persisted = await _persisted_spain_live_fallback(request)
    if persisted:
        return SpainLiveFeatureCollection(
            count=len(persisted),
            fetched_at=now,
            degraded=True,
            source="persisted-stations",
            features=persisted,
        )

    return SpainLiveFeatureCollection(
        count=0,
        fetched_at=now,
        degraded=True,
        source="unavailable",
        features=[],
    )


@router.get(
    "/spain-live",
    response_model=SpainLiveFeatureCollection,
    dependencies=[Depends(rate_limit_spain_live)],
    responses={
        429: {"description": "Caller rate limit exceeded"},
        503: {"description": "The Spain live weather mesh is disabled"},
    },
)
async def map_spain_live(
    request: Request,
    service: SpainLiveService = Depends(get_spain_live_service),
) -> Response:
    """Zero-storage 120-city real-time Spain weather mesh via 1 batched Open-Meteo call."""
    settings: Settings = request.app.state.settings
    if not settings.spain_live_enabled:
        raise APIError(
            503,
            "spain_live_disabled",
            "The Spain live weather mesh is disabled",
        )

    try:
        return await cached_json(
            request,
            service.response_cache,
            "map:spain-live",
            settings.spain_live_ttl_seconds,
            service.collect,
            stale_while_revalidate=True,
            headers_fn=_spain_live_age_headers,
        )
    except SpainLiveUnavailable as exc:
        logger.warning("Serving degraded spain-live fallback (reason=%s)", exc.reason)
        fallback = await _spain_live_degraded_payload(request, service)
        headers = {
            "Cache-Control": "no-store",
            **_spain_live_age_headers(fallback),
        }
        if exc.retry_after is not None:
            headers["Retry-After"] = str(exc.retry_after)
        return Response(
            content=serialize_payload(fallback),
            media_type="application/json",
            headers=headers,
        )


async def _collect(
    repo: WeatherRepository,
    prediction_repo: PredictionRepository,
    *,
    horizon: int,
) -> StationCollection:
    stations, predictions = await asyncio.gather(
        repo.latest_per_city(),
        prediction_repo.latest_per_city(horizon=horizon),
    )
    now = datetime.now(timezone.utc)
    prediction_by_city: dict[str, Prediction] = {pred.city: pred for pred in predictions}

    features: list[StationFeature] = []
    for station in stations:
        if station.latitude is None or station.longitude is None:
            continue
        pred = prediction_by_city.get(station.city)
        delta: float | None = None
        pred_stale: bool | None = None
        if pred is not None:
            if pred.predicted_temperature is not None and station.temperature is not None:
                delta = round(pred.predicted_temperature - station.temperature, 2)
            pred_stale = bool(
                freshness_fields(pred.source_timestamp, now, PREDICTION_STALE_AFTER_HOURS)["stale"]
            )
        features.append(
            StationFeature(
                geometry=StationPoint(coordinates=(station.longitude, station.latitude)),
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
                    pressure=station.pressure,
                    cloud_cover=station.cloud_cover,
                    predicted_temperature=pred.predicted_temperature if pred else None,
                    predicted_rain=pred.predicted_rain if pred else None,
                    temp_lower=pred.temp_lower if pred else None,
                    temp_upper=pred.temp_upper if pred else None,
                    prediction_delta=delta,
                    prediction_horizon=pred.horizon_hours if pred else None,
                    prediction_stale=pred_stale,
                    model_name=(pred.temp_model_name or pred.rain_model_name) if pred else None,
                    model_version=(
                        (pred.temp_model_version or pred.rain_model_version) if pred else None
                    ),
                ),
            )
        )
    return StationCollection(features=features)
