"""GeoJSON schemas for ``/api/v1/map/{stations,aircraft,spain-live}``.

Properties carry the latest observation per registered city joined against the
latest ML forecast for the requested horizon, plus the real-time aircraft and
120-city zero-storage Spain live weather overlays.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

SpainLiveSource = Literal["open-meteo", "stale-cache", "persisted-stations", "unavailable"]


class StationProperties(BaseModel):
    city: str
    temperature: float | None = None
    apparent_temperature: float | None = None
    relative_humidity: float | None = None
    wind_speed: float | None = None
    wind_direction: float | None = None
    precipitation: float | None = None
    weather_code: int | None = None
    is_day: int | None = None  # 1 = day, 0 = night, null when unknown
    observed_at: datetime
    #: Additive synoptic & MLOps spatial overlay properties (null when absent).
    pressure: float | None = None
    cloud_cover: float | None = None
    predicted_temperature: float | None = None
    predicted_rain: float | None = None
    temp_lower: float | None = None
    temp_upper: float | None = None
    prediction_delta: float | None = None
    prediction_horizon: int | None = None
    prediction_stale: bool | None = None
    model_name: str | None = None
    model_version: str | None = None

    model_config = ConfigDict(protected_namespaces=())


class StationPoint(BaseModel):
    type: Literal["Point"] = "Point"
    coordinates: tuple[float, float]  # (longitude, latitude)

    model_config = ConfigDict(
        json_schema_extra={"example": {"type": "Point", "coordinates": [-3.7038, 40.4168]}}
    )


class StationFeature(BaseModel):
    type: Literal["Feature"] = "Feature"
    geometry: StationPoint
    properties: StationProperties


class StationCollection(BaseModel):
    type: Literal["FeatureCollection"] = "FeatureCollection"
    features: list[StationFeature]


class Aircraft(BaseModel):
    """One OpenSky state vector, reduced to what the overlay draws."""

    icao24: str
    callsign: str | None = None
    lat: float
    lon: float
    altitude_m: float | None = None
    velocity_ms: float | None = None
    heading: float | None = None
    on_ground: bool


class AircraftCollection(BaseModel):
    """``GET /api/v1/map/aircraft``: a snapshot for one viewport, nearest first."""

    updated_at: datetime
    source: Literal["opensky", "adsblol", "adsbfi"] = "opensky"
    aircraft: list[Aircraft]


class SpainLiveProperties(BaseModel):
    """Real-time weather properties for one station in the 120-city Spain mesh."""

    name: str
    province: str
    community: str
    elevation: float | None = None
    temperature: float | None = None
    apparent_temperature: float | None = None
    humidity: float | None = None
    rain: float | None = None
    precipitation: float | None = None
    weather_code: int | None = None
    cloud_cover: float | None = None
    pressure: float | None = None
    wind_speed: float | None = None
    wind_direction: float | None = None
    wind_gusts: float | None = None
    observed_at: datetime


class SpainLiveFeature(BaseModel):
    type: Literal["Feature"] = "Feature"
    geometry: StationPoint
    properties: SpainLiveProperties


class SpainLiveFeatureCollection(BaseModel):
    """``GET /api/v1/map/spain-live``: zero-storage 120-city Spain GeoJSON mesh."""

    type: Literal["FeatureCollection"] = "FeatureCollection"
    count: int
    fetched_at: datetime
    degraded: bool = False
    source: SpainLiveSource = "open-meteo"
    features: list[SpainLiveFeature]
