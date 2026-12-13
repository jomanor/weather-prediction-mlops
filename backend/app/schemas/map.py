"""GeoJSON schemas for ``GET /api/map/stations``.

Properties are the latest observation per city, joined by the weather repo.
No bbox or spatial index yet: the whole 15-city `FeatureCollection` is served.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict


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


class StationPoint(BaseModel):
    type: Literal["Point"] = "Point"
    coordinates: list[float]  # [longitude, latitude]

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
    """``GET /api/map/aircraft``: a snapshot for one viewport, nearest first."""

    updated_at: datetime
    source: Literal["opensky"] = "opensky"
    aircraft: list[Aircraft]
