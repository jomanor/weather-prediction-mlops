"""Station registry and geocoding schemas (``docs/api-contract.md`` → v2.1)."""

import re

from pydantic import BaseModel, ConfigDict, Field, field_validator

#: ISO 3166-1 alpha-2: two upper-case ASCII letters. The code is validated for
#: shape, not against the full ISO list (that would add a dependency for a list
#: that only ever grows).
COUNTRY_PATTERN = re.compile(r"^[A-Z]{2}$")


def country_code(value: str) -> str:
    """Normalise a country input: trim and upper-case, then validate its shape."""
    normalised = value.strip().upper()
    if not COUNTRY_PATTERN.fullmatch(normalised):
        raise ValueError("country must be a two-letter ISO 3166-1 alpha-2 code")
    return normalised


class City(BaseModel):
    """A station in the registry; the POST body uses the same shape."""

    name: str
    country: str = Field(
        min_length=2,
        max_length=2,
        pattern=r"^[A-Z]{2}$",
        description="ISO 3166-1 alpha-2 code, normalised upper-case",
    )
    latitude: float
    longitude: float

    @field_validator("country", mode="before")
    @classmethod
    def _normalise_country(cls, value: object) -> object:
        return country_code(value) if isinstance(value, str) else value

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "name": "Madrid",
                "country": "ES",
                "latitude": 40.4168,
                "longitude": -3.7038,
            }
        }
    )


class GeoResult(BaseModel):
    """One place returned by the Open-Meteo geocoding proxy."""

    name: str
    latitude: float
    longitude: float
    country: str | None = None
    admin1: str | None = None


class GeoSearchResponse(BaseModel):
    results: list[GeoResult]
