"""MongoDB access for the ``cities`` station registry.

The registry is the source of truth for ingestion: the ingest and backfill
scripts read it, the API exposes and manages it. The identity of a station is
``(name_key, country)``: ``name_key`` is the case-insensitive name, so casing
never creates a second document, while two same-named cities in different
countries are distinct stations. The operator's original casing is preserved in
``name`` and the country is stored as an upper-case ISO 3166-1 alpha-2 code.
"""

import logging
import unicodedata
from typing import Any

from fastapi import Depends
from motor.motor_asyncio import AsyncIOMotorDatabase
from pydantic import ValidationError

from app.core.cities import DEFAULT_CITIES
from app.core.coerce import to_float
from app.db.mongo import get_db
from app.schemas.city import City

logger = logging.getLogger(__name__)


class AmbiguousCityError(Exception):
    """A name matches more than one station and the caller did not pick a country."""


def name_key(name: str) -> str:
    """Case-insensitive identity for a station name."""
    return name.strip().casefold()


def sort_key(name: str) -> tuple[str, str]:
    """Diacritic-insensitive alphabetical sort key (e.g. ``Ávila`` before ``Badajoz``)."""
    decomposed = unicodedata.normalize("NFKD", name)
    folded = "".join(ch for ch in decomposed if not unicodedata.combining(ch)).casefold()
    return (folded, name.casefold())


def country_key(country: str) -> str:
    """Normalised ISO 3166-1 alpha-2 identity for a station country."""
    return country.strip().upper()


def city_from_doc(doc: dict[str, Any]) -> City | None:
    """``cities`` document -> City, or None when it cannot be trusted.

    A registry written before the ``(name, country)`` key existed has no
    ``country``. Rejecting those documents made ``/cities`` answer ``[]`` on any
    deployment that had not run ``scripts/migrate_cities_country.py`` yet, which
    the UI renders as "no stations registered" even though the map still had
    observations. Seeded names get their known country back; anything else is
    still refused, because guessing a country is how two stations collide.
    """
    name = doc.get("name")
    country = doc.get("country") or _seed_country(name)
    latitude = to_float(doc.get("latitude"))
    longitude = to_float(doc.get("longitude"))
    if not name or not country or latitude is None or longitude is None:
        return None
    try:
        return City(name=name, country=country, latitude=latitude, longitude=longitude)
    except ValidationError:
        # A hand-edited or pre-migration document with a bad country is not a
        # station the API can serve; the migration reports it instead of hiding it.
        return None


def _seed_country(name: str | None) -> str | None:
    """Country of a seeded station, by byte-exact name; ``None`` if unknown."""
    for seed_name, _, _, country in DEFAULT_CITIES:
        if seed_name == name:
            return country
    return None


def _seed_names() -> list[str]:
    """Sorted names from the seed tuple: the registry's fallback set."""
    return sorted({name for name, _, _, _ in DEFAULT_CITIES}, key=sort_key)


async def registry_names(db: AsyncIOMotorDatabase) -> list[str]:
    """Sorted station names from the ``cities`` registry, de-duplicated.

    The registry is the only runtime source of the station set: the monitors
    (``weather_repo.quality_report``, the analytics aggregates) and the backfill
    all read their cities from here, so adding or deleting a station changes
    what they report. ``DEFAULT_CITIES`` describes the empty-registry fallback
    only; it is returned when the collection is empty or unreadable (a Mongo
    hiccup must not degrade a monitor to "no stations").

    Projects ``name`` only and never raises.
    """
    names: set[str] = set()
    try:
        async for doc in db["cities"].find({}, {"name": 1}):
            name = doc.get("name")
            if isinstance(name, str) and name:
                names.add(name)
    except Exception:  # noqa: BLE001 - a monitor must survive Mongo being unreachable
        logger.warning("Could not read the cities registry; using the seed list", exc_info=True)
        return _seed_names()
    return sorted(names, key=sort_key) or _seed_names()


class CityRepository:
    def __init__(self, db: AsyncIOMotorDatabase) -> None:
        self._db = db

    @property
    def _collection(self):
        return self._db["cities"]

    async def list(self) -> list[City]:
        cursor = self._collection.find({}).sort("name", 1)
        docs = [doc async for doc in cursor]
        cities = [city for city in (city_from_doc(doc) for doc in docs) if city is not None]
        cities.sort(key=lambda city: (sort_key(city.name), city.country))
        return cities

    async def get(self, name: str, country: str) -> City | None:
        key = name_key(name)
        wanted = country_key(country)
        query = {"name_key": key, "country": wanted}
        doc = await self._collection.find_one(query)
        if doc is not None:
            return city_from_doc(doc)
        # A registry written before the `(name, country)` key has no country.
        # Matching it here is what stops `upsert` from inserting a second
        # document for a station that already exists under its seed identity.
        # `{country: None}` matches both a missing field and an explicit null in Mongo.
        legacy = await self._collection.find_one({"name_key": key, "country": None})
        city = city_from_doc(legacy) if legacy is not None else None
        return city if city is not None and country_key(city.country) == wanted else None

    async def upsert(self, city: City) -> City:
        doc = {
            "name": city.name,
            "name_key": name_key(city.name),
            "country": country_key(city.country),
            "latitude": city.latitude,
            "longitude": city.longitude,
        }
        identity = {"name_key": doc["name_key"], "country": doc["country"]}
        await self._collection.replace_one(identity, doc, upsert=True)
        return city

    async def delete(self, name: str, country: str | None = None) -> bool:
        """Delete one station. Raises ``AmbiguousCityError`` when the name is shared.

        ``DELETE /cities/{name}`` predates the country key: with one match it
        still works unchanged. Once the same name exists in two countries the
        caller must name the country, otherwise deleting an arbitrary one of
        them would be a data-loss surprise.
        """
        query: dict[str, Any] = {"name_key": name_key(name)}
        if country is not None:
            query["country"] = country_key(country)
        elif await self._collection.count_documents(query) > 1:
            raise AmbiguousCityError(name)
        result = await self._collection.delete_one(query)
        return result.deleted_count > 0


async def seed_default_cities(db: AsyncIOMotorDatabase) -> bool:
    """Insert ``DEFAULT_CITIES`` when the registry is empty.

    Idempotent and never raises: a Mongo hiccup at startup is logged and the
    service starts anyway. Returns True only when it actually inserted rows.
    """
    collection = db["cities"]
    try:
        if await collection.count_documents({}) > 0:
            return False
        await collection.insert_many(
            [
                {
                    "name": name,
                    "name_key": name_key(name),
                    "country": country,
                    "latitude": lat,
                    "longitude": lon,
                }
                for name, lat, lon, country in DEFAULT_CITIES
            ],
            ordered=False,
        )
    except Exception:  # noqa: BLE001 - startup must survive Mongo being unreachable
        logger.warning("Could not seed the cities registry; starting without it", exc_info=True)
        return False
    logger.info("Seeded %d default cities", len(DEFAULT_CITIES))
    return True


def get_city_repo(db: AsyncIOMotorDatabase = Depends(get_db)) -> CityRepository:
    return CityRepository(db)
