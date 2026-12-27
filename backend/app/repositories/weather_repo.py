"""MongoDB access for ``raw_weather`` and ``weather_data``.

Two writers produce observations:

* ``raw_weather`` — the full Open-Meteo payload written by the ingest script
  *and* the historical backfill, with the per-hour values under
  ``payload.current``. This is the live collection.
* ``weather_data`` — the legacy current-conditions snapshot, nested under
  ``data.main`` / ``data.wind`` / ``data.clouds`` / ``data.weather``. No writer
  since the ingest path replaced it; it holds 0 rows and its 30-day TTL is all
  that is left of it (audit finding 3 — the collection stays).

``raw_weather`` is read first and ``weather_data`` is the *fallback*, so a
single leftover legacy document cannot shadow fourteen stations. One mapping
helper per collection, no duplication.
"""

from datetime import datetime, timedelta
from typing import Any

from fastapi import Depends
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.core.coerce import as_utc, first_not_none, to_float, to_int
from app.core.thresholds import (
    QUALITY_BAD_COMPLETENESS_BELOW,
    QUALITY_OK_AGE_HOURS,
    QUALITY_WARN_AGE_HOURS,
)
from app.core.units import MS_TO_KMH
from app.db.mongo import DEFAULT_QUERY_MAX_TIME_MS, get_db
from app.repositories.city_repo import registry_names
from app.schemas.quality import CityQuality, QualityStatus
from app.schemas.weather import CurrentWeather

#: Hard cap on bulk range scans to guard single-worker memory on Atlas M0.
MAX_BULK_RANGE_DOCS = 20_000


def _wind_kmh(value: Any) -> float | None:
    """Stored m/s -> contract km/h, preserving None for missing values."""
    speed = to_float(value)
    return speed * MS_TO_KMH if speed is not None else None


def _from_weather_data(doc: dict[str, Any]) -> CurrentWeather | None:
    """``weather_data`` document -> CurrentWeather."""
    observed_at = as_utc(doc.get("timestamp"))
    if observed_at is None:
        return None

    data = doc.get("data") or {}
    main = data.get("main") or {}
    wind = data.get("wind") or {}
    clouds = data.get("clouds") or {}
    weather = data.get("weather") or []
    weather_code = weather[0].get("id") if weather and isinstance(weather[0], dict) else None

    return CurrentWeather(
        city=doc.get("city", "unknown"),
        latitude=to_float(doc.get("latitude")),
        longitude=to_float(doc.get("longitude")),
        temperature=to_float(first_not_none(doc.get("temperature"), main.get("temp"))),
        apparent_temperature=to_float(
            first_not_none(doc.get("feels_like"), main.get("feels_like"))
        ),
        humidity=to_float(first_not_none(doc.get("humidity"), main.get("humidity"))),
        pressure=to_float(first_not_none(doc.get("pressure"), main.get("pressure"))),
        wind_speed=_wind_kmh(first_not_none(doc.get("wind_speed"), wind.get("speed"))),
        wind_direction=to_float(first_not_none(doc.get("wind_direction"), wind.get("deg"))),
        precipitation=to_float(
            first_not_none(data.get("precipitation"), doc.get("precipitation"), doc.get("rain"))
        ),
        cloud_cover=to_float(clouds.get("all")),
        weather_code=to_int(weather_code),
        observed_at=observed_at,
    )


def _from_raw_weather(doc: dict[str, Any]) -> CurrentWeather | None:
    """``raw_weather`` document -> CurrentWeather."""
    observed_at = as_utc(doc.get("timestamp"))
    if observed_at is None:
        return None

    payload = doc.get("payload") or {}
    current = payload.get("current") or {}

    return CurrentWeather(
        city=doc.get("city", payload.get("city", "unknown")),
        latitude=to_float(payload.get("latitude")),
        longitude=to_float(payload.get("longitude")),
        temperature=to_float(current.get("temperature_2m")),
        apparent_temperature=to_float(current.get("apparent_temperature")),
        humidity=to_float(current.get("relative_humidity_2m")),
        pressure=to_float(current.get("surface_pressure")),
        wind_speed=_wind_kmh(current.get("wind_speed_10m")),
        wind_direction=to_float(current.get("wind_direction_10m")),
        precipitation=to_float(first_not_none(current.get("precipitation"), current.get("rain"))),
        cloud_cover=to_float(current.get("cloud_cover")),
        weather_code=to_int(current.get("weather_code")),
        is_day=to_int(current.get("is_day")),
        observed_at=observed_at,
    )


def _map_all(docs: list[dict[str, Any]], mapper) -> list[CurrentWeather]:
    return [point for point in (mapper(doc) for doc in docs) if point is not None]


#: Contract field -> stored paths, used to build a Mongo projection. Both the
#: top-level and nested spellings are listed because the two writers disagree;
#: ``_from_weather_data`` / ``_from_raw_weather`` already resolve either one.
_CURRENT_FIELD_PATHS: dict[str, tuple[str, ...]] = {
    "temperature": ("temperature", "data.main.temp"),
    "apparent_temperature": ("feels_like", "data.main.feels_like"),
    "humidity": ("humidity", "data.main.humidity"),
    "pressure": ("pressure", "data.main.pressure"),
    "wind_speed": ("wind_speed", "data.wind.speed"),
    "wind_direction": ("wind_direction", "data.wind.deg"),
    "precipitation": ("data.precipitation", "precipitation", "rain"),
    "cloud_cover": ("data.clouds.all",),
    "weather_code": ("data.weather",),
}

_RAW_FIELD_PATHS: dict[str, tuple[str, ...]] = {
    "temperature": ("payload.current.temperature_2m",),
    "apparent_temperature": ("payload.current.apparent_temperature",),
    "humidity": ("payload.current.relative_humidity_2m",),
    "pressure": ("payload.current.surface_pressure",),
    "wind_speed": ("payload.current.wind_speed_10m",),
    "wind_direction": ("payload.current.wind_direction_10m",),
    "precipitation": ("payload.current.precipitation", "payload.current.rain"),
    "cloud_cover": ("payload.current.cloud_cover",),
    "weather_code": ("payload.current.weather_code",),
    "is_day": ("payload.current.is_day",),
}

#: Columns ``_from_weather_data`` / ``_from_raw_weather`` need regardless of the
#: requested projection: the two collections store the coordinates in different
#: places (top-level vs. nested under ``payload``), so the identity set is
#: collection-specific. Omitting them serializes ``latitude``/``longitude`` as
#: null whenever a projection is used.
_CURRENT_IDENTITY: tuple[str, ...] = ("city", "timestamp", "latitude", "longitude")
_RAW_IDENTITY: tuple[str, ...] = (
    "city",
    "timestamp",
    "payload.latitude",
    "payload.longitude",
)


def _projection(
    fields: list[str] | None,
    paths: dict[str, tuple[str, ...]],
    identity: tuple[str, ...],
):
    """Projection limited to ``fields`` plus ``identity`` columns, or None for all."""
    if not fields:
        return None
    projection: dict[str, int] = {column: 1 for column in identity}
    for field in fields:
        for path in paths.get(field, ()):
            projection[path] = 1
    return projection


def _downsample_by_step(points: list[CurrentWeather], step_hours: int) -> list[CurrentWeather]:
    """Keep the first observation per ``step_hours``-wide UTC bucket, per city."""
    if step_hours <= 1:
        return points
    bucket_seconds = step_hours * 3600
    kept: list[CurrentWeather] = []
    seen: set[tuple[str, int]] = set()
    for point in points:
        bucket = int(point.observed_at.timestamp()) // bucket_seconds
        if (point.city, bucket) in seen:
            continue
        seen.add((point.city, bucket))
        kept.append(point)
    return kept


#: Data-quality thresholds from ``docs/batch4-contract.md`` (Contract 5).
#: Completeness and age are graded independently, then the worse of the two wins.
#: The age gates live in ``app.core.thresholds`` (12 h ok / 18 h warn, shared
#: with the watchdog and the prediction badge) so no surface can drift from
#: another. ``QUALITY_WARN_COMPLETENESS`` is an alias of the shared
#: ``QUALITY_BAD_COMPLETENESS_BELOW``: the same 0.80 boundary, one literal.
QUALITY_OK_COMPLETENESS = 0.95
QUALITY_WARN_COMPLETENESS = QUALITY_BAD_COMPLETENESS_BELOW

_STATUS_RANK: dict[str, int] = {"ok": 0, "warn": 1, "bad": 2}


def _grade(value: float | None, ok: float, warn: float, *, lower_is_better: bool) -> QualityStatus:
    """Map a metric to ``ok``/``warn``/``bad``; ``None`` is always ``bad``."""
    if value is None:
        return "bad"
    if lower_is_better:
        if value <= ok:
            return "ok"
        return "warn" if value <= warn else "bad"
    if value >= ok:
        return "ok"
    return "warn" if value >= warn else "bad"


def _quality_status(completeness: float, age_hours: float | None) -> QualityStatus:
    """Worst of the completeness grade and the freshness grade."""
    completeness_status = _grade(
        completeness, QUALITY_OK_COMPLETENESS, QUALITY_WARN_COMPLETENESS, lower_is_better=False
    )
    age_status = _grade(
        age_hours, QUALITY_OK_AGE_HOURS, QUALITY_WARN_AGE_HOURS, lower_is_better=True
    )
    return max((completeness_status, age_status), key=_STATUS_RANK.__getitem__)


class WeatherRepository:
    def __init__(self, db: AsyncIOMotorDatabase) -> None:
        self._db = db

    @property
    def _current(self):
        return self._db["weather_data"]

    @property
    def _raw(self):
        return self._db["raw_weather"]

    @property
    def _features(self):
        return self._db["weather_features"]

    async def list_cities(self) -> list[str]:
        cities = set(await self._current.distinct("city"))
        cities.update(await self._raw.distinct("city"))
        return sorted(city for city in cities if city)

    async def latest_for_city(self, city: str) -> CurrentWeather | None:
        """Newest observation for one city: ``raw_weather`` first, legacy as fallback."""
        doc = await self._raw.find_one({"city": city}, sort=[("timestamp", -1)])
        if doc is not None:
            return _from_raw_weather(doc)

        doc = await self._current.find_one({"city": city}, sort=[("timestamp", -1)])
        return _from_weather_data(doc) if doc is not None else None

    async def latest_per_city(self) -> list[CurrentWeather]:
        """One newest observation per registered city: ``raw_weather`` first, legacy fallback.

        Filters by ``registry_names(db)`` so deleted stations stop appearing on
        the map and current-weather list, and projects away ``payload.hourly``
        so the hot path stays compact.
        """
        names = await registry_names(self._db)
        raw_pipeline = [
            {"$match": {"city": {"$in": names}}},
            {"$sort": {"city": 1, "timestamp": -1}},
            {"$group": {"_id": "$city", "latest": {"$first": "$$ROOT"}}},
            {"$replaceRoot": {"newRoot": "$latest"}},
            {
                "$project": {
                    "city": 1,
                    "timestamp": 1,
                    "payload.latitude": 1,
                    "payload.longitude": 1,
                    "payload.current": 1,
                }
            },
            {"$sort": {"city": 1}},
        ]
        docs = [
            doc
            async for doc in self._raw.aggregate(
                raw_pipeline, allowDiskUse=True, maxTimeMS=DEFAULT_QUERY_MAX_TIME_MS
            )
        ]
        if docs:
            return _map_all(docs, _from_raw_weather)

        legacy_pipeline = [
            {"$match": {"city": {"$in": names}}},
            {"$sort": {"city": 1, "timestamp": -1}},
            {"$group": {"_id": "$city", "latest": {"$first": "$$ROOT"}}},
            {"$replaceRoot": {"newRoot": "$latest"}},
            {"$sort": {"city": 1}},
        ]
        docs = [
            doc
            async for doc in self._current.aggregate(
                legacy_pipeline, allowDiskUse=True, maxTimeMS=DEFAULT_QUERY_MAX_TIME_MS
            )
        ]
        return _map_all(docs, _from_weather_data)

    async def find_range(
        self,
        city: str,
        start: datetime,
        end: datetime,
        limit: int = 1000,
        newest_first: bool = True,
    ) -> list[CurrentWeather]:
        """Observations in ``[start, end]``.

        ``raw_weather`` first; ``weather_data`` only when it has no rows in the
        window, so one leftover legacy document cannot shrink the history to a
        single point.
        """
        query = {"city": city, "timestamp": {"$gte": start, "$lte": end}}
        direction = -1 if newest_first else 1

        cursor = self._raw.find(query).sort("timestamp", direction).limit(limit)
        docs = [doc async for doc in cursor]
        if docs:
            return _map_all(docs, _from_raw_weather)

        cursor = self._current.find(query).sort("timestamp", direction).limit(limit)
        docs = [doc async for doc in cursor]
        return _map_all(docs, _from_weather_data)

    async def find_many_in_range(
        self,
        cities: list[str],
        start: datetime,
        end: datetime,
        fields: list[str] | None = None,
        step_hours: int = 1,
    ) -> list[CurrentWeather]:
        """Bulk read for ``cities`` in ``[start, end]`` with one query per collection.

        ``raw_weather`` is read first; any requested city without rows in range
        falls back to ``weather_data`` (the repo's usual policy, applied per city
        here because the request spans cities). ``fields`` limits the Mongo
        projection to the requested contract fields — never to the query alone.

        Sorted ``(city asc, timestamp desc)`` to match the
        ``{city: 1, timestamp: -1}`` index, so the server walks the index with no
        blocking ``SORT`` stage (code 292). Output is ascending because the
        in-Python sort below reorders the points.
        """
        requested = list(dict.fromkeys(city for city in cities if city))
        if not requested:
            return []

        query = {"city": {"$in": requested}, "timestamp": {"$gte": start, "$lte": end}}
        sort: list[tuple[str, int]] = [("city", 1), ("timestamp", -1)]

        cursor = (
            self._raw.find(query, _projection(fields, _RAW_FIELD_PATHS, _RAW_IDENTITY))
            .sort(sort)
            .limit(MAX_BULK_RANGE_DOCS)
        )
        points = _map_all([doc async for doc in cursor], _from_raw_weather)

        missing = [city for city in requested if city not in {point.city for point in points}]
        if missing:
            fallback = {
                "city": {"$in": missing},
                "timestamp": {"$gte": start, "$lte": end},
            }
            legacy_cursor = (
                self._current.find(
                    fallback, _projection(fields, _CURRENT_FIELD_PATHS, _CURRENT_IDENTITY)
                )
                .sort(sort)
                .limit(MAX_BULK_RANGE_DOCS)
            )
            points.extend(_map_all([doc async for doc in legacy_cursor], _from_weather_data))

        points.sort(key=lambda point: (point.city, point.observed_at))
        return _downsample_by_step(points, step_hours)

    async def quality_report(self, days: int, now: datetime) -> list[CityQuality]:
        """Per-city data-quality meter over ``weather_features`` in ``[now-days, now]``.

        Collapsed into ONE MongoDB ``$group`` aggregation (plus at most ONE bulk
        fallback aggregation for silent stations with zero rows in the window),
        replacing the previous 14–28 N+1 cursors. The city set always comes from
        ``registry_names(db)`` so silent stations are reported ``bad`` and
        deleted stations stop appearing.
        """
        start = now - timedelta(days=days)
        names = await registry_names(self._db)
        expected_hours = days * 24

        window_pipeline = [
            {
                "$match": {
                    "city": {"$in": names},
                    "timestamp": {"$gte": start, "$lte": now},
                }
            },
            {"$sort": {"city": 1, "timestamp": -1}},
            {
                "$group": {
                    "_id": {
                        "city": "$city",
                        "hour": {"$dateTrunc": {"date": "$timestamp", "unit": "hour"}},
                    },
                    "temperature": {"$first": "$temperature"},
                    "latest_ts": {"$max": "$timestamp"},
                }
            },
            {
                "$group": {
                    "_id": "$_id.city",
                    "entries": {"$push": {"hour": "$_id.hour", "temperature": "$temperature"}},
                    "latest_at": {"$max": "$latest_ts"},
                }
            },
        ]

        grouped: dict[str, dict[str, Any]] = {}
        async for doc in self._features.aggregate(
            window_pipeline, allowDiskUse=True, maxTimeMS=DEFAULT_QUERY_MAX_TIME_MS
        ):
            city_name = doc.get("_id")
            if isinstance(city_name, str):
                grouped[city_name] = doc

        silent_cities = [city for city in names if city not in grouped]
        fallback_latest: dict[str, datetime | None] = {}
        if silent_cities:
            fallback_pipeline = [
                {"$match": {"city": {"$in": silent_cities}}},
                {"$sort": {"city": 1, "timestamp": -1}},
                {"$group": {"_id": "$city", "latest_at": {"$first": "$timestamp"}}},
            ]
            async for doc in self._features.aggregate(
                fallback_pipeline, allowDiskUse=True, maxTimeMS=DEFAULT_QUERY_MAX_TIME_MS
            ):
                city_name = doc.get("_id")
                if isinstance(city_name, str):
                    fallback_latest[city_name] = as_utc(doc.get("latest_at"))

        results: list[CityQuality] = []
        for city in names:
            summary = grouped.get(city)
            if summary is None:
                last_observed_at = fallback_latest.get(city)
                age_hours = (
                    (now - last_observed_at).total_seconds() / 3600.0
                    if last_observed_at is not None
                    else None
                )
                results.append(
                    CityQuality(
                        city=city,
                        expected_hours=expected_hours,
                        observed_hours=0,
                        completeness=0.0,
                        max_gap_hours=0.0,
                        null_rate=None,
                        last_observed_at=last_observed_at,
                        age_hours=age_hours,
                        status=_quality_status(0.0, age_hours),
                    )
                )
                continue

            raw_entries = summary.get("entries") or []
            rows: list[tuple[datetime, Any]] = []
            for entry in raw_entries:
                if not isinstance(entry, dict):
                    continue
                hour_ts = as_utc(entry.get("hour"))
                if hour_ts is not None:
                    rows.append((hour_ts, entry.get("temperature")))
            rows.sort(key=lambda item: item[0])

            observed_hours = len(rows)
            completeness = min(1.0, observed_hours / expected_hours) if expected_hours else 0.0
            gaps = [
                (rows[index + 1][0] - rows[index][0]).total_seconds() / 3600.0
                for index in range(len(rows) - 1)
            ]
            nulls = sum(1 for _, temperature in rows if to_float(temperature) is None)
            null_rate = (nulls / observed_hours) if observed_hours else None
            last_observed_at = as_utc(summary.get("latest_at"))
            age_hours = (
                (now - last_observed_at).total_seconds() / 3600.0
                if last_observed_at is not None
                else None
            )
            results.append(
                CityQuality(
                    city=city,
                    expected_hours=expected_hours,
                    observed_hours=observed_hours,
                    completeness=completeness,
                    max_gap_hours=max(gaps, default=0.0),
                    null_rate=null_rate,
                    last_observed_at=last_observed_at,
                    age_hours=age_hours,
                    status=_quality_status(completeness, age_hours),
                )
            )
        return results


def get_weather_repo(db: AsyncIOMotorDatabase = Depends(get_db)) -> WeatherRepository:
    return WeatherRepository(db)
