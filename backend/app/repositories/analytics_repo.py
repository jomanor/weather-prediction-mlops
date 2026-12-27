"""MongoDB access for the read-only analytics endpoints (``/api/analytics/*``).

Both endpoints read ``weather_features``. It is a single overwritten snapshot
bounded by the 180-day ``raw_weather`` TTL (~4.3k hourly rows per city), so every
read is a per-city, index-backed query on the existing
``{city: 1, timestamp: -1}`` index with a ``city``-prefixed sort — no aggregate
pipeline is needed, hence there is no ``allowDiskUse`` to pass here. The
computations run in Python over a bounded window (<= 365 * 24 rows per city), the
same shape as ``WeatherRepository.quality_report``.

Wind speeds in ``weather_features`` are stored in m/s (the Open-Meteo writers
request ``wind_speed_unit=ms``); the contract promises km/h, so the conversion
happens here, at the boundary, and nowhere else.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Iterable

from fastapi import Depends
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.core.coerce import to_float, to_int
from app.core.units import MS_TO_KMH
from app.db.mongo import DEFAULT_QUERY_MAX_TIME_MS, get_db
from app.repositories.city_repo import registry_names
from app.schemas.analytics import (
    DiurnalCell,
    DiurnalResponse,
    WindRoseResponse,
    WindSector,
    WindSpeedBands,
)

#: 16 compass sectors, clockwise from North.
WIND_SECTORS = 16
WIND_SECTOR_DEGREES = 360.0 / WIND_SECTORS  # 22.5°

#: Speed band upper thresholds in km/h (Beaufort-aligned):
#: calm < 5, light [5, 15), moderate [15, 30), strong [30, 50), gale >= 50.
WIND_BAND_CALM_MAX_KMH = 5.0
WIND_BAND_LIGHT_MAX_KMH = 15.0
WIND_BAND_MODERATE_MAX_KMH = 30.0
WIND_BAND_STRONG_MAX_KMH = 50.0


def _speed_bands(speeds_kmh: Iterable[float]) -> WindSpeedBands:
    """Bucket km/h speeds into Beaufort-aligned counts for one compass sector."""
    calm = light = moderate = strong = gale = 0
    for speed in speeds_kmh:
        if speed < WIND_BAND_CALM_MAX_KMH:
            calm += 1
        elif speed < WIND_BAND_LIGHT_MAX_KMH:
            light += 1
        elif speed < WIND_BAND_MODERATE_MAX_KMH:
            moderate += 1
        elif speed < WIND_BAND_STRONG_MAX_KMH:
            strong += 1
        else:
            gale += 1
    return WindSpeedBands(
        calm=calm,
        light=light,
        moderate=moderate,
        strong=strong,
        gale=gale,
    )


def _mean(values: Iterable[float]) -> float | None:
    numbers = list(values)
    if not numbers:
        return None
    return sum(numbers) / len(numbers)


def _wind_sector(direction: float | None) -> int | None:
    """``round(dir / 22.5) % 16``; None when the direction is missing."""
    if direction is None:
        return None
    return int(round(direction / WIND_SECTOR_DEGREES)) % WIND_SECTORS


class AnalyticsRepository:
    """Read-only analytics over ``weather_features``."""

    def __init__(self, db: AsyncIOMotorDatabase) -> None:
        self._db = db

    @property
    def _features(self):
        return self._db["weather_features"]

    async def _read_features(
        self,
        city: str,
        fields: list[str],
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Per-city feature rows, oldest first, projected to ``fields``.

        The query is an equality on ``city`` plus a ``timestamp`` range, sorted
        ``[("city", 1), ("timestamp", 1)]`` so the ``{city: 1, timestamp: -1}``
        index feeds it directly (reverse scan) with no blocking sort.
        """
        query: dict[str, Any] = {"city": city}
        if start is not None or end is not None:
            window: dict[str, datetime] = {}
            if start is not None:
                window["$gte"] = start
            if end is not None:
                window["$lte"] = end
            query["timestamp"] = window
        projection: dict[str, int] = {"city": 1, "timestamp": 1}
        for field in fields:
            projection[field] = 1
        cursor = (
            self._features.find(query, projection)
            .sort([("city", 1), ("timestamp", 1)])
            .max_time_ms(DEFAULT_QUERY_MAX_TIME_MS)
        )
        return [doc async for doc in cursor]

    async def wind_rose(self, city: str, days: int, now: datetime) -> WindRoseResponse:
        """16-sector wind rose (count + mean speed in km/h) for the window."""
        start = now - timedelta(days=days)
        rows = await self._read_features(
            city, ["wind_direction", "wind_speed"], start=start, end=now
        )
        counts = [0] * WIND_SECTORS
        speeds: list[list[float]] = [[] for _ in range(WIND_SECTORS)]
        for doc in rows:
            sector = _wind_sector(to_float(doc.get("wind_direction")))
            if sector is None:
                continue
            counts[sector] += 1
            speed = to_float(doc.get("wind_speed"))
            if speed is not None:
                speeds[sector].append(speed * MS_TO_KMH)

        sectors: list[WindSector] = []
        for index in range(WIND_SECTORS):
            sector_speeds = speeds[index]
            mean = _mean(sector_speeds)
            sectors.append(
                WindSector(
                    sector=index,
                    count=counts[index],
                    mean_speed=mean,
                    avg_speed=mean,
                    max_speed=max(sector_speeds) if sector_speeds else None,
                    bands=_speed_bands(sector_speeds),
                )
            )
        return WindRoseResponse(city=city, days=days, generated_at=now, sectors=sectors)

    async def diurnal(
        self,
        days: int,
        now: datetime,
        cities: list[str] | None = None,
    ) -> DiurnalResponse:
        """Registry stations (optionally filtered) x local hour 0..23, mean temp per cell.

        One aggregation, not one cursor per city: the 90-day window holds ~30k
        feature rows, and pulling them into the API process measured 2.6-3.4 s
        (warm) on the free instance for 336 cells — over the 2 s SLO. The
        pipeline matches the registry's stations (the ``{city:1,timestamp:-1}``
        index still serves each range) and groups by ``(city, hour)``: ~336
        groups, ~20 kB. The hour is the stored local hour, never a UTC one.
        """
        registry = await registry_names(self._db)
        if cities is not None:
            wanted = {name.strip().casefold() for name in cities if name and name.strip()}
            selected = [name for name in registry if name.casefold() in wanted]
        else:
            selected = list(registry)

        if not selected:
            return DiurnalResponse(days=days, generated_at=now, cells=[])

        start = now - timedelta(days=days)
        pipeline = [
            {
                "$match": {
                    "city": {"$in": selected},
                    "timestamp": {"$gte": start, "$lte": now},
                }
            },
            {
                "$group": {
                    "_id": {"city": "$city", "hour": "$hour"},
                    "tmean": {"$avg": "$temperature"},
                    # `n` counts the non-null temperatures the mean was built on.
                    "n": {"$sum": {"$cond": [{"$ne": ["$temperature", None]}, 1, 0]}},
                }
            },
        ]
        grouped: dict[tuple[str, int], dict] = {}
        cursor = self._features.aggregate(
            pipeline, allowDiskUse=True, maxTimeMS=DEFAULT_QUERY_MAX_TIME_MS
        )
        async for group in cursor:
            key = group.get("_id") or {}
            city = key.get("city")
            hour = to_int(key.get("hour"))
            if city is None or hour is None:
                continue
            grouped[(city, hour)] = group

        cells: list[DiurnalCell] = []
        for city in selected:
            for hour in range(24):
                group = grouped.get((city, hour))
                cells.append(
                    DiurnalCell(
                        city=city,
                        hour=hour,
                        tmean=to_float(group.get("tmean")) if group else None,
                        n=int(group.get("n") or 0) if group else 0,
                    )
                )
        return DiurnalResponse(days=days, generated_at=now, cells=cells)


def get_analytics_repo(db: AsyncIOMotorDatabase = Depends(get_db)) -> AnalyticsRepository:
    return AnalyticsRepository(db)
