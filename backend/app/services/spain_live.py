"""Zero-storage 120-city real-time Spain live weather mesh (batched Open-Meteo).

Fetches current weather across 120 curated Spanish municipalities in a single
multi-coordinate Open-Meteo ``/v1/forecast`` request (~230 ms, zero MongoDB
reads or writes). Covers all 19 Autonomous Communities and Cities, all 50
provincial capitals + Ceuta + Melilla, all 4 Balearic islands, all 7 Canary
islands, coastal capes, interior cold poles, and mountain passes.

Resilience guarantees:
* Protected by :class:`CircuitBreaker` (including RFC 9110 ``Retry-After`` on 429).
* Concurrent upstream fetches are single-flighted via ``_inflight``.
* Retains the last-known-good snapshot in RAM so transient upstream outages
  degrade gracefully instead of failing callers with HTTP 502.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Final

import httpx
from fastapi import Request

from app.core.cache import TTLCache
from app.core.coerce import first_not_none, to_float, to_int
from app.core.config import Settings
from app.core.resilience import CircuitBreaker, parse_retry_after
from app.schemas.map import (
    SpainLiveFeature,
    SpainLiveFeatureCollection,
    SpainLiveProperties,
    StationPoint,
)

logger = logging.getLogger(__name__)

#: Open-Meteo ``current=`` variables requested in one batched multi-city call.
SPAIN_LIVE_CURRENT_VARS: Final[str] = (
    "temperature_2m,relative_humidity_2m,apparent_temperature,rain,precipitation,"
    "weather_code,cloud_cover,pressure_msl,wind_speed_10m,wind_direction_10m,wind_gusts_10m"
)

#: Key used in ``_inflight`` to coalesce concurrent full-mesh upstream fetches.
_INFLIGHT_KEY: Final[str] = "spain-live"


@dataclass(frozen=True, slots=True)
class SpainLiveCity:
    """Static metadata for one station in the 120-city real-time Spain mesh."""

    name: str
    province: str
    community: str
    latitude: float
    longitude: float
    elevation: float


#: Curated 120-city Spanish weather network:
#: * 54 persistent ML stations (all 50 provincial capitals + Ceuta + Melilla +
#:   legacy El Ejido & Paterna, keeping ``"Malaga"`` byte-exact).
#: * 66 additional live-mesh cities completing all 19 Autonomous Communities and
#:   Cities, all 4 Balearic islands, all 7 Canary islands, major coasts, interior
#:   cold poles, and mountain passes.
SPAIN_LIVE_CITIES: Final[tuple[SpainLiveCity, ...]] = (
    # --- 54 persistent ML stations (14 existing + 40 capitals / autonomous cities) ---
    SpainLiveCity("Madrid", "Madrid", "Comunidad de Madrid", 40.4168, -3.7038, 667.0),
    SpainLiveCity("Barcelona", "Barcelona", "Cataluña", 41.3851, 2.1734, 12.0),
    SpainLiveCity("Valencia", "Valencia", "Comunitat Valenciana", 39.4699, -0.3763, 15.0),
    SpainLiveCity("Sevilla", "Sevilla", "Andalucía", 37.3891, -5.9845, 11.0),
    SpainLiveCity("Zaragoza", "Zaragoza", "Aragón", 41.6488, -0.8891, 208.0),
    SpainLiveCity("Malaga", "Málaga", "Andalucía", 36.7213, -4.4214, 11.0),
    SpainLiveCity("Murcia", "Murcia", "Región de Murcia", 37.9922, -1.1307, 43.0),
    SpainLiveCity("Palma", "Illes Balears", "Illes Balears", 39.5696, 2.6502, 13.0),
    SpainLiveCity("Bilbao", "Bizkaia", "País Vasco", 43.2630, -2.9350, 19.0),
    SpainLiveCity("Alicante", "Alicante", "Comunitat Valenciana", 38.3452, -0.4810, 5.0),
    SpainLiveCity("Granada", "Granada", "Andalucía", 37.1773, -3.5986, 738.0),
    SpainLiveCity("Almería", "Almería", "Andalucía", 36.8381, -2.4597, 23.0),
    SpainLiveCity("El Ejido", "Almería", "Andalucía", 36.7756, -2.8144, 80.0),
    SpainLiveCity("Paterna", "Valencia", "Comunitat Valenciana", 39.5028, -0.4408, 70.0),
    SpainLiveCity("Vitoria-Gasteiz", "Álava", "País Vasco", 42.8467, -2.6716, 525.0),
    SpainLiveCity("Albacete", "Albacete", "Castilla-La Mancha", 38.9943, -1.8585, 686.0),
    SpainLiveCity("Ávila", "Ávila", "Castilla y León", 40.6567, -4.6812, 1131.0),
    SpainLiveCity("Badajoz", "Badajoz", "Extremadura", 38.8794, -6.9707, 185.0),
    SpainLiveCity("Burgos", "Burgos", "Castilla y León", 42.3439, -3.6969, 859.0),
    SpainLiveCity("Cáceres", "Cáceres", "Extremadura", 39.4753, -6.3724, 459.0),
    SpainLiveCity("Cádiz", "Cádiz", "Andalucía", 36.5271, -6.2886, 13.0),
    SpainLiveCity(
        "Castellón de la Plana", "Castellón", "Comunitat Valenciana", 39.9864, -0.0513, 30.0
    ),
    SpainLiveCity("Ciudad Real", "Ciudad Real", "Castilla-La Mancha", 38.9848, -3.9274, 628.0),
    SpainLiveCity("Córdoba", "Córdoba", "Andalucía", 37.8882, -4.7794, 123.0),
    SpainLiveCity("A Coruña", "A Coruña", "Galicia", 43.3623, -8.4115, 26.0),
    SpainLiveCity("Cuenca", "Cuenca", "Castilla-La Mancha", 40.0704, -2.1374, 946.0),
    SpainLiveCity("Girona", "Girona", "Cataluña", 41.9794, 2.8214, 70.0),
    SpainLiveCity("Guadalajara", "Guadalajara", "Castilla-La Mancha", 40.6337, -3.1674, 708.0),
    SpainLiveCity("San Sebastián", "Gipuzkoa", "País Vasco", 43.3183, -1.9812, 6.0),
    SpainLiveCity("Huelva", "Huelva", "Andalucía", 37.2614, -6.9447, 54.0),
    SpainLiveCity("Huesca", "Huesca", "Aragón", 42.1401, -0.4089, 488.0),
    SpainLiveCity("Jaén", "Jaén", "Andalucía", 37.7796, -3.7849, 573.0),
    SpainLiveCity("León", "León", "Castilla y León", 42.5987, -5.5671, 837.0),
    SpainLiveCity("Lleida", "Lleida", "Cataluña", 41.6176, 0.6200, 155.0),
    SpainLiveCity("Logroño", "La Rioja", "La Rioja", 42.4627, -2.4450, 384.0),
    SpainLiveCity("Lugo", "Lugo", "Galicia", 43.0097, -7.5567, 465.0),
    SpainLiveCity("Pamplona", "Navarra", "Comunidad Foral de Navarra", 42.8125, -1.6458, 449.0),
    SpainLiveCity("Ourense", "Ourense", "Galicia", 42.3358, -7.8639, 139.0),
    SpainLiveCity("Oviedo", "Asturias", "Principado de Asturias", 43.3619, -5.8494, 232.0),
    SpainLiveCity("Palencia", "Palencia", "Castilla y León", 42.0096, -4.5288, 749.0),
    SpainLiveCity("Las Palmas de Gran Canaria", "Las Palmas", "Canarias", 28.1235, -15.4363, 8.0),
    SpainLiveCity("Pontevedra", "Pontevedra", "Galicia", 42.4310, -8.6444, 20.0),
    SpainLiveCity("Salamanca", "Salamanca", "Castilla y León", 40.9701, -5.6635, 802.0),
    SpainLiveCity(
        "Santa Cruz de Tenerife", "Santa Cruz de Tenerife", "Canarias", 28.4636, -16.2518, 4.0
    ),
    SpainLiveCity("Santander", "Cantabria", "Cantabria", 43.4623, -3.8099, 15.0),
    SpainLiveCity("Segovia", "Segovia", "Castilla y León", 40.9429, -4.1088, 1005.0),
    SpainLiveCity("Soria", "Soria", "Castilla y León", 41.7665, -2.4790, 1063.0),
    SpainLiveCity("Tarragona", "Tarragona", "Cataluña", 41.1189, 1.2445, 68.0),
    SpainLiveCity("Teruel", "Teruel", "Aragón", 40.3456, -1.1065, 915.0),
    SpainLiveCity("Toledo", "Toledo", "Castilla-La Mancha", 39.8628, -4.0273, 529.0),
    SpainLiveCity("Valladolid", "Valladolid", "Castilla y León", 41.6523, -4.7245, 698.0),
    SpainLiveCity("Zamora", "Zamora", "Castilla y León", 41.5035, -5.7467, 652.0),
    SpainLiveCity("Ceuta", "Ceuta", "Ceuta", 35.8894, -5.3213, 10.0),
    SpainLiveCity("Melilla", "Melilla", "Melilla", 35.2923, -2.9381, 30.0),
    # --- 66 additional live-mesh cities (completing 120 Spanish locations) ---
    # Galicia & Cantabrian Coast / Northwest
    SpainLiveCity("Vigo", "Pontevedra", "Galicia", 42.2406, -8.7207, 28.0),
    SpainLiveCity("Santiago de Compostela", "A Coruña", "Galicia", 42.8782, -8.5448, 260.0),
    SpainLiveCity("Ferrol", "A Coruña", "Galicia", 43.4832, -8.2369, 15.0),
    SpainLiveCity("Finisterre", "A Coruña", "Galicia", 42.9056, -9.2627, 40.0),
    SpainLiveCity("Gijón", "Asturias", "Principado de Asturias", 43.5322, -5.6611, 10.0),
    SpainLiveCity("Avilés", "Asturias", "Principado de Asturias", 43.5547, -5.9248, 12.0),
    SpainLiveCity("Torrelavega", "Cantabria", "Cantabria", 43.3494, -4.0479, 25.0),
    SpainLiveCity("Reinosa", "Cantabria", "Cantabria", 43.0005, -4.1394, 851.0),
    SpainLiveCity("Irún", "Gipuzkoa", "País Vasco", 43.3378, -1.7888, 20.0),
    # Ebro Valley, Pyrenees & Northeast
    SpainLiveCity("Tudela", "Navarra", "Comunidad Foral de Navarra", 42.0617, -1.6067, 264.0),
    SpainLiveCity("Jaca", "Huesca", "Aragón", 42.5704, -0.5499, 820.0),
    SpainLiveCity("Alcañiz", "Teruel", "Aragón", 41.0504, -0.1333, 340.0),
    SpainLiveCity("Vielha", "Lleida", "Cataluña", 42.7024, 0.7966, 974.0),
    SpainLiveCity("La Seu d'Urgell", "Lleida", "Cataluña", 42.3587, 1.4614, 691.0),
    SpainLiveCity("Figueres", "Girona", "Cataluña", 42.2666, 2.9616, 39.0),
    SpainLiveCity("Manresa", "Barcelona", "Cataluña", 41.7282, 1.8240, 238.0),
    SpainLiveCity("Sabadell", "Barcelona", "Cataluña", 41.5433, 2.1094, 190.0),
    SpainLiveCity("Reus", "Tarragona", "Cataluña", 41.1561, 1.1069, 117.0),
    SpainLiveCity("Tortosa", "Tarragona", "Cataluña", 40.8125, 0.5216, 12.0),
    # Meseta, Sistema Central & Interior Cold Poles
    SpainLiveCity("Ponferrada", "León", "Castilla y León", 42.5466, -6.5962, 544.0),
    SpainLiveCity("Aranda de Duero", "Burgos", "Castilla y León", 41.6704, -3.6892, 798.0),
    SpainLiveCity("Miranda de Ebro", "Burgos", "Castilla y León", 42.6865, -2.9469, 471.0),
    SpainLiveCity("Navacerrada", "Madrid", "Comunidad de Madrid", 40.7886, -4.0033, 1858.0),
    SpainLiveCity("Alcalá de Henares", "Madrid", "Comunidad de Madrid", 40.4818, -3.3643, 588.0),
    SpainLiveCity("Aranjuez", "Madrid", "Comunidad de Madrid", 40.0311, -3.6025, 489.0),
    SpainLiveCity(
        "Molina de Aragón", "Guadalajara", "Castilla-La Mancha", 40.8439, -1.8884, 1065.0
    ),
    SpainLiveCity("Talavera de la Reina", "Toledo", "Castilla-La Mancha", 39.9635, -4.8308, 373.0),
    SpainLiveCity("Puertollano", "Ciudad Real", "Castilla-La Mancha", 38.6871, -4.1073, 708.0),
    SpainLiveCity("Plasencia", "Cáceres", "Extremadura", 40.0297, -6.0884, 415.0),
    SpainLiveCity("Mérida", "Badajoz", "Extremadura", 38.9161, -6.3437, 217.0),
    # Levante & Murcia Mediterranean Arc
    SpainLiveCity("Morella", "Castellón", "Comunitat Valenciana", 40.6194, -0.1003, 984.0),
    SpainLiveCity("Sagunto", "Valencia", "Comunitat Valenciana", 39.6798, -0.2783, 49.0),
    SpainLiveCity("Requena", "Valencia", "Comunitat Valenciana", 39.4883, -1.1011, 692.0),
    SpainLiveCity("Gandía", "Valencia", "Comunitat Valenciana", 38.9680, -0.1845, 22.0),
    SpainLiveCity("Dénia", "Alicante", "Comunitat Valenciana", 38.8408, 0.1057, 22.0),
    SpainLiveCity("Benidorm", "Alicante", "Comunitat Valenciana", 38.5411, -0.1225, 15.0),
    SpainLiveCity("Elche", "Alicante", "Comunitat Valenciana", 38.2699, -0.7126, 86.0),
    SpainLiveCity("Torrevieja", "Alicante", "Comunitat Valenciana", 37.9786, -0.6822, 7.0),
    SpainLiveCity("Yecla", "Murcia", "Región de Murcia", 38.6137, -1.1147, 602.0),
    SpainLiveCity("Cartagena", "Murcia", "Región de Murcia", 37.6257, -0.9966, 10.0),
    SpainLiveCity("Lorca", "Murcia", "Región de Murcia", 37.6776, -1.7017, 353.0),
    # Andalusia, Strait of Gibraltar & Sierra Nevada
    SpainLiveCity("Cabo de Gata", "Almería", "Andalucía", 36.7219, -2.1931, 45.0),
    SpainLiveCity("Roquetas de Mar", "Almería", "Andalucía", 36.7642, -2.6148, 10.0),
    SpainLiveCity("Baza", "Granada", "Andalucía", 37.4907, -2.7726, 844.0),
    SpainLiveCity("Sierra Nevada", "Granada", "Andalucía", 37.0953, -3.3991, 2100.0),
    SpainLiveCity("Motril", "Granada", "Andalucía", 36.7458, -3.5179, 45.0),
    SpainLiveCity("Úbeda", "Jaén", "Andalucía", 38.0133, -3.3705, 748.0),
    SpainLiveCity("Linares", "Jaén", "Andalucía", 38.0952, -3.6360, 419.0),
    SpainLiveCity("Lucena", "Córdoba", "Andalucía", 37.4089, -4.4853, 485.0),
    SpainLiveCity("Antequera", "Málaga", "Andalucía", 37.0194, -4.5612, 575.0),
    SpainLiveCity("Ronda", "Málaga", "Andalucía", 36.7462, -5.1612, 739.0),
    SpainLiveCity("Marbella", "Málaga", "Andalucía", 36.5099, -4.8862, 22.0),
    SpainLiveCity("Écija", "Sevilla", "Andalucía", 37.5422, -5.0826, 100.0),
    SpainLiveCity("Jerez de la Frontera", "Cádiz", "Andalucía", 36.6866, -6.1370, 56.0),
    SpainLiveCity("Algeciras", "Cádiz", "Andalucía", 36.1408, -5.4562, 20.0),
    SpainLiveCity("Tarifa", "Cádiz", "Andalucía", 36.0143, -5.6044, 7.0),
    # Balearic Islands (all 4 major islands)
    SpainLiveCity("Alcúdia", "Illes Balears", "Illes Balears", 39.8532, 3.1214, 13.0),
    SpainLiveCity("Maó", "Illes Balears", "Illes Balears", 39.8885, 4.2658, 72.0),
    SpainLiveCity("Eivissa", "Illes Balears", "Illes Balears", 38.9067, 1.4206, 10.0),
    SpainLiveCity("Sant Francesc Xavier", "Illes Balears", "Illes Balears", 38.7057, 1.4281, 35.0),
    # Canary Islands (completing all 7 major islands)
    SpainLiveCity("Arrecife", "Las Palmas", "Canarias", 28.9630, -13.5477, 20.0),
    SpainLiveCity("Puerto del Rosario", "Las Palmas", "Canarias", 28.5004, -13.8627, 16.0),
    SpainLiveCity("Maspalomas", "Las Palmas", "Canarias", 27.7606, -15.5860, 15.0),
    SpainLiveCity(
        "Santa Cruz de La Palma", "Santa Cruz de Tenerife", "Canarias", 28.6835, -17.7642, 4.0
    ),
    SpainLiveCity(
        "San Sebastián de La Gomera", "Santa Cruz de Tenerife", "Canarias", 28.0916, -17.1133, 18.0
    ),
    SpainLiveCity("Valverde", "Santa Cruz de Tenerife", "Canarias", 27.8063, -17.9158, 571.0),
)

#: Case-insensitive lookup for enriching persisted fallback stations.
SPAIN_LIVE_CITY_BY_KEY: Final[dict[str, SpainLiveCity]] = {
    city.name.casefold(): city for city in SPAIN_LIVE_CITIES
}


class SpainLiveUnavailable(RuntimeError):
    """Open-Meteo did not answer usefully; the route falls back gracefully."""

    def __init__(self, reason: str, *, retry_after: int | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.retry_after = retry_after


def _parse_observed_at(raw_time: Any, fallback: datetime) -> datetime:
    """Parse an Open-Meteo ``current.time`` (ISO-8601 or unix seconds) as UTC."""
    if isinstance(raw_time, (int, float)) and not isinstance(raw_time, bool):
        if math.isfinite(float(raw_time)):
            try:
                return datetime.fromtimestamp(float(raw_time), tz=timezone.utc)
            except (OverflowError, OSError, ValueError):
                return fallback
    if isinstance(raw_time, str) and raw_time.strip():
        text = raw_time.strip().replace("Z", "+00:00")
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            return fallback
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    return fallback


def _parse_city_feature(
    city: SpainLiveCity, item: Any, *, fetched_at: datetime
) -> SpainLiveFeature | None:
    """One Open-Meteo batch item -> :class:`SpainLiveFeature`, or ``None`` if malformed."""
    if not isinstance(item, dict):
        return None
    current = item.get("current")
    if not isinstance(current, dict):
        return None

    rain_val = to_float(current.get("rain"))
    precip_val = to_float(current.get("precipitation"))
    elevation = to_float(first_not_none(item.get("elevation"), city.elevation))

    return SpainLiveFeature(
        geometry=StationPoint(coordinates=(city.longitude, city.latitude)),
        properties=SpainLiveProperties(
            name=city.name,
            province=city.province,
            community=city.community,
            elevation=elevation,
            temperature=to_float(current.get("temperature_2m")),
            apparent_temperature=to_float(current.get("apparent_temperature")),
            humidity=to_float(current.get("relative_humidity_2m")),
            rain=rain_val if rain_val is not None else precip_val,
            precipitation=precip_val if precip_val is not None else rain_val,
            weather_code=to_int(current.get("weather_code")),
            cloud_cover=to_float(current.get("cloud_cover")),
            pressure=to_float(current.get("pressure_msl")),
            wind_speed=to_float(current.get("wind_speed_10m")),
            wind_direction=to_float(current.get("wind_direction_10m")),
            wind_gusts=to_float(current.get("wind_gusts_10m")),
            observed_at=_parse_observed_at(current.get("time"), fetched_at),
        ),
    )


class SpainLiveService:
    """Batched Open-Meteo client for the 120-city real-time Spain map mesh."""

    def __init__(
        self,
        settings: Settings,
        *,
        cities: Sequence[SpainLiveCity] = SPAIN_LIVE_CITIES,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Any = time.monotonic,
    ) -> None:
        self._forecast_url = settings.open_meteo_forecast_url
        self._cities: tuple[SpainLiveCity, ...] = tuple(cities)
        self._max_stale_seconds = settings.spain_live_max_stale_seconds
        self._clock = clock
        self._breaker = CircuitBreaker(failure_threshold=3, cooldown_seconds=45.0, clock=clock)
        self._response_cache = TTLCache(max_entries=1)
        self._inflight: dict[str, asyncio.Task[SpainLiveFeatureCollection]] = {}
        self._last_good: tuple[float, SpainLiveFeatureCollection] | None = None
        connect_timeout = min(3.0, float(settings.spain_live_timeout_seconds))
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(settings.spain_live_timeout_seconds, connect=connect_timeout),
            limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
            transport=transport,
            headers={"Accept": "application/json"},
        )

    @property
    def cities(self) -> tuple[SpainLiveCity, ...]:
        return self._cities

    @property
    def response_cache(self) -> TTLCache:
        """Dedicated 1-slot response cache isolated from caller-parameterized ``proxy_cache``."""
        return self._response_cache

    def circuit_status(self) -> dict[str, Any]:
        return self._breaker.status()

    def stale_snapshot(self) -> SpainLiveFeatureCollection | None:
        """Last-known-good snapshot marked ``degraded=True``, or ``None`` if absent/expired."""
        if self._last_good is None:
            return None
        stored_at, snapshot = self._last_good
        if (self._clock() - stored_at) > self._max_stale_seconds:
            return None
        return snapshot.model_copy(update={"degraded": True, "source": "stale-cache"})

    def clear_stale(self) -> None:
        self._last_good = None
        self._response_cache.clear()
        self._inflight.clear()
        self._breaker.reset()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def collect(self) -> SpainLiveFeatureCollection:
        """Fetch all 120 cities in 1 batched Open-Meteo GET (single-flighted).

        Raises :class:`SpainLiveUnavailable` on upstream or circuit failure so
        ``response_cache`` never pins a degraded fallback for the full 10-min TTL.
        """
        task = self._inflight.get(_INFLIGHT_KEY)
        if task is None:
            if not self._breaker.allow_request():
                retry_after = max(1, math.ceil(self._breaker.retry_after_seconds()))
                raise SpainLiveUnavailable("circuit_open", retry_after=retry_after)
            task = asyncio.create_task(self._fetch_batch())
            self._inflight[_INFLIGHT_KEY] = task

            def _cleanup(done: asyncio.Task[SpainLiveFeatureCollection]) -> None:
                if self._inflight.get(_INFLIGHT_KEY) is done:
                    self._inflight.pop(_INFLIGHT_KEY, None)
                if done.cancelled():
                    self._breaker.release_half_open()
                else:
                    # Retrieve exception so asyncio never logs "Task exception was never retrieved".
                    done.exception()

            task.add_done_callback(_cleanup)
        return await asyncio.shield(task)

    async def _fetch_batch(self) -> SpainLiveFeatureCollection:
        params: dict[str, str | int] = {
            "latitude": ",".join(f"{city.latitude:.4f}" for city in self._cities),
            "longitude": ",".join(f"{city.longitude:.4f}" for city in self._cities),
            "current": SPAIN_LIVE_CURRENT_VARS,
            "forecast_days": 0,
            "wind_speed_unit": "kmh",
            "timezone": "UTC",
        }
        try:
            try:
                response = await self._client.get(self._forecast_url, params=params)
            except httpx.TimeoutException as exc:
                logger.warning("Open-Meteo spain-live request timed out: %s", exc)
                self._breaker.record_failure()
                raise SpainLiveUnavailable("timeout") from exc
            except httpx.HTTPError as exc:
                logger.warning("Open-Meteo spain-live request failed: %s", exc)
                self._breaker.record_failure()
                raise SpainLiveUnavailable("network_error") from exc

            if response.status_code == 429:
                cooldown = parse_retry_after(response.headers, default_seconds=60.0) or 60.0
                self._breaker.trip_cooldown(cooldown)
                retry_after = max(1, math.ceil(cooldown))
                logger.warning(
                    "Open-Meteo spain-live rate limited (429); cooling down for %ss", retry_after
                )
                raise SpainLiveUnavailable("rate_limited", retry_after=retry_after)
            if response.status_code >= 500:
                logger.warning("Open-Meteo spain-live upstream error %s", response.status_code)
                self._breaker.record_failure()
                raise SpainLiveUnavailable("upstream_error")
            if response.status_code != 200:
                logger.warning(
                    "Open-Meteo spain-live rejected request with %s", response.status_code
                )
                raise SpainLiveUnavailable("rejected")

            try:
                payload = response.json()
            except ValueError as exc:
                raise SpainLiveUnavailable("invalid_payload") from exc

            if isinstance(payload, dict) and len(self._cities) == 1:
                items: list[Any] = [payload]
            elif isinstance(payload, list):
                items = payload
            else:
                raise SpainLiveUnavailable("invalid_payload")

            fetched_at = datetime.now(timezone.utc)
            features: list[SpainLiveFeature] = []
            skipped = 0
            for city, item in zip(self._cities, items):
                feature = _parse_city_feature(city, item, fetched_at=fetched_at)
                if feature is None:
                    skipped += 1
                    continue
                features.append(feature)

            if not features:
                self._breaker.record_failure()
                raise SpainLiveUnavailable("empty_payload")

            if skipped:
                logger.info("Skipped %d malformed Open-Meteo spain-live items", skipped)

            snapshot = SpainLiveFeatureCollection(
                count=len(features),
                fetched_at=fetched_at,
                degraded=False,
                source="open-meteo",
                features=features,
            )
            self._breaker.record_success()
            self._last_good = (self._clock(), snapshot)
            return snapshot
        finally:
            self._breaker.release_half_open()
            if self._inflight.get(_INFLIGHT_KEY) is asyncio.current_task():
                self._inflight.pop(_INFLIGHT_KEY, None)


def get_spain_live_service(request: Request) -> SpainLiveService:
    return request.app.state.spain_live
