"""OpenSky Network client for the real-time aircraft overlay.

The public API is anonymous and keyless: **400 credits per day** with a state
vector resolution of **10 seconds** (OpenSky's own figures). A ``/states/all``
request costs several credits, so the route caches each viewport for
``AIR_TRAFFIC_TTL_SECONDS`` (60 s by default) and the client is expected to poll
no faster than that. The frontend only polls while its layer is enabled and the
tab is visible.

Upstream failures are never exceptions the HTTP layer has to understand: a
429, a 5xx, a timeout or an unreadable payload all raise
:class:`AirTrafficUnavailable`, which the route turns into one machine-readable
503 (``air_traffic_unavailable``). The bbox itself is validated before any
network call; a viewport wider than :data:`MAX_BBOX_SPAN_DEGREES` on either
axis is rejected by the route with a 400.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal

import httpx
from fastapi import Request

from app.core.config import Settings
from app.core.resilience import CircuitBreaker, parse_retry_after
from app.schemas.map import Aircraft, AircraftCollection

logger = logging.getLogger(__name__)

OPEN_SKY_BASE_URL = "https://opensky-network.org/api"
OPEN_SKY_STATES_PATH = "/states/all"
#: adsb.lol's free, keyless v2 endpoint (radius in nautical miles, max 250).
ADSB_LOL_BASE_URL = "https://api.adsb.lol/v2"
ADSB_FI_BASE_URL = "https://opendata.adsb.fi/api/v2"
ADSB_LOL_MAX_RADIUS_NM = 250.0
KNOTS_TO_MS = 0.514444
FEET_TO_METERS = 0.3048
#: Upstream budget, documented here because it justifies the TTL: anonymous
#: callers get 400 credits/day and state vectors are refreshed every 10 s.
OPEN_SKY_ANONYMOUS_CREDITS_PER_DAY = 400
OPEN_SKY_STATE_RESOLUTION_SECONDS = 10

#: Both axes: the route rejects a wider viewport (400) instead of paying for a
#: continental query and then truncating it.
MAX_BBOX_SPAN_DEGREES = 10.0
#: Upstream rows kept per response, nearest first. More than this is not
#: legible at the zooms the overlay is meant for.
MAX_AIRCRAFT = 200

#: OpenSky failure reasons surfaced in the 503 message (never an exception).
AIR_TRAFFIC_UNAVAILABLE = "upstream_unavailable"


@dataclass(frozen=True)
class BBox:
    """A validated viewport in decimal degrees."""

    min_lon: float
    min_lat: float
    max_lon: float
    max_lat: float

    @property
    def center(self) -> tuple[float, float]:
        return (
            (self.min_lon + self.max_lon) / 2,
            (self.min_lat + self.max_lat) / 2,
        )

    @property
    def lon_span(self) -> float:
        return self.max_lon - self.min_lon

    @property
    def lat_span(self) -> float:
        return self.max_lat - self.min_lat

    def rounded(self) -> BBox:
        """The cache key's bbox: one decimal, so a nudge of the map reuses it."""

        def _round(value: float) -> float:
            rounded = round(value, 1)
            # ``round(-0.04, 1)`` is ``-0.0``; normalise so the key is stable.
            return 0.0 if rounded == 0 else rounded

        return BBox(
            min_lon=_round(self.min_lon),
            min_lat=_round(self.min_lat),
            max_lon=_round(self.max_lon),
            max_lat=_round(self.max_lat),
        )

    def cache_key(self) -> str:
        rounded = self.rounded()
        return (
            f"map:aircraft:{rounded.min_lon:.1f},"
            f"{rounded.min_lat:.1f},{rounded.max_lon:.1f},{rounded.max_lat:.1f}"
        )


class InvalidBBox(ValueError):
    """Anything that is not four ordered, finite, in-range coordinates."""


class BBoxTooLarge(InvalidBBox):
    """The viewport exceeds :data:`MAX_BBOX_SPAN_DEGREES` on either axis."""


def parse_bbox(value: str) -> BBox:
    """``minLon,minLat,maxLon,maxLat`` -> validated :class:`BBox`."""
    parts = value.split(",")
    if len(parts) != 4:
        raise InvalidBBox("bbox must be minLon,minLat,maxLon,maxLat")
    try:
        numbers = [float(part.strip()) for part in parts]
    except ValueError as exc:
        raise InvalidBBox("bbox coordinates must be numbers") from exc
    if not all(math.isfinite(number) for number in numbers):
        raise InvalidBBox("bbox coordinates must be finite")
    min_lon, min_lat, max_lon, max_lat = numbers
    if not (-180.0 <= min_lon <= 180.0 and -180.0 <= max_lon <= 180.0):
        raise InvalidBBox("longitude must be within [-180, 180]")
    if not (-90.0 <= min_lat <= 90.0 and -90.0 <= max_lat <= 90.0):
        raise InvalidBBox("latitude must be within [-90, 90]")
    if min_lon >= max_lon or min_lat >= max_lat:
        raise InvalidBBox("bbox min values must be smaller than max values")
    bbox = BBox(min_lon=min_lon, min_lat=min_lat, max_lon=max_lon, max_lat=max_lat)
    if bbox.lon_span > MAX_BBOX_SPAN_DEGREES or bbox.lat_span > MAX_BBOX_SPAN_DEGREES:
        raise BBoxTooLarge(f"bbox must not exceed {MAX_BBOX_SPAN_DEGREES:g} degrees on either axis")
    return bbox


class AirTrafficUnavailable(RuntimeError):
    """OpenSky did not answer usefully; the route maps this to a 503."""

    def __init__(self, reason: str, *, retry_after: int | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.retry_after = retry_after


def _number(value: Any) -> float | None:
    """A float from an OpenSky row cell, ``None`` when absent or not numeric."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, str):
        try:
            parsed = float(value.strip())
        except ValueError:
            return None
        return parsed if math.isfinite(parsed) else None
    return None


def _parse_row(row: Any) -> Aircraft | None:
    """One OpenSky state row -> :class:`Aircraft`, or ``None`` when malformed.

    The upstream array is positional: ``[icao24, callsign, origin_country,
    time_position, last_contact, longitude, latitude, baro_altitude, on_ground,
    velocity, true_track, ...]``. Only the columns the overlay draws are read;
    a row with a missing identity, position or ground flag is skipped rather
    than guessed at.
    """
    if not isinstance(row, (list, tuple)) or len(row) < 11:
        return None
    icao24 = row[0]
    if not isinstance(icao24, str) or not icao24.strip():
        return None
    lon = _number(row[5])
    lat = _number(row[6])
    if lon is None or lat is None:
        return None
    on_ground = row[8]
    if not isinstance(on_ground, bool):
        return None
    callsign = row[1].strip() if isinstance(row[1], str) and row[1].strip() else None
    altitude = _number(row[7])
    if altitude is None:
        # ``geo_altitude`` is column 13; it is the fallback when baro is absent.
        altitude = _number(row[13]) if len(row) > 13 else None
    return Aircraft(
        icao24=icao24.strip().lower(),
        callsign=callsign,
        lat=lat,
        lon=lon,
        altitude_m=altitude,
        velocity_ms=_number(row[9]),
        heading=_number(row[10]),
        on_ground=on_ground,
    )


def _parse_adsblol_row(row: Any) -> Aircraft | None:
    """One adsb.lol aircraft object -> :class:`Aircraft`, or ``None`` when malformed."""
    if not isinstance(row, dict):
        return None
    icao24 = row.get("hex")
    if not isinstance(icao24, str) or not icao24.strip():
        return None
    lon = _number(row.get("lon"))
    lat = _number(row.get("lat"))
    if lon is None or lat is None:
        return None
    alt_baro = row.get("alt_baro")
    on_ground = isinstance(alt_baro, str) and alt_baro.strip().lower() == "ground"
    alt_ft = None if on_ground else _number(alt_baro)
    if alt_ft is None and not on_ground:
        alt_ft = _number(row.get("alt_geom"))
    altitude_m = alt_ft * FEET_TO_METERS if alt_ft is not None else None
    speed_kt = _number(row.get("gs"))
    velocity_ms = speed_kt * KNOTS_TO_MS if speed_kt is not None else None
    callsign_raw = row.get("flight")
    callsign = (
        callsign_raw.strip() if isinstance(callsign_raw, str) and callsign_raw.strip() else None
    )
    return Aircraft(
        icao24=icao24.strip().lower(),
        callsign=callsign,
        lat=lat,
        lon=lon,
        altitude_m=altitude_m,
        velocity_ms=velocity_ms,
        heading=_number(row.get("track")),
        on_ground=on_ground,
    )


def _updated_at_ms(value: Any) -> datetime:
    """adsb.lol's millisecond epoch, or now when it is missing/unusable."""
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        try:
            return datetime.fromtimestamp(float(value) / 1000.0, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            pass
    return datetime.now(timezone.utc)


def _updated_at_seconds(value: Any) -> datetime:
    """adsb.fi's second epoch, or now when it is missing/unusable."""
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        try:
            return datetime.fromtimestamp(float(value), tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            pass
    return datetime.now(timezone.utc)


def _nearest_first(aircraft: list[Aircraft], bbox: BBox) -> list[Aircraft]:
    """Clamp to :data:`MAX_AIRCRAFT`, nearest to the bbox centre first."""
    if len(aircraft) <= MAX_AIRCRAFT:
        return aircraft
    center_lon, center_lat = bbox.center
    # Longitude degrees shrink with latitude; scale them so "nearest" is a
    # screen-distance approximation, not a degrees one.
    lon_scale = math.cos(math.radians(center_lat))

    def distance_squared(plane: Aircraft) -> float:
        dx = (plane.lon - center_lon) * lon_scale
        dy = plane.lat - center_lat
        return dx * dx + dy * dy

    return sorted(aircraft, key=distance_squared)[:MAX_AIRCRAFT]


def _updated_at(payload: dict[str, Any]) -> datetime:
    """OpenSky's state-vector epoch, or now when it is missing/unusable."""
    epoch = payload.get("time")
    if isinstance(epoch, (int, float)) and math.isfinite(float(epoch)):
        try:
            return datetime.fromtimestamp(float(epoch), tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            pass
    return datetime.now(timezone.utc)


class AirTrafficService:
    """Anonymous OpenSky ``/states/all`` client, injectable transport for tests."""

    def __init__(
        self,
        settings: Settings,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base_url = OPEN_SKY_BASE_URL
        self._adsbfi_base_url = settings.air_traffic_adsbfi_base_url
        self._adsblol_base_url = settings.air_traffic_adsblol_base_url
        self._provider = settings.air_traffic_provider
        self._breaker = CircuitBreaker(failure_threshold=3, cooldown_seconds=30.0)
        connect_timeout = min(3.0, float(settings.air_traffic_timeout_seconds))
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(settings.air_traffic_timeout_seconds, connect=connect_timeout),
            limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
            transport=transport,
            headers={"Accept": "application/json"},
        )

    def circuit_status(self) -> dict[str, Any]:
        return self._breaker.status()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def collect(self, bbox: BBox) -> AircraftCollection:
        """Aircraft inside *bbox*; raises :class:`AirTrafficUnavailable` only.

        The caller (the route) owns the TTL cache, so this always performs one
        upstream request unless the process-wide rate-limit/circuit cooldown is
        active.
        """
        if not self._breaker.allow_request():
            retry_after = max(1, math.ceil(self._breaker.retry_after_seconds()))
            raise AirTrafficUnavailable("rate_limited", retry_after=retry_after)

        rounded = bbox.rounded()
        if self._provider == "auto":
            last_error: AirTrafficUnavailable | None = None
            for provider in ("adsbfi", "adsblol"):
                try:
                    if provider == "adsbfi":
                        return await self._collect_adsbfi(rounded)
                    return await self._collect_adsblol(rounded)
                except AirTrafficUnavailable as exc:
                    last_error = exc
                    logger.warning(
                        "Aircraft provider %s unavailable (%s); trying fallback",
                        provider,
                        exc.reason,
                    )
            if last_error is not None:
                raise last_error
        if self._provider == "adsbfi":
            return await self._collect_adsbfi(rounded)
        if self._provider == "adsblol":
            return await self._collect_adsblol(rounded)

        params = {
            "lamin": rounded.min_lat,
            "lomin": rounded.min_lon,
            "lamax": rounded.max_lat,
            "lomax": rounded.max_lon,
        }
        url = f"{self._base_url}{OPEN_SKY_STATES_PATH}"
        try:
            try:
                response = await self._client.get(url, params=params)
            except httpx.TimeoutException as exc:
                logger.warning("OpenSky request timed out: %s", exc)
                self._breaker.record_failure()
                raise AirTrafficUnavailable("timeout") from exc
            except httpx.HTTPError as exc:
                logger.warning("OpenSky request failed: %s", exc)
                self._breaker.record_failure()
                raise AirTrafficUnavailable("network_error") from exc

            if response.status_code == 429:
                cooldown = parse_retry_after(response.headers, default_seconds=60.0) or 60.0
                self._breaker.trip_cooldown(cooldown)
                retry_after = max(1, math.ceil(cooldown))
                logger.warning(
                    "OpenSky rate limit reached (429); cooling down for %ss", retry_after
                )
                raise AirTrafficUnavailable("rate_limited", retry_after=retry_after)
            if response.status_code >= 500:
                logger.warning("OpenSky upstream error %s", response.status_code)
                self._breaker.record_failure()
                raise AirTrafficUnavailable("upstream_error")
            if response.status_code != 200:
                # 4xx other than 429 is a request-shape problem on our side; still
                # never leak it as an exception the route did not map.
                logger.warning("OpenSky rejected the request with %s", response.status_code)
                raise AirTrafficUnavailable("rejected")

            try:
                payload = response.json()
            except ValueError as exc:
                raise AirTrafficUnavailable("invalid_payload") from exc
            if not isinstance(payload, dict):
                raise AirTrafficUnavailable("invalid_payload")

            rows = payload.get("states")
            if rows is None:
                rows = []
            if not isinstance(rows, list):
                raise AirTrafficUnavailable("invalid_payload")

            self._breaker.record_success()
        finally:
            self._breaker.release_half_open()

        parsed: list[Aircraft] = []
        skipped = 0
        for row in rows:
            aircraft = _parse_row(row)
            if aircraft is None:
                skipped += 1
                continue
            parsed.append(aircraft)
        if skipped:
            logger.info("Skipped %d malformed OpenSky rows", skipped)

        return AircraftCollection(
            updated_at=_updated_at(payload),
            source="opensky",
            aircraft=_nearest_first(parsed, rounded),
        )

    async def _collect_adsblol(self, bbox: BBox) -> AircraftCollection:
        return await self._collect_community(
            bbox,
            base_url=self._adsblol_base_url,
            rows_key="ac",
            now_ms=True,
            source="adsblol",
            label="adsb.lol",
        )

    async def _collect_adsbfi(self, bbox: BBox) -> AircraftCollection:
        return await self._collect_community(
            bbox,
            base_url=self._adsbfi_base_url,
            rows_key="aircraft",
            now_ms=False,
            source="adsbfi",
            label="adsb.fi",
        )

    async def _collect_community(
        self,
        bbox: BBox,
        *,
        base_url: str,
        rows_key: str,
        now_ms: bool,
        source: Literal["adsblol", "adsbfi"],
        label: str,
    ) -> AircraftCollection:
        """Keyless ADS-B provider query, converted to the same Aircraft contract."""
        center_lon, center_lat = bbox.center
        half_lat_nm = (bbox.lat_span / 2.0) * 60.0
        half_lon_nm = (bbox.lon_span / 2.0) * 60.0 * math.cos(math.radians(center_lat))
        radius_nm = max(
            1,
            min(
                int(ADSB_LOL_MAX_RADIUS_NM),
                math.ceil(math.hypot(half_lat_nm, half_lon_nm)),
            ),
        )
        url = f"{base_url}/lat/{center_lat:.4f}/lon/{center_lon:.4f}/dist/{radius_nm}"
        try:
            try:
                response = await self._client.get(url)
            except httpx.TimeoutException as exc:
                logger.warning("%s request timed out: %s", label, exc)
                self._breaker.record_failure()
                raise AirTrafficUnavailable("timeout") from exc
            except httpx.HTTPError as exc:
                logger.warning("%s request failed: %s", label, exc)
                self._breaker.record_failure()
                raise AirTrafficUnavailable("network_error") from exc

            if response.status_code == 429:
                cooldown = parse_retry_after(response.headers, default_seconds=60.0) or 60.0
                self._breaker.trip_cooldown(cooldown)
                retry_after = max(1, math.ceil(cooldown))
                logger.warning(
                    "%s rate limit reached (429); cooling down for %ss", label, retry_after
                )
                raise AirTrafficUnavailable("rate_limited", retry_after=retry_after)
            if response.status_code >= 500:
                logger.warning("%s upstream error %s", label, response.status_code)
                self._breaker.record_failure()
                raise AirTrafficUnavailable("upstream_error")
            if response.status_code != 200:
                logger.warning("%s rejected the request with %s", label, response.status_code)
                raise AirTrafficUnavailable("rejected")

            try:
                payload = response.json()
            except ValueError as exc:
                raise AirTrafficUnavailable("invalid_payload") from exc
            if not isinstance(payload, dict):
                raise AirTrafficUnavailable("invalid_payload")
            rows = payload.get(rows_key)
            if rows is None:
                rows = []
            if not isinstance(rows, list):
                raise AirTrafficUnavailable("invalid_payload")

            self._breaker.record_success()
        finally:
            self._breaker.release_half_open()

        parsed: list[Aircraft] = []
        skipped = 0
        for row in rows:
            aircraft = _parse_adsblol_row(row)
            if aircraft is None:
                skipped += 1
                continue
            if not (
                bbox.min_lon <= aircraft.lon <= bbox.max_lon
                and bbox.min_lat <= aircraft.lat <= bbox.max_lat
            ):
                continue
            parsed.append(aircraft)
        if skipped:
            logger.info("Skipped %d malformed %s rows", skipped, label)

        updated_at = (
            _updated_at_ms(payload.get("now"))
            if now_ms
            else _updated_at_seconds(payload.get("now"))
        )
        return AircraftCollection(
            updated_at=updated_at,
            source=source,
            aircraft=_nearest_first(parsed, bbox),
        )


def get_air_traffic_service(request: Request) -> AirTrafficService:
    return request.app.state.air_traffic
