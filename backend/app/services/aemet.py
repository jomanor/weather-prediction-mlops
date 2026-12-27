"""AEMET OpenData client for the hourly municipal forecast.

Real two-step flow, as documented by AEMET:

1. ``GET {base}/prediccion/especifica/municipio/horaria/{ine_code}`` with the
   ``api_key`` header. The body is ``{"datos": "<url>", "metadatos": "<url>"}``
   (plus ``estado`` / ``descripcion``).
2. ``GET <datos url>`` — validated to be ``https://`` on ``*.aemet.es`` (or the
   configured base host) before fetching. The signed URL frequently answers 404
   or an empty body on the first attempt, so transient errors are retried with
   jittered exponential backoff. The payload is served as ``text/plain`` and
   encoded in ISO-8859-15, so it is decoded explicitly instead of trusting
   ``response.json()``.

Successful forecasts are cached in-process for ``aemet_cache_ttl_seconds``,
concurrent calls per city are single-flighted, and a circuit breaker prevents
sustained AEMET outages from stalling ``/benchmark``. Upstream errors are logged
with full context server-side and surfaced as sanitized strings (never leaking
raw URLs, API keys, or driver tracebacks).
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from datetime import time as dtime
from typing import Any
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import httpx
from fastapi import Request

from app.core.coerce import to_float, to_int
from app.core.config import Settings
from app.core.resilience import CircuitBreaker, parse_retry_after

logger = logging.getLogger(__name__)

#: Official 5-digit INE municipality codes for all 54 Spanish persistent stations
#: (all 50 provincial capitals + Ceuta + Melilla + legacy El Ejido & Paterna).
AEMET_INE_CODES: dict[str, str] = {
    "Madrid": "28079",
    "Barcelona": "08019",
    "Valencia": "46250",
    "Sevilla": "41091",
    "Zaragoza": "50297",
    "Malaga": "29067",
    "Murcia": "30030",
    "Palma": "07040",
    "Bilbao": "48020",
    "Alicante": "03014",
    "Granada": "18087",
    "Almería": "04013",
    "Paterna": "46190",
    "El Ejido": "04079",
    "Vitoria-Gasteiz": "01059",
    "Albacete": "02003",
    "Ávila": "05019",
    "Badajoz": "06015",
    "Burgos": "09059",
    "Cáceres": "10037",
    "Cádiz": "11012",
    "Castellón de la Plana": "12040",
    "Ciudad Real": "13034",
    "Córdoba": "14021",
    "A Coruña": "15030",
    "Cuenca": "16078",
    "Girona": "17079",
    "Guadalajara": "19130",
    "San Sebastián": "20069",
    "Huelva": "21041",
    "Huesca": "22125",
    "Jaén": "23050",
    "León": "24089",
    "Lleida": "25120",
    "Logroño": "26089",
    "Lugo": "27028",
    "Pamplona": "31201",
    "Ourense": "32054",
    "Oviedo": "33044",
    "Palencia": "34120",
    "Las Palmas de Gran Canaria": "35016",
    "Pontevedra": "36038",
    "Salamanca": "37274",
    "Santa Cruz de Tenerife": "38038",
    "Santander": "39075",
    "Segovia": "40194",
    "Soria": "42173",
    "Tarragona": "43148",
    "Teruel": "44216",
    "Toledo": "45168",
    "Valladolid": "47186",
    "Zamora": "49275",
    "Ceuta": "51001",
    "Melilla": "52001",
}

#: AEMET municipal forecasts are published in official Spanish local time.
AEMET_TZ = ZoneInfo("Europe/Madrid")

#: Transient status codes eligible for retry on step 1 (metadata) and step 2 (datos).
#: HTTP 429 is intentionally excluded: rate limits immediately trip the cooldown
#: circuit breaker using ``Retry-After`` without issuing additional retries.
_TRANSIENT_STEP1_STATUSES = frozenset({502, 503, 504})
_TRANSIENT_DATOS_STATUSES = frozenset({404, 500, 502, 503, 504})


class _SafeAemetError(RuntimeError):
    """Sanitized public error message (never contains URLs, tokens, or tracebacks)."""

    def __init__(self, public_message: str, *, transient: bool = True) -> None:
        super().__init__(public_message)
        self.public_message = public_message
        self.transient = transient


@dataclass(slots=True)
class AemetForecast:
    available: bool
    error: str | None = None
    issued_at: datetime | None = None
    temps: dict[datetime, float] = field(default_factory=dict)


def validate_datos_url(datos_url: Any, *, base_url: str) -> str:
    """Validate that an upstream-supplied ``datos`` URL targets HTTPS on AEMET.

    SSRF defense-in-depth: refuses non-HTTPS schemes, credentials in the URL,
    and hosts outside ``*.aemet.es`` (or the configured ``aemet_base_url`` host).
    """
    if not isinstance(datos_url, str) or not datos_url.strip():
        raise _SafeAemetError("response did not include a 'datos' URL", transient=False)
    parsed = urlparse(datos_url.strip())
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        raise _SafeAemetError("invalid datos URL", transient=False)
    if parsed.username or parsed.password:
        raise _SafeAemetError("invalid datos URL", transient=False)

    host = parsed.hostname.lower().rstrip(".")
    base_host = (urlparse(base_url).hostname or "").lower().rstrip(".")
    allowed = host == "aemet.es" or host.endswith(".aemet.es") or (base_host and host == base_host)
    if not allowed:
        raise _SafeAemetError("untrusted datos URL host", transient=False)
    return datos_url.strip()


def _parse_period_start(value: Any) -> int | None:
    """``"07"``, ``"07-13"`` or ``7`` -> 7."""
    if isinstance(value, str):
        head = value.strip().split("-")[0]
        return to_int(head)
    return to_int(value)


def _decode(response: httpx.Response) -> str:
    """AEMET serves ISO-8859-15 as text/plain; decode it explicitly."""
    raw = response.content
    for encoding in ("iso-8859-15", "utf-8"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("iso-8859-15", errors="replace")


def _hour_labels(block: dict[str, Any], count: int) -> list[int | None]:
    """Hour index for each value: ``hora`` / ``periodo`` metadata, else 0..23."""
    horas = block.get("hora")
    if isinstance(horas, list) and len(horas) == count:
        return [_parse_period_start(hour) for hour in horas]

    periodos = block.get("periodo")
    if isinstance(periodos, list) and len(periodos) == count:
        return [_parse_period_start(periodo) for periodo in periodos]

    return list(range(count))


def _extract_temperatures(block: Any) -> tuple[list[Any], list[int | None]]:
    """Accept both payload variants: ``{"dato": [...], "hora": [...]}`` and
    ``[{"periodo": 7, "value": "18"}, ...]``."""
    if isinstance(block, dict):
        values = block.get("dato")
        if not isinstance(values, list):
            return [], []
        return values, _hour_labels(block, len(values))

    if isinstance(block, list):
        values = [item.get("value") for item in block if isinstance(item, dict)]
        hours = [
            _parse_period_start(item.get("periodo")) for item in block if isinstance(item, dict)
        ]
        return values, hours

    return [], []


def _parse_local_timestamp(value: Any) -> datetime | None:
    """AEMET timestamps are local Spanish time without an offset."""
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=AEMET_TZ)
    return parsed.astimezone(timezone.utc)


def parse_forecast(payload: Any) -> tuple[datetime | None, dict[datetime, float]]:
    """Parse a ``datos`` payload into ``(issued_at, {utc_timestamp: C})``.

    Empty strings and non-numeric values are dropped, never coerced to zero.
    """
    if not isinstance(payload, list) or not payload:
        return None, {}

    first = payload[0]
    if not isinstance(first, dict):
        return None, {}

    issued_at = _parse_local_timestamp(first.get("elaborado"))

    temps: dict[datetime, float] = {}
    days = (first.get("prediccion") or {}).get("dia") or []
    for day in days:
        if not isinstance(day, dict):
            continue
        fecha = day.get("fecha")
        if not fecha:
            continue
        try:
            day_date = date.fromisoformat(str(fecha)[:10])
        except ValueError:
            continue

        values, hours = _extract_temperatures(day.get("temperatura"))
        for value, hour in zip(values, hours):
            if hour is None or not 0 <= hour <= 23:
                continue
            temperature = to_float(value)
            if temperature is None:
                continue
            local = datetime.combine(day_date, dtime(hour=hour), tzinfo=AEMET_TZ)
            temps[local.astimezone(timezone.utc)] = temperature

    return issued_at, temps


def _jittered_delay(base: float, attempt: int) -> float:
    if base <= 0:
        return 0.0
    return base * (2 ** (attempt - 1)) * random.uniform(0.75, 1.25)


class AemetService:
    def __init__(
        self,
        settings: Settings,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._api_key = settings.aemet_api_key
        self._base_url = settings.aemet_base_url.rstrip("/")
        self._retries = max(1, settings.aemet_retries)
        self._backoff = max(0.0, settings.aemet_backoff_seconds)
        self._cache_ttl = settings.aemet_cache_ttl_seconds
        self._cache: dict[str, tuple[float, AemetForecast]] = {}
        self._inflight: dict[str, asyncio.Task[AemetForecast]] = {}
        self._breaker = CircuitBreaker(failure_threshold=3, cooldown_seconds=60.0)
        connect_timeout = min(3.0, float(settings.aemet_timeout_seconds))
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(settings.aemet_timeout_seconds, connect=connect_timeout),
            limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
            transport=transport,
            headers={"Accept": "application/json"},
        )

    @property
    def configured(self) -> bool:
        return bool(self._api_key)

    def circuit_status(self) -> dict[str, Any]:
        return self._breaker.status()

    async def aclose(self) -> None:
        await self._client.aclose()

    def clear_cache(self) -> None:
        self._cache.clear()
        self._inflight.clear()
        self._breaker.reset()

    def has_code(self, city: str) -> bool:
        """Whether *city* has a known AEMET INE municipality code."""
        return city in AEMET_INE_CODES

    def get_cached_forecast(self, city: str) -> AemetForecast | None:
        """Return a fresh in-memory cached forecast for *city*, or ``None`` if cold."""
        cached = self._cache.get(city)
        if cached is not None and (time.monotonic() - cached[0]) < self._cache_ttl:
            return cached[1]
        return None

    async def forecast(self, city: str) -> AemetForecast:
        """Hourly forecast for *city* (cached, single-flighted). Never raises."""
        if not self._api_key:
            return AemetForecast(available=False, error="AEMET_API_KEY is not configured")

        code = AEMET_INE_CODES.get(city)
        if code is None:
            return AemetForecast(
                available=False, error=f"No AEMET municipality code known for city '{city}'"
            )

        cached = self._cache.get(city)
        if cached is not None and (time.monotonic() - cached[0]) < self._cache_ttl:
            return cached[1]

        task = self._inflight.get(city)
        if task is None:
            if not self._breaker.allow_request():
                return AemetForecast(
                    available=False,
                    error="AEMET temporarily unavailable (circuit open)",
                )
            task = asyncio.create_task(self._fetch_and_cache(city, code))
            self._inflight[city] = task

            def _cleanup(done: asyncio.Task[AemetForecast]) -> None:
                if self._inflight.get(city) is done:
                    self._inflight.pop(city, None)
                if done.cancelled():
                    self._breaker.release_half_open()

            task.add_done_callback(_cleanup)
        return await asyncio.shield(task)

    async def _fetch_and_cache(self, city: str, code: str) -> AemetForecast:
        try:
            forecast = await self._fetch(code)
            self._breaker.record_success()
            self._cache[city] = (time.monotonic(), forecast)
            return forecast
        except _SafeAemetError as exc:
            logger.warning("AEMET forecast failed for %s: %s", city, exc.public_message)
            if exc.transient:
                self._breaker.record_failure()
            return AemetForecast(
                available=False, error=f"AEMET request failed: {exc.public_message}"
            )
        except httpx.TimeoutException as exc:
            logger.warning("AEMET request timed out for %s: %s", city, exc)
            self._breaker.record_failure()
            return AemetForecast(available=False, error="AEMET request failed: upstream timeout")
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            logger.warning("AEMET HTTP %s for %s: %s", status, city, exc)
            if status == 429:
                delay = parse_retry_after(exc.response.headers, default_seconds=60.0) or 60.0
                self._breaker.trip_cooldown(delay)
            elif status >= 500:
                self._breaker.record_failure()
            return AemetForecast(available=False, error=f"AEMET request failed: HTTP {status}")
        except httpx.HTTPError as exc:
            logger.warning("AEMET network error for %s: %s", city, exc)
            self._breaker.record_failure()
            return AemetForecast(
                available=False, error="AEMET request failed: upstream network error"
            )
        except Exception as exc:  # noqa: BLE001 - never leak internal/URL details
            logger.warning("AEMET unexpected error for %s: %s", city, exc, exc_info=True)
            self._breaker.record_failure()
            return AemetForecast(
                available=False, error="AEMET request failed: unexpected upstream error"
            )
        finally:
            self._breaker.release_half_open()
            if self._inflight.get(city) is asyncio.current_task():
                self._inflight.pop(city, None)

    async def _fetch_metadata(self, code: str) -> dict[str, Any]:
        url = f"{self._base_url}/prediccion/especifica/municipio/horaria/{code}"
        response: httpx.Response | None = None
        for attempt in range(self._retries):
            if attempt:
                await asyncio.sleep(_jittered_delay(self._backoff, attempt))
            try:
                response = await self._client.get(url, headers={"api_key": self._api_key or ""})
            except httpx.HTTPError:
                if attempt + 1 >= self._retries:
                    raise
                continue
            if response.status_code in _TRANSIENT_STEP1_STATUSES and attempt + 1 < self._retries:
                continue
            break

        assert response is not None
        response.raise_for_status()
        try:
            metadata = response.json()
        except ValueError as exc:
            logger.warning("AEMET metadata invalid JSON for %s: %s", code, exc)
            raise _SafeAemetError("invalid metadata payload", transient=True) from exc
        if not isinstance(metadata, dict):
            raise _SafeAemetError("invalid metadata payload", transient=True)
        return metadata

    async def _fetch(self, code: str) -> AemetForecast:
        metadata = await self._fetch_metadata(code)
        estado = metadata.get("estado")
        if estado != 200:
            if estado == 429:
                self._breaker.trip_cooldown(60.0)
                raise _SafeAemetError("rate limited (HTTP 429)", transient=False)
            raise _SafeAemetError(f"estado={estado}", transient=estado in (500, 502, 503, 504))

        datos_url = validate_datos_url(metadata.get("datos"), base_url=self._base_url)
        payload = await self._fetch_datos(datos_url)
        issued_at, temps = parse_forecast(payload)
        if not temps:
            raise _SafeAemetError("payload contained no hourly temperatures", transient=False)

        return AemetForecast(available=True, issued_at=issued_at, temps=temps)

    async def _fetch_datos(self, url: str) -> Any:
        """The signed datos URL is flaky on first hit: retry transient failures with jitter."""
        last_error = "no attempt made"
        for attempt in range(self._retries):
            if attempt:
                await asyncio.sleep(_jittered_delay(self._backoff, attempt))
            try:
                response = await self._client.get(url, headers={"Accept": "text/plain"})
            except httpx.TimeoutException as exc:
                logger.debug("AEMET datos attempt %d timed out: %s", attempt + 1, exc)
                last_error = "timeout"
                continue
            except httpx.HTTPError as exc:
                logger.debug("AEMET datos attempt %d network error: %s", attempt + 1, exc)
                last_error = "network error"
                continue

            if response.status_code != 200:
                last_error = f"HTTP {response.status_code}"
                if response.status_code == 429:
                    delay = parse_retry_after(response.headers, default_seconds=60.0) or 60.0
                    self._breaker.trip_cooldown(delay)
                    raise _SafeAemetError("rate limited (HTTP 429)", transient=False)
                if response.status_code not in _TRANSIENT_DATOS_STATUSES:
                    raise _SafeAemetError(
                        f"datos returned HTTP {response.status_code}", transient=False
                    )
                continue
            if not response.content.strip():
                last_error = "empty body"
                continue
            try:
                return json.loads(_decode(response))
            except ValueError as exc:
                logger.debug("AEMET datos attempt %d invalid JSON: %s", attempt + 1, exc)
                last_error = "invalid JSON"

        raise _SafeAemetError(
            f"datos fetch failed after {self._retries} attempts ({last_error})",
            transient=True,
        )


def get_aemet_service(request: Request) -> AemetService:
    return request.app.state.aemet
