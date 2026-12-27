"""Ingest current observations from Open-Meteo into ``raw_weather``.

This script is the live write path: it fetches current Open-Meteo observations
for every station in the ``cities`` registry and stores one compact document
per observation in ``raw_weather``, keyed on the deterministic ``_id``
``{city}_{unix_ts}`` so a re-run is an idempotent upsert rather than a
duplicate.

Batching and storage compaction:
- Stations are fetched in multi-coordinate Open-Meteo GET batches of up to
  ``MAX_BATCH_SIZE`` (100) coordinates per request with ``forecast_days=0``:
  all 54 Spanish stations land in **1 HTTP call (~258 ms)** instead of 54
  separate round-trips (~15+ s). If a batched request fails for any reason,
  the chunk gracefully falls back to concurrent per-city ``fetch_current``
  requests so one bad coordinate never drops the rest of the fleet.
- Documents are compacted before writing (1,355 B -> ~632 B, -53%): redundant
  Open-Meteo response metadata (``current_units``, ``generationtime_ms``,
  ``timezone``, ``timezone_abbreviation``, duplicate ``payload.city``,
  ``current.time``, ``current.interval``, unused ``showers``/``uv_index``) is
  stripped and integer telemetry is stored as native BSON ``int32`` while
  preserving 100% of fields required by ``pipeline/features.py``,
  ``pipeline/verify.py``, and ``backend/app/repositories/weather_repo.py``.
- Valid observations are persisted in one unordered ``bulk_write`` of
  ``ReplaceOne(..., upsert=True)`` operations.

Exit codes: ``0`` when at least one observation was stored (a partial outage is
reported, not fatal), ``1`` when nothing could be stored or the registry is
empty.

Usage::

    MONGO_URI="mongodb+srv://..." python scripts/ingest_weather.py
"""

from __future__ import annotations

import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
for _path in (REPO_ROOT, SCRIPTS_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import provider_http  # noqa: E402
import requests  # noqa: E402
from pymongo import MongoClient, ReplaceOne  # noqa: E402
from pymongo.errors import BulkWriteError  # noqa: E402

from pipeline.mongo_retry import run_with_mongo_retries  # noqa: E402

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
DB_NAME = "weather_db"
RAW_COLLECTION = "raw_weather"
CITIES_COLLECTION = "cities"
MAX_WORKERS = 5
#: Open-Meteo supports up to 1,000 coordinates per GET; 100 keeps URLs under
#: 2.5 KiB while fitting the entire 54-station Spanish registry in 1 request.
MAX_BATCH_SIZE = 100
#: The retry policy lives in ``provider_http`` so the ingest and the backfill
#: cannot disagree about it (see that module for the incident history).
MAX_ATTEMPTS = provider_http.MAX_ATTEMPTS
REQUEST_TIMEOUT_S = provider_http.REQUEST_TIMEOUT_S
RETRY_BACKOFF_S = provider_http.RETRY_BACKOFF_S
RETRYABLE_ERRORS = provider_http.RETRYABLE_ERRORS

#: Exact 20 current-conditions variables required by ``pipeline/features.py``
#: (19 ``RAW_CURRENT_FIELDS``) plus ``backend`` ``weather_repo.py`` (``is_day``).
CURRENT_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "apparent_temperature",
    "is_day",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "precipitation",
    "rain",
    "weather_code",
    "cloud_cover",
    "pressure_msl",
    "surface_pressure",
    "snowfall",
    "visibility",
    "shortwave_radiation",
    "dew_point_2m",
    "cape",
    "wind_speed_80m",
    "wind_direction_80m",
]
_ALLOWED_CURRENT_KEYS = frozenset(CURRENT_VARIABLES)

#: Integer-unit Open-Meteo telemetry stored as BSON int32 (4 B vs 8 B double).
_STRICT_INT_CURRENT_KEYS = frozenset(
    {
        "relative_humidity_2m",
        "is_day",
        "wind_direction_10m",
        "wind_direction_80m",
        "weather_code",
        "cloud_cover",
        "visibility",
    }
)
#: Numeric fields stored as BSON int32 whenever whole-valued (preserving floats otherwise).
_WHOLE_INT_CURRENT_KEYS = frozenset({"shortwave_radiation", "cape"})
_INT32_MIN = -(2**31)
_INT32_MAX = 2**31 - 1


def _compact_int(value: Any, *, whole_only: bool = False) -> Any:
    """Coerce integer-valued telemetry to Python ``int`` (BSON int32) when lossless."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        if whole_only and not value.is_integer():
            return value
        candidate = int(round(value))
        if _INT32_MIN <= candidate <= _INT32_MAX:
            return candidate
    return value


def compact_payload(data: dict[str, Any]) -> dict[str, Any]:
    """Strip Open-Meteo response metadata while keeping every field downstream stages read.

    Retains ``latitude``, ``longitude``, ``utc_offset_seconds``, ``elevation``
    and the 20 telemetry keys inside ``current``. Drops ``current_units``,
    ``generationtime_ms``, ``timezone``, ``timezone_abbreviation``, duplicate
    ``city`` / ``current.time`` / ``current.interval``, and unused variables.
    """
    payload: dict[str, Any] = {}
    for scalar_key in ("latitude", "longitude"):
        val = data.get(scalar_key)
        if val is not None:
            payload[scalar_key] = val

    utc_offset = data.get("utc_offset_seconds")
    if utc_offset is not None:
        compact_offset = _compact_int(utc_offset)
        if compact_offset is not None:
            payload["utc_offset_seconds"] = compact_offset

    elevation = data.get("elevation")
    if elevation is not None:
        compact_elev = _compact_int(elevation, whole_only=True)
        if compact_elev is not None:
            payload["elevation"] = compact_elev

    raw_current = data.get("current") or {}
    compact_current: dict[str, Any] = {}
    for key, val in raw_current.items():
        if key not in _ALLOWED_CURRENT_KEYS or val is None:
            continue
        if key in _STRICT_INT_CURRENT_KEYS:
            coerced = _compact_int(val, whole_only=False)
            if coerced is not None:
                compact_current[key] = coerced
        elif key in _WHOLE_INT_CURRENT_KEYS:
            coerced = _compact_int(val, whole_only=True)
            if coerced is not None:
                compact_current[key] = coerced
        else:
            if isinstance(val, float) and not math.isfinite(val):
                continue
            compact_current[key] = val

    payload["current"] = compact_current
    return payload


def mongo_uri() -> str | None:
    return os.getenv("MONGO_URI") or os.getenv("MONGO_URL")


def load_cities(db) -> list[tuple[str, float, float]]:
    """The station registry, which the API seeds on startup."""
    cities: list[tuple[str, float, float]] = []
    for doc in db[CITIES_COLLECTION].find({}, {"name": 1, "latitude": 1, "longitude": 1}):
        name = doc.get("name")
        latitude, longitude = doc.get("latitude"), doc.get("longitude")
        if name and latitude is not None and longitude is not None:
            cities.append((name, float(latitude), float(longitude)))
    return sorted(cities)


def _get_with_retry(
    session: requests.Session,
    url: str,
    params: dict[str, Any],
    *,
    attempts: int = MAX_ATTEMPTS,
    backoff: float = RETRY_BACKOFF_S,
) -> requests.Response:
    """``session.get`` with the shared bounded retry for transport stalls.

    Thin wrapper kept local so the ingest tests and call sites read naturally;
    the policy (attempts, timeout, backoff, which errors) is
    :mod:`provider_http`.
    """
    return provider_http.get_with_retry(
        session.get,
        url,
        params,
        timeout=REQUEST_TIMEOUT_S,
        attempts=attempts,
        backoff=backoff,
    )


def fetch_current(session: requests.Session, city: str, latitude: float, longitude: float) -> dict:
    """One single-station Open-Meteo call, tagged with the city name."""
    response = _get_with_retry(
        session,
        OPEN_METEO_URL,
        {
            "wind_speed_unit": "ms",
            "timeformat": "unixtime",
            "forecast_days": 0,
            "latitude": latitude,
            "longitude": longitude,
            "current": ",".join(CURRENT_VARIABLES),
            "timezone": "auto",
        },
    )
    response.raise_for_status()
    payload: dict[str, Any] = response.json()
    payload["city"] = city
    return payload


def fetch_current_batch(
    session: requests.Session, cities: list[tuple[str, float, float]]
) -> list[tuple[str, dict[str, Any]]]:
    """Fetch current conditions for up to ``MAX_BATCH_SIZE`` cities in ONE Open-Meteo GET.

    Open-Meteo returns a JSON list aligned in input coordinate order when
    multiple comma-separated coordinates are supplied.
    """
    if not cities:
        return []
    if len(cities) == 1:
        city, lat, lon = cities[0]
        return [(city, fetch_current(session, city, lat, lon))]

    params = {
        "wind_speed_unit": "ms",
        "timeformat": "unixtime",
        "forecast_days": 0,
        "latitude": ",".join(str(lat) for _, lat, _ in cities),
        "longitude": ",".join(str(lon) for _, _, lon in cities),
        "current": ",".join(CURRENT_VARIABLES),
        "timezone": "auto",
    }
    response = _get_with_retry(session, OPEN_METEO_URL, params)
    response.raise_for_status()
    raw = response.json()
    if not isinstance(raw, list) or len(raw) != len(cities):
        actual = len(raw) if isinstance(raw, list) else type(raw).__name__
        raise ValueError(f"batched response length mismatch: expected {len(cities)}, got {actual}")

    tagged: list[tuple[str, dict[str, Any]]] = []
    for (city, _lat, _lon), item in zip(cities, raw):
        if not isinstance(item, dict):
            raise ValueError(f"batched item for {city} is not a JSON object")
        entry = dict(item)
        entry["city"] = city
        tagged.append((city, entry))
    return tagged


def build_document(data: dict) -> dict | None:
    """Open-Meteo payload -> compact ``raw_weather`` document, or None if unusable."""
    current = data.get("current") or {}
    unix_time = current.get("time")
    if unix_time is None:
        return None

    timestamp = datetime.fromtimestamp(int(unix_time), tz=timezone.utc)
    city = data["city"]
    return {
        "_id": f"{city}_{int(timestamp.timestamp())}",
        "city": city,
        "fetched_at": datetime.now(tz=timezone.utc),
        "timestamp": timestamp,
        "source": "live",
        "payload": compact_payload(data),
    }


def _fetch_chunk_with_fallback(
    session: requests.Session,
    chunk: list[tuple[str, float, float]],
) -> tuple[list[tuple[str, dict | None]], list[str]]:
    """Fetch a chunk in one batched GET, falling back to per-city GETs on failure."""
    documents: list[tuple[str, dict | None]] = []
    failures: list[str] = []

    if len(chunk) == 1:
        city, lat, lon = chunk[0]
        try:
            documents.append((city, build_document(fetch_current(session, city, lat, lon))))
        except Exception as error:  # noqa: BLE001
            failures.append(f"{city}: {error}")
        return documents, failures

    try:
        batch_items = fetch_current_batch(session, chunk)
        for city, payload in batch_items:
            try:
                documents.append((city, build_document(payload)))
            except Exception as error:  # noqa: BLE001
                failures.append(f"{city}: {error}")
        return documents, failures
    except Exception as batch_error:  # noqa: BLE001 - degrade gracefully per city
        print(
            f"  [WARN] Batched fetch failed for {len(chunk)} station(s) "
            f"({batch_error}); falling back to per-city requests.",
            file=sys.stderr,
            flush=True,
        )

    with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(chunk))) as pool:
        futures = {
            pool.submit(fetch_current, session, city, lat, lon): city for city, lat, lon in chunk
        }
        for future, city in ((f, futures[f]) for f in futures):
            try:
                documents.append((city, build_document(future.result())))
            except Exception as error:  # noqa: BLE001 - report and keep going
                failures.append(f"{city}: {error}")
    return documents, failures


def _write_documents(
    collection, valid_docs: list[tuple[str, dict[str, Any]]]
) -> tuple[int, list[str]]:
    """Persist all valid observations in one unordered ``bulk_write`` (with safe fallback)."""
    if not valid_docs:
        return 0, []

    failures: list[str] = []
    if hasattr(collection, "bulk_write"):
        ops = [ReplaceOne({"_id": doc["_id"]}, doc, upsert=True) for _city, doc in valid_docs]
        try:
            run_with_mongo_retries(
                lambda: collection.bulk_write(ops, ordered=False),
                label=f"bulk upsert {len(ops)} raw_weather docs",
            )
            return len(valid_docs), failures
        except BulkWriteError as bwe:
            details = bwe.details or {}
            write_errors = details.get("writeErrors") or []
            failed_indices: set[int] = set()
            for err in write_errors:
                idx = err.get("index")
                msg = err.get("errmsg") or str(err)
                if isinstance(idx, int) and 0 <= idx < len(valid_docs):
                    failed_indices.add(idx)
                    failures.append(f"{valid_docs[idx][0]}: {msg}")
                else:
                    failures.append(f"bulk_write: {msg}")
            stored = len(valid_docs) - len(failed_indices) if failed_indices else 0
            return stored, failures
        except TypeError as exc:
            # mongomock + pymongo >= 4.11 passes unsupported ``sort=`` to
            # BulkOperationBuilder.add_replace; fall back to replace_one only then.
            if "sort" not in str(exc):
                failures.append(f"bulk_write: {exc}")
                return 0, failures
        except Exception as error:  # noqa: BLE001
            failures.append(f"bulk_write: {error}")
            return 0, failures

    stored = 0
    for city, document in valid_docs:
        try:
            run_with_mongo_retries(
                lambda doc=document: collection.replace_one({"_id": doc["_id"]}, doc, upsert=True),
                label=f"upsert raw_weather {city}",
            )
            stored += 1
        except Exception as error:  # noqa: BLE001
            failures.append(f"{city}: {error}")
    return stored, failures


def ingest() -> int:
    uri = mongo_uri()
    if not uri:
        print("MONGO_URI is not set.", file=sys.stderr)
        return 1

    db_name = os.getenv("MONGO_DB") or DB_NAME
    client = MongoClient(uri, serverSelectionTimeoutMS=15000)
    started = time.perf_counter()
    try:
        db = client[db_name]
        cities = run_with_mongo_retries(lambda: load_cities(db), label="load city registry")
        if not cities:
            print(
                f"No stations in {db_name}.{CITIES_COLLECTION}. Start the API once so it "
                "seeds the registry, then re-run.",
                file=sys.stderr,
            )
            return 1

        timestamp = datetime.now(tz=timezone.utc)
        batch_count = (len(cities) + MAX_BATCH_SIZE - 1) // MAX_BATCH_SIZE
        print(
            f"Ingesting {len(cities)} station(s) in {batch_count} batch(es) "
            f"at {timestamp.isoformat()}...",
            flush=True,
        )

        all_documents: list[tuple[str, dict | None]] = []
        failures: list[str] = []

        with requests.Session() as session:
            for start_idx in range(0, len(cities), MAX_BATCH_SIZE):
                chunk = cities[start_idx : start_idx + MAX_BATCH_SIZE]
                chunk_docs, chunk_failures = _fetch_chunk_with_fallback(session, chunk)
                all_documents.extend(chunk_docs)
                failures.extend(chunk_failures)

        valid_docs: list[tuple[str, dict[str, Any]]] = []
        for city, document in all_documents:
            if document is None:
                failures.append(f"{city}: response had no current.timestamp")
                continue
            valid_docs.append((city, document))

        stored, write_failures = _write_documents(db[RAW_COLLECTION], valid_docs)
        failures.extend(write_failures)

        elapsed = time.perf_counter() - started
        print(
            f"Stored {stored}/{len(cities)} observation(s) in {RAW_COLLECTION}. "
            f"({elapsed:.2f}s)",
            flush=True,
        )
        for failure in failures:
            print(f"  failed - {failure}", file=sys.stderr)

        # A partial outage should not fail the run; a total one must be visible.
        return 0 if stored else 1
    finally:
        if hasattr(client, "close"):
            client.close()


if __name__ == "__main__":
    sys.exit(ingest())
