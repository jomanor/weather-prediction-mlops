"""
backfill_historical_data.py
============================
Standalone script that backfills historical weather data from the
Open-Meteo Historical API directly into MongoDB (raw_weather collection),
independently of the live ingest cron.

Usage
-----
    python scripts/backfill_historical_data.py [--start YYYY-MM-DD] [--end YYYY-MM-DD]
    python scripts/backfill_historical_data.py --days 90 --recent 5
    python scripts/backfill_historical_data.py --days 35 --recent 5 --city Murcia
    python scripts/backfill_historical_data.py --days 90 --dry-run

Options
-------
    --city   : only backfill the named station(s). Repeatable and/or
               comma-separated (``--city Murcia --city Madrid`` or
               ``--city Murcia,Madrid``). Default: every city in the
               registry. Names are matched case- and accent-insensitively;
               an unknown name aborts the run instead of silently doing
               nothing.
    --days   : backfill the last N days (overrides --start); the range the app
               queries is only the last few days, so 90 keeps the free tier far
               below its 512 MB limit while still giving training a long series.
    --recent : additionally fill the last N days from the forecast API. The
               archive (ERA5) lags real time by a few days, so without this the
               most recent days — the ones the UI charts — stay missing.
    --dry-run: validate the requested range, resolve the station set and print
               the plan (plus the document/chunk counts), then exit without
               calling Open-Meteo and without writing to MongoDB. Works with
               MongoDB unreachable: the seed stations from ``app.core.cities``
               are used instead.
    --best-effort: an API failure for one city/chunk (the archive and the
               forecast API are documented to lag and to hiccup) becomes a
               ``::warning`` instead of a non-zero exit. Write failures and
               accounting mismatches still fail. Used by the ml-pipeline
               top-up step, where a missing hour must not block the feature
               rebuild or inference.

Defaults
--------
    --start : last 90 days (``DEFAULT_DAYS``, ``today - 90 days``); the range is
              capped at ``MAX_RANGE_DAYS`` = 180 days, the ``raw_weather`` TTL.
    --end   : yesterday (the Historical API does not serve today)

Cities
------
    Read from the ``cities`` registry when present so the station set matches
    the deployed app; otherwise the seed tuple (``DEFAULT_CITIES`` in
    ``app/core/cities.py``, the same 14 stations the API seeds) is used.

Idempotency
-----------
    Every hourly document is written with an ``$setOnInsert`` upsert keyed on
    ``_id`` (``"{city}_{unix_ts}"``), so an existing document is never
    overwritten and a re-run simply skips it: duplicate keys (code 11000) are
    counted as ``skipped`` and do not abort the run. Any *other* bulk write
    error raises and aborts the run, so a genuine write failure can never be
    mistaken for "already existed". ``main`` exits non-zero when a chunk fails,
    when the per-chunk accounting does not add up, or when nothing at all was
    written — unless ``--best-effort`` explicitly downgrades an API failure.

Environment
-----------
    MONGO_URL  mongodb connection string (same as the rest of the stack)
"""

import argparse
import math
import os
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import provider_http
import requests
from pymongo import MongoClient, UpdateOne
from pymongo.errors import BulkWriteError, PyMongoError

# ``app.core.cities`` lives in the backend; it is pure stdlib, so importing it
# here cannot drag FastAPI/motor into the script.
BACKEND_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "backend")
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from app.core.cities import DEFAULT_CITIES  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

#: ``raw_weather`` is TTL-capped at 180 days, so backfilling more would be
#: immediately expired data.
MAX_RANGE_DAYS = 180
#: Default backfill window: the last 90 days.
DEFAULT_DAYS = 90
#: MongoDB duplicate-key error code — the only code treated as "already there".
DUPLICATE_KEY_ERROR = 11000
#: Short timeout so ``--dry-run`` never hangs on an unreachable MongoDB.
DRY_RUN_TIMEOUT_MS = 750

OPEN_METEO_HISTORICAL_URL = "https://archive-api.open-meteo.com/v1/archive"
#: Serves the most recent days, which the archive API does not cover yet.
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
REQUEST_DELAY_SECONDS = 0.5  # Be polite to the free API
#: Concurrent fetches per round. Open-Meteo's free tier allows orders of
#: magnitude more calls than this pipeline makes; the point is to overlap the
#: stalled ones, not to hammer the API.
BACKFILL_WORKERS = 5
#: Give up on the provider after this many consecutive fetch failures. A mass
#: stall (GitHub's egress vs Open-Meteo) used to burn 30 minutes of a pipeline
#: run on retries; the step is a density top-up, so it reports and stops.
MAX_CONSECUTIVE_FETCH_FAILURES = 5
BATCH_UPSERT_SIZE = 100  # MongoDB upsert batch size

#: {name: (lat, lon)} for the seed stations, used only when the registry is
#: empty or unreachable — the ``cities`` collection is the runtime source.
FALLBACK_CITIES: dict[str, tuple[float, float]] = {
    name: (latitude, longitude) for name, latitude, longitude, _country in DEFAULT_CITIES
}

# Hourly variables requested from the historical archive
HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "precipitation",
    "rain",
    "snowfall",
    "weather_code",
    "pressure_msl",
    "surface_pressure",
    "cloud_cover",
    "visibility",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "shortwave_radiation",
    "cape",
    "wind_speed_80m",
    "wind_direction_80m",
    "apparent_temperature",
]

# Pressure-level variables (upper-air)
PRESSURE_LEVEL_VARIABLES = [
    "geopotential_height",
    "temperature",
    "relative_humidity",
    "u_component_of_wind",
    "v_component_of_wind",
    "vertical_velocity",
]

PRESSURE_LEVELS = [200, 500, 700, 850, 925, 1000]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def fetch_historical_chunk(
    city: str, lat: float, lon: float, start: date, end: date
) -> dict | None:
    """
    Fetch one city's historical data for [start, end] from Open-Meteo.
    Returns the parsed JSON or None on error.
    """
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": ",".join(HOURLY_VARIABLES),
        "pressure_level": ",".join(str(p) for p in PRESSURE_LEVELS),
        "hourly_pressure_level": ",".join(PRESSURE_LEVEL_VARIABLES),
        "wind_speed_unit": "ms",
        "timeformat": "unixtime",
        "timezone": "auto",
    }

    try:
        # One retry on a transport stall: on 2026-12-12 seven of these timed out
        # at 60 s each and cost the pipeline run 7 minutes before --best-effort
        # swallowed them (see scripts/provider_http.py).
        resp = provider_http.get_with_retry(
            requests.get,
            OPEN_METEO_HISTORICAL_URL,
            params,
            timeout=provider_http.HISTORICAL_TIMEOUT_S,
        )
        if resp.status_code == 200:
            data = resp.json()
            data["city"] = city
            return data
        else:
            print(
                f"  [WARN] HTTP {resp.status_code} for {city} ({start} – {end}): {resp.text[:200]}"
            )
    except Exception as exc:
        print(f"  [ERROR] Request failed for {city}: {exc}")

    return None


def fetch_recent_chunk(city: str, lat: float, lon: float, past_days: int) -> dict | None:
    """
    Fetch the most recent *past_days* of hourly data from the forecast API,
    which extends closer to real time than the archive. Returns the parsed
    JSON (same ``hourly`` shape) or None on error.
    """
    params = {
        "latitude": lat,
        "longitude": lon,
        "past_days": past_days,
        "forecast_days": 1,
        "hourly": ",".join(HOURLY_VARIABLES),
        "wind_speed_unit": "ms",
        "timeformat": "unixtime",
        "timezone": "auto",
    }

    try:
        resp = provider_http.get_with_retry(requests.get, OPEN_METEO_FORECAST_URL, params)
        if resp.status_code == 200:
            data = resp.json()
            data["city"] = city
            return data
        print(
            f"  [WARN] HTTP {resp.status_code} for {city} (recent {past_days}d): {resp.text[:200]}"
        )
    except Exception as exc:
        print(f"  [ERROR] Recent request failed for {city}: {exc}")

    return None


def _fetch_all(tasks, fetch):
    """Run ``fetch(*task)`` for every task, concurrently, preserving task order.

    The fetchers never raise (they return ``None`` and print), so one failing
    request cannot cancel its neighbours; the caller keeps the serial
    accounting and the abort semantics.
    """
    if not tasks:
        return []
    with ThreadPoolExecutor(max_workers=min(BACKFILL_WORKERS, len(tasks))) as pool:
        futures = [pool.submit(fetch, *task) for task in tasks]
        return [future.result() for future in futures]


def _normalise_city_name(name: str) -> str:
    """Fold case and strip accents so ``Almeria`` matches ``Almería``."""
    decomposed = unicodedata.normalize("NFKD", name.strip().casefold())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def parse_city_filter(values: list[str] | None) -> list[str]:
    """Normalise ``--city`` values (repeatable and/or comma-separated).

    Returns a de-duplicated list of names, preserving the order given.
    ``None``/``[]`` means "no filter" and yields an empty list.
    """
    if not values:
        return []
    names: list[str] = []
    for raw in values:
        for part in str(raw).split(","):
            name = part.strip()
            if name and name not in names:
                names.append(name)
    return names


def select_cities(
    cities: dict[str, tuple[float, float]], wanted: list[str]
) -> dict[str, tuple[float, float]]:
    """Restrict the registry to *wanted*.

    An empty *wanted* returns the registry unchanged. Unknown names raise
    ``KeyError`` so a typo fails loudly instead of writing nothing.
    """
    if not wanted:
        return dict(cities)

    lookup = {_normalise_city_name(name): name for name in cities}
    selected: dict[str, tuple[float, float]] = {}
    unknown: list[str] = []
    for name in wanted:
        resolved = name if name in cities else lookup.get(_normalise_city_name(name))
        if resolved is None:
            unknown.append(name)
            continue
        selected[resolved] = cities[resolved]

    if unknown:
        raise KeyError(f"unknown city/cities: {', '.join(unknown)}")
    return selected


def load_cities(db) -> dict[str, tuple[float, float]]:
    """The station registry the API seeds, as {name: (lat, lon)}."""
    cities: dict[str, tuple[float, float]] = {}
    for doc in db["cities"].find({}, {"name": 1, "latitude": 1, "longitude": 1}):
        name, lat, lon = doc.get("name"), doc.get("latitude"), doc.get("longitude")
        if name and lat is not None and lon is not None:
            cities[name] = (float(lat), float(lon))
    return cities


def _positive_int(value: str) -> int:
    """argparse ``type`` for counters that would otherwise divide by zero."""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {number}")
    return number


def upsert_documents(collection, docs: list[dict]) -> tuple[int, int]:
    """Upsert *docs* in fixed-size batches. Returns (inserted, skipped).

    Propagates :class:`RuntimeError` raised by :func:`upsert_batch` for any
    non-duplicate write error: a broken write must abort the run.
    """
    inserted = 0
    skipped = 0
    for i in range(0, len(docs), BATCH_UPSERT_SIZE):
        ins, skp = upsert_batch(collection, docs[i : i + BATCH_UPSERT_SIZE])
        inserted += ins
        skipped += skp
    return inserted, skipped


#: Cache of resolved IANA zones (and of the names that do *not* resolve), so a
#: multi-year chunk does not build tens of thousands of ``ZoneInfo`` objects.
_ZONE_CACHE: dict[str, ZoneInfo | None] = {}


def _zone_for(tz_name: object) -> ZoneInfo | None:
    """Resolve an IANA timezone name to a cached :class:`ZoneInfo`, else None."""
    if not isinstance(tz_name, str) or not tz_name:
        return None
    if tz_name in _ZONE_CACHE:
        return _ZONE_CACHE[tz_name]
    try:
        zone: ZoneInfo | None = ZoneInfo(tz_name)
    except Exception:  # unknown name / missing tzdata / bogus value — never raise
        zone = None
    _ZONE_CACHE[tz_name] = zone
    return zone


def _utc_offset_seconds(unix_ts: int, tz_name: object, fallback: object) -> object:
    """UTC offset (seconds) of *tz_name* at the instant *unix_ts*.

    DST-aware and computed per document, because one multi-month Open-Meteo
    response spans both sides of a DST change and its single top-level
    ``utc_offset_seconds`` is only valid for the hour it was sampled at.
    Falls back to *fallback* (the payload's own offset, possibly ``None``) when
    the timezone is unknown/missing or tzdata is unavailable. Never raises.
    """
    zone = _zone_for(tz_name)
    if zone is None:
        return fallback
    try:
        offset = datetime.fromtimestamp(int(unix_ts), tz=zone).utcoffset()
    except (OverflowError, OSError, ValueError):
        return fallback
    if offset is None:
        return fallback
    return int(offset.total_seconds())


def build_documents(city: str, payload: dict) -> list[dict]:
    """
    Expand an Open-Meteo historical response into one document per hour.
    Each document mirrors the same shape used by the live ingest script so that
    batch_processing.py can read from a single collection.

    ``payload.utc_offset_seconds`` is recomputed *per document* from the
    payload's IANA ``timezone`` and that document's own UTC timestamp, so hours
    on either side of a DST change carry the offset that was actually in force.
    """
    hourly = payload.get("hourly", {})
    times = hourly.get("time", [])

    if not times:
        return []

    tz_name = payload.get("timezone")
    fallback_offset = payload.get("utc_offset_seconds")

    docs = []
    for i, unix_ts in enumerate(times):
        # Build a dict with all hourly scalar fields at this index
        hourly_point = {}
        for var, values in hourly.items():
            if var == "time":
                continue
            if isinstance(values, list) and i < len(values):
                hourly_point[var] = values[i]

        timestamp_dt = datetime.fromtimestamp(int(unix_ts), tz=timezone.utc)
        doc_id = f"{city}_{int(unix_ts)}"

        doc = {
            "_id": doc_id,
            "city": city,
            "timestamp": timestamp_dt,
            "fetched_at": datetime.now(tz=timezone.utc),
            "source": "historical_backfill",
            "payload": {
                "city": city,
                "latitude": payload.get("latitude"),
                "longitude": payload.get("longitude"),
                "utc_offset_seconds": _utc_offset_seconds(unix_ts, tz_name, fallback_offset),
                "timezone": payload.get("timezone"),
                # Store the per-hour snapshot under "current" so that
                # downstream code can treat it the same way as live data.
                "current": {
                    "time": unix_ts,
                    **hourly_point,
                },
                # Keep a reference to the pressure-level payload for the
                # upper-air features without duplicating the full timeseries.
                "hourly_meta": {k: v for k, v in payload.items() if k not in ("hourly", "city")},
            },
        }
        docs.append(doc)

    return docs


def upsert_batch(collection, docs: list[dict]) -> tuple[int, int]:
    """Bulk-upsert *docs* by ``_id``. Returns (inserted, skipped).

    ``$setOnInsert`` keyed on ``_id`` means re-running never duplicates and
    never overwrites. Duplicate-key errors (11000) are the only write errors
    treated as "already existed"; any other error raises ``RuntimeError`` so a
    real write failure cannot be silently reported as a skip.
    """
    if not docs:
        return 0, 0

    ops = [UpdateOne({"_id": d["_id"]}, {"$setOnInsert": d}, upsert=True) for d in docs]

    try:
        result = collection.bulk_write(ops, ordered=False)
    except BulkWriteError as bwe:
        details = bwe.details or {}
        write_errors = details.get("writeErrors") or []
        codes = [err.get("code") for err in write_errors]
        if write_errors and all(code == DUPLICATE_KEY_ERROR for code in codes):
            # Every rejected document was already present: a plain skip.
            inserted = details.get("nUpserted", 0)
            return inserted, len(docs) - inserted

        unique_codes = sorted({code for code in codes if code is not None})
        first_message = write_errors[0].get("errmsg") if write_errors else str(bwe)
        raise RuntimeError(
            f"bulk upsert failed with non-duplicate write error(s) for {len(docs)} "
            f"document(s): codes={unique_codes or 'unknown'}; "
            f"first error: {first_message}"
        ) from bwe

    inserted = result.upserted_count
    return inserted, len(docs) - inserted


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args():
    today = date.today()
    default_start = today - timedelta(days=DEFAULT_DAYS)
    yesterday = today - timedelta(days=1)

    parser = argparse.ArgumentParser(description="Backfill historical weather data")
    parser.add_argument(
        "--start",
        default=default_start.isoformat(),
        help=f"Start date YYYY-MM-DD (default: {DEFAULT_DAYS} days ago)",
    )
    parser.add_argument(
        "--end",
        default=yesterday.isoformat(),
        help="End date YYYY-MM-DD (default: yesterday)",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=None,
        help=f"Backfill the last N days (overrides --start; max {MAX_RANGE_DAYS})",
    )
    parser.add_argument(
        "--recent",
        type=int,
        default=0,
        help="Also fill the last N days from the forecast API (default: 0)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Validate the range and print the plan without calling Open-Meteo "
            "and without writing to MongoDB"
        ),
    )
    parser.add_argument(
        "--best-effort",
        action="store_true",
        help=(
            "Downgrade an Open-Meteo failure (one city/chunk) to a warning; "
            "write failures still make the run fail"
        ),
    )
    parser.add_argument(
        "--city",
        action="append",
        default=None,
        metavar="NAME",
        help=(
            "Only backfill this station. Repeatable and/or comma-separated; "
            "default is every city in the registry"
        ),
    )
    parser.add_argument(
        "--chunk-days",
        type=_positive_int,
        default=180,
        help="Days per API request chunk (default: 180)",
    )
    default_mongo = os.getenv("MONGO_URI") or os.getenv(
        "MONGO_URL", "mongodb://admin:weatherpass123@localhost:27017/weather_db?authSource=admin"
    )
    if "@mongodb:27017" in default_mongo and not os.path.exists("/.dockerenv"):
        default_mongo = default_mongo.replace("@mongodb:27017", "@localhost:27017")

    parser.add_argument(
        "--mongo-url",
        default=default_mongo,
        help="MongoDB connection string (or set MONGO_URI env var)",
    )
    args = parser.parse_args()
    if args.days is not None:
        args.start = (today - timedelta(days=args.days)).isoformat()
    return args


def resolve_range(args) -> tuple[date, date]:
    """Parse and validate ``--start``/``--end``.

    Runs before any ``MongoClient`` is constructed, so a bad range fails fast and
    offline. Exits with status 1 on an invalid or over-long range.
    """
    start_date = date.fromisoformat(args.start)
    end_date = date.fromisoformat(args.end)

    if start_date > end_date:
        print(f"[ERROR] start ({start_date}) must be before end ({end_date})")
        sys.exit(1)

    span_days = (end_date - start_date).days + 1
    if span_days > MAX_RANGE_DAYS:
        print(
            f"[ERROR] range {start_date} → {end_date} spans {span_days} days, "
            f"over MAX_RANGE_DAYS={MAX_RANGE_DAYS} (the raw_weather TTL). "
            f"Narrow it with --days/--start/--end."
        )
        sys.exit(1)

    return start_date, end_date


def print_plan(args, start_date: date, end_date: date, cities, registry, wanted) -> None:
    """The human-readable plan header shared by a real run and ``--dry-run``."""
    print(f"Backfill range : {start_date} → {end_date}")
    print(f"Recent fill    : {args.recent} day(s) from the forecast API")
    if wanted:
        print(f"Cities         : {len(cities)} of {len(registry)} (filtered: {', '.join(cities)})")
    else:
        print(f"Cities         : {len(cities)}")
    print(f"Chunk size     : {args.chunk_days} days")
    print(f"MongoDB        : {args.mongo_url.split('@')[-1]}")  # hide credentials


def dry_run(args, start_date: date, end_date: date) -> None:
    """Print what a real run would do and exit 0 — no API call, no write.

    The station set is resolved best-effort: an unreachable MongoDB falls back to
    the seed ``FALLBACK_CITIES`` instead of aborting, so the flag works offline.
    """
    registry = dict(FALLBACK_CITIES)
    try:
        with MongoClient(args.mongo_url, serverSelectionTimeoutMS=DRY_RUN_TIMEOUT_MS) as client:
            registry = load_cities(client["weather_db"]) or dict(FALLBACK_CITIES)
    except PyMongoError as exc:
        print(f"[WARN] MongoDB unreachable ({exc.__class__.__name__}); using the seed list")

    wanted = parse_city_filter(args.city)
    try:
        cities = select_cities(registry, wanted)
    except KeyError as exc:
        print(f"[ERROR] {exc.args[0] if exc.args else exc}")
        print(f"        known cities: {', '.join(sorted(registry))}")
        sys.exit(1)

    range_days = (end_date - start_date).days + 1
    docs_per_city = range_days * 24
    chunks_per_city = math.ceil(range_days / args.chunk_days)

    print_plan(args, start_date, end_date, cities, registry, wanted)
    print(f"Range length   : {range_days} day(s)")
    print(f"Docs per city  : {docs_per_city} hourly documents ({range_days} days × 24 h)")
    print(
        f"API chunks     : {chunks_per_city} per city, "
        f"{chunks_per_city * len(cities)} total ({args.chunk_days}-day chunks)"
    )
    print(f"Planned writes : {docs_per_city * len(cities)} hourly documents (estimate)")
    print()
    print("[DRY RUN] range validated — no Open-Meteo request, no MongoDB write.")


def main():
    args = parse_args()

    if not args.mongo_url:
        print("[ERROR] MONGO_URI is not set. Pass --mongo-url or export the env var.")
        sys.exit(1)

    # Validate before touching MongoDB so an offline/ill-formed run fails fast.
    start_date, end_date = resolve_range(args)

    if args.dry_run:
        dry_run(args, start_date, end_date)
        sys.exit(0)

    client = MongoClient(args.mongo_url)
    db = client["weather_db"]
    collection = db["raw_weather"]

    # Match the deployed station registry when it exists; fall back to the seed
    # list on a brand-new database the API has not seeded yet.
    registry = load_cities(db) or dict(FALLBACK_CITIES)

    # Optional single-station repair: no filter means the whole registry.
    wanted = parse_city_filter(args.city)
    try:
        cities = select_cities(registry, wanted)
    except KeyError as exc:
        print(f"[ERROR] {exc.args[0] if exc.args else exc}")
        print(f"        known cities: {', '.join(sorted(registry))}")
        client.close()
        sys.exit(1)

    print_plan(args, start_date, end_date, cities, registry, wanted)
    print()

    # Create the compound index the reads and the per-hour lookups use.
    collection.create_index([("city", 1), ("timestamp", -1)], background=True)

    total_inserted = 0
    total_skipped = 0
    api_failures = 0  # the API did not serve a chunk/city
    write_failures = 0  # our writes are suspect: never downgraded
    aborted = False
    consecutive_failures = 0

    # Fetch in bounded parallel rounds: the CI step used to spend 7m36s on 28
    # requests because GitHub's egress stalls a handful of them at the full
    # timeout, serially. A round is the r-th chunk of every city, so per-city
    # ordering (which the accounting and the abort semantics rely on) is kept,
    # memory stays bounded to one round of payloads, and one stalled request
    # no longer blocks the other thirteen.
    chunks_per_city = math.ceil((end_date - start_date).days + 1) / args.chunk_days
    rounds = max(1, math.ceil(chunks_per_city))

    for index in range(rounds):
        tasks = []
        for city, (lat, lon) in cities.items():
            chunk_start = start_date + timedelta(days=index * args.chunk_days)
            if chunk_start > end_date:
                continue
            chunk_end = min(chunk_start + timedelta(days=args.chunk_days - 1), end_date)
            tasks.append((city, lat, lon, chunk_start, chunk_end))

        if not tasks:
            continue

        print(f"── Historical chunk {index + 1}/{rounds}: {len(tasks)} station(s)")
        payloads = _fetch_all(tasks, fetch_historical_chunk)

        for (city, _lat, _lon, chunk_start, chunk_end), payload in zip(tasks, payloads):
            print(f"   {city} {chunk_start} → {chunk_end} … ", end="", flush=True)

            if payload is None:
                print("FAILED — skipping chunk")
                api_failures += 1
                consecutive_failures += 1
                continue
            consecutive_failures = 0

            docs = build_documents(city, payload)
            print(f"{len(docs)} hourly records … ", end="", flush=True)

            if not docs:
                # A 200 with no hourly rows is a missing chunk, not a success:
                # nothing about this range was written.
                print("EMPTY — no hourly rows in the response")
                api_failures += 1
                continue

            try:
                city_inserted, city_skipped = upsert_documents(collection, docs)
            except RuntimeError as exc:
                print(f"\n   [ERROR] write failed for {city} {chunk_start} → {chunk_end}: {exc}")
                print(f"::error title=Backfill write failure::{city}: {exc}")
                write_failures += 1
                aborted = True
                break

            print(f"inserted={city_inserted}, skipped(already existed)={city_skipped}")
            total_inserted += city_inserted
            total_skipped += city_skipped
            if city_inserted + city_skipped != len(docs):
                write_failures += 1
                print(
                    f"   [ERROR] accounting mismatch for {city} {chunk_start} → "
                    f"{chunk_end}: inserted({city_inserted}) + skipped({city_skipped}) "
                    f"!= fetched({len(docs)})"
                )

        if aborted:
            break
        if consecutive_failures >= MAX_CONSECUTIVE_FETCH_FAILURES:
            print(
                f"::warning title=Backfill provider unreachable::"
                f"{consecutive_failures} consecutive fetch failures; stopping the run."
            )
            break
        time.sleep(REQUEST_DELAY_SECONDS)

    # The archive lags real time by a few days; fill the window the UI charts.
    if args.recent > 0 and not aborted and consecutive_failures < MAX_CONSECUTIVE_FETCH_FAILURES:
        now = datetime.now(tz=timezone.utc)
        print(f"\n── Recent fill (last {args.recent} days, forecast API)")
        recent_tasks = [(city, lat, lon, args.recent) for city, (lat, lon) in cities.items()]
        recent_payloads = _fetch_all(recent_tasks, fetch_recent_chunk)

        for (city, _lat, _lon, _days), payload in zip(recent_tasks, recent_payloads):
            print(f"   {city} … ", end="", flush=True)
            if payload is None:
                print("FAILED — skipping")
                api_failures += 1
                consecutive_failures += 1
                continue
            consecutive_failures = 0

            # The response also carries tomorrow's forecast; keep only what
            # has already happened.
            docs = [doc for doc in build_documents(city, payload) if doc["timestamp"] <= now]
            if not docs:
                print("EMPTY — no past hourly rows in the response")
                api_failures += 1
                continue

            try:
                city_inserted, city_skipped = upsert_documents(collection, docs)
            except RuntimeError as exc:
                print(f"\n   [ERROR] write failed for {city} (recent fill): {exc}")
                print(f"::error title=Backfill write failure::{city} (recent fill): {exc}")
                write_failures += 1
                aborted = True
                break

            print(f"inserted={city_inserted}, skipped={city_skipped}")
            total_inserted += city_inserted
            total_skipped += city_skipped
            if city_inserted + city_skipped != len(docs):
                write_failures += 1
                print(
                    f"   [ERROR] accounting mismatch for {city} (recent fill): "
                    f"inserted({city_inserted}) + skipped({city_skipped}) "
                    f"!= fetched({len(docs)})"
                )

    client.close()

    print()
    if api_failures and args.best_effort:
        # Deliberately not fatal: a lagging/erroring API for one city must not
        # block the caller's feature rebuild. Annotated so the run is not silent.
        print(
            f"::warning title=Backfill partial::"
            f"{api_failures} city/chunk API failure(s); continuing (--best-effort)"
        )

    nothing_written = total_inserted == 0 and total_skipped == 0
    failed = bool(write_failures) or (api_failures and not args.best_effort)
    if nothing_written and not (args.best_effort and api_failures):
        print("[ERROR] Nothing was written: no documents were inserted or skipped.")
        failed = True

    print(f"  Total inserted : {total_inserted}")
    print(f"  Total skipped  : {total_skipped}")
    if api_failures:
        print(f"  API failures   : {api_failures}")
    if write_failures:
        print(f"  Write failures : {write_failures}")

    if failed:
        print("Backfill FAILED.")
        sys.exit(1)
    print("Backfill complete.")
    sys.exit(0)


if __name__ == "__main__":
    main()
