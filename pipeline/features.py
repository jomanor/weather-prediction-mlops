"""Feature-engineering stage — pandas port of ``spark/spark-jobs/batch_processing.py``.

Reads ``raw_weather`` (live ingest records and historical backfill), builds the
atmospheric + time-series features the models were trained on, and **upserts**
the rebuilt snapshot into ``weather_features``, keyed on a deterministic ``_id``
of ``{city}_{epoch_seconds(timestamp)}``. Rows outside the retention window are
pruned after a successful write, and the city-prefixed sort index is recreated.

This is a port, not a redesign: the document shape, the ``_id``, every feature
column and its formula, the target definitions and the retention/index behaviour
are the ones the trained models, the API and the 120-day TTL depend on. What
changed is the engine — ``pymongo`` + ``pandas`` instead of Spark on Mongo, with
config from :mod:`pipeline.settings`.

Write / retention design
------------------------
- The write is an **upsert** (one full-document ``ReplaceOne`` per ``_id``,
  ``upsert=True``), not a collection drop. Dropping and refilling the
  collection over several minutes made the live API's quality meter read an
  empty/partial collection, let inference score a partially-written collection
  (only the cities written so far), dropped the ``{city:1,timestamp:-1}`` index
  on every run, and let a transient Atlas restart (error 91) leave the
  collection half-written. Replace-by-``_id`` never drops the collection, so the
  read API and the index stay intact during a rebuild, and a re-run replaces the
  same documents (idempotent, retry/backfill-safe).
- After a successful write, rows older than ``RETENTION_DAYS`` (default 120 d,
  aligned with ``raw_weather``'s TTL) are deleted. This is the **one intentional
  non-city-prefixed access** in the job: a single bounded range predicate on the
  TTL-aligned ``timestamp`` field with no sort. ``weather_features`` is a rolling
  snapshot (~30k docs at current volume), so the scan is small and cannot become
  an Atlas M0 blocking sort (code 292).
- Also after a successful write, the ``{city:1, timestamp:-1}`` index is
  recreated idempotently (``ensure_features_index``). The write no longer drops
  it, but an operator or the old overwrite could have, and
  ``ensure_indexes`` only runs at backend startup — so a collection without the
  index makes every ``{city:1,timestamp:-1}`` read (the analytics endpoints) a
  COLLSCAN until the backend restarts. Recreating it here repairs that without a
  deploy. Prune and index repair are both non-fatal: the data is already
  written, and a failure there is logged as a warning rather than failing a
  rebuild whose write succeeded.
- The same run ensures the ``prediction_errors`` lookup indexes (``city`` /
  ``horizon_hours`` + ``target_timestamp``, :func:`ensure_prediction_errors_indexes`):
  that collection is written by ``pipeline.verify`` and has no backend startup
  hook of its own. No TTL is created — it is the audit trail, see
  :data:`PREDICTION_ERRORS_INDEXES`.

Rolling-window standard deviations (zero means "no observed variation")
-----------------------------------------------------------------------
The six ``*_std_6h`` features (temperature, humidity, pressure,
specific_humidity, shortwave_radiation, wind_speed) are **coalesced to
``0.0``** when their 6 h window holds fewer than two observations. ``0.0`` is
the honest value for that window: a single observation, or a data gap, means
*no observed variation was recorded in the stored 6 h window*. It is a
deliberate definition, **not** a missing-value imputation — nothing is invented
about the weather, and no other feature or window is touched.

Why it matters: the hourly cron is throttled by GitHub, so ``raw_weather``
observations arrive every ~6-7 h. A 09:00 rebuild whose 6 h window contains one
observation made all six std columns null for every city; the model's
``VectorAssembler`` used ``handleInvalid="skip"``, so inference silently dropped
those rows and scored only the one stale city (production, 2026-10-30).
Reporting 0.0 keeps a legitimate observation scorable. The longer windows do not
need this: a 12/24 h window still spans the neighbouring observations of a
6-7 h cadence.

Row-based vs time-based windows
-------------------------------
The lag features, the rate-of-change features and every target are **row**
offsets within a city ordered by ``timestamp`` (``lag_periods`` are "n
observations back", ``target_horizons`` are "n observations ahead"), exactly as
``Window.partitionBy("city").orderBy("timestamp")`` computed them. The rolling
mean/std/min/max and the precipitation sum are **time** windows
``[t - h hours, t]``, both ends inclusive. Both definitions are frozen: the
models were fitted on them.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from pymongo import MongoClient, ReplaceOne

from pipeline import settings
from pipeline.mongo_retry import run_with_mongo_retries

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Documents and columns
# ---------------------------------------------------------------------------

#: ``payload.current`` field -> feature column name, in the order the old
#: ``extract_weather_data`` selected them. Both raw shapes (live ingest and
#: historical backfill) expose these under ``payload.current``.
RAW_CURRENT_FIELDS = {
    "temperature": "temperature_2m",
    "feels_like": "apparent_temperature",
    "humidity": "relative_humidity_2m",
    "pressure": "surface_pressure",
    "pressure_msl": "pressure_msl",
    "dew_point": "dew_point_2m",
    "wind_speed": "wind_speed_10m",
    "wind_direction": "wind_direction_10m",
    "wind_gusts": "wind_gusts_10m",
    "wind_speed_80m": "wind_speed_80m",
    "wind_direction_80m": "wind_direction_80m",
    "cloud_cover": "cloud_cover",
    "precipitation": "precipitation",
    "rain": "rain",
    "snowfall": "snowfall",
    "visibility": "visibility",
    "shortwave_radiation": "shortwave_radiation",
    "cape": "cape",
    "weather_code": "weather_code",
}

#: Payload-level scalars carried into the frame. ``utc_offset_seconds`` is a
#: feature column like it always was; it just never decides the local hour (see
#: ``create_time_features``).
RAW_PAYLOAD_FIELDS = ["latitude", "longitude", "utc_offset_seconds"]

#: Flattened frame columns, in write order.
FLATTENED_COLUMNS = ["city", "timestamp", *RAW_CURRENT_FIELDS, *RAW_PAYLOAD_FIELDS]

#: Only the subdocument ``payload.current`` and the two payload scalars are
#: read: ``payload.hourly``/``payload.daily`` are large arrays this stage never
#: looks at, and pulling them is what made the old job read whole documents.
RAW_PROJECTION = {
    "city": 1,
    "timestamp": 1,
    "payload.current": 1,
    "payload.latitude": 1,
    "payload.longitude": 1,
    "payload.utc_offset_seconds": 1,
}

#: Observation inputs only. The ``save_features_to_mongodb`` dropna subset is
#: exactly these columns — targets must **never** be in the subset, because a
#: lead target is null on the newest observation row and dropping it would
#: discard the freshest data on every rebuild (the ~6 h staleness bug).
OBSERVATION_INPUT_COLUMNS = ["temperature", "humidity", "pressure", "wind_speed"]

#: Columns carrying a row offset and/or a rolling window.
LAG_COLUMNS = [
    "temperature",
    "humidity",
    "pressure",
    "wind_speed",
    "specific_humidity",
    "cape",
    "precipitation",
]

ROLLING_COLUMNS = [
    "temperature",
    "humidity",
    "pressure",
    "wind_speed",
    "specific_humidity",
    "shortwave_radiation",
]

ROLLING_AGGREGATES = ("mean", "std", "min", "max")

#: Rolling windows whose standard deviation is coalesced to ``0.0`` when the
#: window holds fewer than two observations. Deliberately only the 6 h window:
#: that is the window an observation cadence of ~6-7 h can leave with a single
#: point, and it is the set of ``*_std_6h`` features that went null in
#: production (2026-10-30) and made inference drop 14 of 15 cities.
ZERO_FILLED_STD_WINDOW_HOURS = (6,)

#: The sort index the read API's and the analytics endpoints' ``{city:1,
#: timestamp:-1}`` queries require (declared in ``backend/app/db/mongo.py``).
#: Every Mongo sort must be city-prefixed; a global ``{timestamp:-1}`` index is
#: deliberately never created here.
FEATURES_SORT_INDEX = [("city", 1), ("timestamp", -1)]

#: ``prediction_errors`` is the audit trail of served predictions scored
#: against the observed weather (``pipeline.verify``). It had no index at all,
#: so every lookup was a collection scan while it grows by ~36k rows per
#: backfill window. The first two are the shapes its lookups use: one row per
#: ``(city, horizon)`` per source hour, newest target first. The third serves
#: ``verify.aggregate_errors``: the newest-target probe and the rolling-window
#: scan (``target_timestamp > newest - max(window_days)``) without reading the
#: whole audit trail into memory.
#:
#: There is deliberately **no TTL**: the collection *is* the audit trail for
#: model quality (rolling MAE / skill per horizon in ``pipeline.verify``), and a
#: TTL would silently delete the history those numbers are computed from. The
#: growth is bounded by the predictions themselves (one row per scored
#: city × horizon × source hour), and the upstream ``raw_weather`` TTL already
#: caps what can ever be re-derived, so retention is a pruning decision to take
#: explicitly, not an expiry that runs unseen.
PREDICTION_ERRORS_INDEXES = (
    [("city", 1), ("target_timestamp", -1)],
    [("horizon_hours", 1), ("target_timestamp", -1)],
    [("target_timestamp", -1)],
)

#: Documents per ``bulk_write``. Bounds the request size (and the retry unit)
#: during a full rebuild without making a ~30k-doc write chatty.
WRITE_BATCH_SIZE = 500

#: --- incremental rebuild ---------------------------------------------------
#: A full rebuild rewrites the whole table (~59k docs / ~225 MB) on every cron,
#: which cost 7m14s in CI, almost all of it moving documents to and from Atlas.
#: The job instead recomputes the rows that can still change, and escalates to a
#: full rebuild whenever that cannot be proven safe:
#:
#: - rows since the previous run minus this slack are rewritten, so the forward
#:   targets of the newest rows (null until the future arrive) are filled in.
#:   Three days, not one: every pipeline cycle runs ``backfill_historical_data.py
#:   --days 2 --recent 2`` first, which writes 48 h of raw rows, and a smaller
#:   window made the late-write guard below escalate to a full rebuild on every
#:   run (measured in CI: 7m22s, the full-rebuild time);
INCREMENTAL_REWRITE_HOURS = 72
#: - history read before the first written row: the longest time window is 24 h
#:   and the longest row lag is 12 observations, so a week keeps both correct
#:   even at the throttled ~6 h observation cadence;
INCREMENTAL_READ_HOURS = 168
#: - a previous rebuild older than this (a data gap, a new city, a fresh
#:   collection) means a full rebuild instead;
INCREMENTAL_MAX_GAP_HOURS = 72
#: - a raw row written in the last day whose timestamp is older than the window
#:   (a late repair/backfill) also escalates: an incremental pass would leave
#:   the rows it changes stale.
LATE_WRITE_LOOKBACK_HOURS = 24
#:
#: The recomputed rows are numerically equal to a full rebuild to ~1e-10
#: relative (pandas' time-based rolling statistics accumulate over the series
#: they are given, so a shorter input shifts the last couple of float bits; a
#: full rebuild resets it). The weekly scheduled ``--full`` run is the reset.


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------


def flatten_raw_documents(documents) -> pd.DataFrame:
    """Flatten ``raw_weather`` documents into a tidy per-row frame.

    Missing payload fields become NaN rather than raising: the two raw shapes
    (live ingest vs historical backfill) do not carry exactly the same
    ``payload.current`` keys, and a column absent from one shape is simply
    unknown for those rows.
    """
    rows = []
    for document in documents:
        payload = document.get("payload") or {}
        current = payload.get("current") or {}
        row = {"city": document.get("city"), "timestamp": document.get("timestamp")}
        for column, source in RAW_CURRENT_FIELDS.items():
            row[column] = current.get(source)
        for column in RAW_PAYLOAD_FIELDS:
            row[column] = payload.get(column)
        rows.append(row)

    frame = pd.DataFrame.from_records(rows, columns=FLATTENED_COLUMNS)
    # BSON datetimes are naive UTC; make that explicit so the epoch below and
    # the local-hour offset are computed on the instant, never on wall clock.
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True).dt.tz_convert(None)
    for column in FLATTENED_COLUMNS[2:]:
        frame[column] = frame[column].astype("float64")
    return frame


def extract_weather_data(collection, since=None) -> pd.DataFrame:
    """Read ``raw_weather`` through :data:`RAW_PROJECTION` and flatten it.

    The read is one ``find`` with no sort (nothing here needs one) wrapped in
    the shared transient-fault retry. ``since`` bounds it to the recent history
    an incremental rebuild needs; ``None`` reads everything.
    """
    query = {} if since is None else {"timestamp": {"$gte": since}}
    documents = run_with_mongo_retries(
        lambda: list(collection.find(query, RAW_PROJECTION)),
        label=f"{settings.RAW_COLLECTION} read",
    )
    return flatten_raw_documents(documents)


# ---------------------------------------------------------------------------
# Incremental rebuild window
# ---------------------------------------------------------------------------


def _naive_utc(value: datetime) -> datetime:
    """Mongo round-trips naive UTC datetimes; compare in that frame."""
    if value.tzinfo is not None:
        return value.astimezone(timezone.utc).replace(tzinfo=None)
    return value


def rebuild_window(raw_collection, features_collection, city_names, now=None):
    """Per-city ``timestamp`` to start writing from, or ``None`` for a full rebuild.

    Escalation rules (all deliberate — a wrong window silently freezes rows the
    models train on):

    - ``weather_features`` is empty for a city, or older than
      ``INCREMENTAL_MAX_GAP_HOURS``: full;
    - a raw row was *written* in the last day for a timestamp before the window
      start (late repair/backfill): full;
    - otherwise: ``min(newest feature, newest raw) - INCREMENTAL_REWRITE_HOURS``.
    """
    moment = _naive_utc(now or datetime.now(tz=timezone.utc))
    starts: dict[str, datetime] = {}

    for city in city_names:
        raw_newest = raw_collection.find_one(
            {"city": city}, {"timestamp": 1}, sort=[("timestamp", -1)]
        )
        if raw_newest is None or raw_newest.get("timestamp") is None:
            continue
        feature_newest = features_collection.find_one(
            {"city": city}, {"timestamp": 1}, sort=[("timestamp", -1)]
        )
        if feature_newest is None or feature_newest.get("timestamp") is None:
            logger.info("No stored features for %s: full rebuild.", city)
            return None

        raw_ts = _naive_utc(raw_newest["timestamp"])
        feature_ts = _naive_utc(feature_newest["timestamp"])
        if moment - feature_ts > timedelta(hours=INCREMENTAL_MAX_GAP_HOURS):
            logger.info(
                "Newest %s row for %s is older than %dh: full rebuild.",
                settings.FEATURES_COLLECTION,
                city,
                INCREMENTAL_MAX_GAP_HOURS,
            )
            return None

        start = min(feature_ts, raw_ts) - timedelta(hours=INCREMENTAL_REWRITE_HOURS)
        late = raw_collection.find_one(
            {
                "city": city,
                "fetched_at": {"$gt": moment - timedelta(hours=LATE_WRITE_LOOKBACK_HOURS)},
                "timestamp": {"$lt": start},
            },
            {"_id": 1},
        )
        if late is not None:
            logger.info("Late raw write for %s before the window: full rebuild.", city)
            return None

        starts[city] = start

    return starts or None


# ---------------------------------------------------------------------------
# Ordering helper
# ---------------------------------------------------------------------------


def _sorted(frame: pd.DataFrame) -> pd.DataFrame:
    """Return *frame* ordered by ``(city, timestamp)``.

    The Spark window functions sorted inside every ``Window``, so each feature
    function was order-independent. Sorting here keeps that property, and the
    index labels stay unique so the computed series align back by label.
    """
    return frame.sort_values(["city", "timestamp"], kind="mergesort", na_position="last")


# ---------------------------------------------------------------------------
# Derived atmospheric features
# ---------------------------------------------------------------------------


def add_atmospheric_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the physically-derived atmospheric features.

    - specific_humidity  : converted from relative humidity, temperature, pressure
    - wind_u / wind_v    : Cartesian wind components (useful for a GNN later)
    """
    # Specific humidity (Bolton 1980 approximation):
    #   e_s = 6.112 * exp(17.67 * T / (T + 243.5))   [hPa]
    #   e   = (RH/100) * e_s
    #   q   = 0.622 * e / (p - 0.378 * e)             [kg/kg]
    temperature = frame["temperature"]
    saturation = 6.112 * np.exp(17.67 * temperature / (temperature + 243.5))
    vapour = (frame["humidity"] / 100.0) * saturation
    frame["specific_humidity"] = 0.622 * vapour / (frame["pressure"] - 0.378 * vapour)

    # Wind components (wind_direction is meteorological: 0°=N, 90°=E)
    #   u = -|speed| * sin(dir_rad)
    #   v = -|speed| * cos(dir_rad)
    radians = frame["wind_direction"] * (math.pi / 180.0)
    frame["wind_u"] = -frame["wind_speed"] * np.sin(radians)
    frame["wind_v"] = -frame["wind_speed"] * np.cos(radians)
    return frame


# ---------------------------------------------------------------------------
# Time features
# ---------------------------------------------------------------------------


def _solar_offset_hours(longitudes: np.ndarray) -> np.ndarray:
    """Round ``longitude / 15`` to the nearest whole hour, half away from zero.

    ``round()`` here must not be Python/pandas banker's rounding: Spark's
    ``F.round`` rounds halves away from zero, and this offset defines the local
    hour the models were trained on.
    """
    return np.trunc(longitudes / 15.0 + np.copysign(0.5, longitudes))


def solar_offset_seconds(longitude: float) -> int:
    """Deterministic UTC offset (seconds) derived from longitude.

    One hour of local solar time per 15° of longitude, rounded to the nearest
    hour: ``round(longitude / 15) * 3600``. This is the only offset the local
    hour uses, so live and historical rows share one definition.
    """
    return int(_solar_offset_hours(np.array([float(longitude)]))[0]) * 3600


def create_time_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the local wall-clock calendar fields and their cyclical encodings.

    All time-of-day features use local time, not UTC: Spain sits 1-2 h and
    Pasadena ~8 h off UTC, so an offset is applied before extracting the
    calendar fields. The offset is derived from longitude and deliberately
    **not** from an ``utc_offset_seconds`` a single Open-Meteo response carried:
    the backfill used to stamp one response's offset on every hourly document of
    a multi-month chunk, labelling winter rows with a summer offset while live
    ingest used the current one — two definitions of the same feature in one
    training set (audit finding 6). ``utc_offset_seconds`` is still stored as a
    feature column; it just never decides the local hour.
    """
    offset_seconds = _solar_offset_hours(frame["longitude"].to_numpy(dtype="float64")) * 3600.0
    local = frame["timestamp"] + pd.to_timedelta(offset_seconds, unit="s")

    frame["hour"] = local.dt.hour.astype("float64")
    # Spark's dayofweek is 1=Sunday .. 7=Saturday; pandas' dayofweek is 0=Monday
    # .. 6=Sunday, hence ``(pandas + 1) % 7 + 1``.
    frame["day_of_week"] = ((local.dt.dayofweek + 1) % 7 + 1).astype("float64")
    frame["day_of_month"] = local.dt.day.astype("float64")
    frame["month"] = local.dt.month.astype("float64")
    frame["quarter"] = local.dt.quarter.astype("float64")

    # Cyclical encoding. 3.14159 (not math.pi) is the constant the Spark-trained
    # models saw, kept so the stored values do not drift by 2.7e-6.
    frame["hour_sin"] = np.sin(frame["hour"] * 2 * 3.14159 / 24)
    frame["hour_cos"] = np.cos(frame["hour"] * 2 * 3.14159 / 24)
    frame["month_sin"] = np.sin(frame["month"] * 2 * 3.14159 / 12)
    frame["month_cos"] = np.cos(frame["month"] * 2 * 3.14159 / 12)
    return frame


# ---------------------------------------------------------------------------
# Lag features
# ---------------------------------------------------------------------------


def create_lag_features(frame: pd.DataFrame, lag_periods) -> pd.DataFrame:
    """Add ``{column}_lag_{n}h`` for *n* observations back, per city."""
    frame = _sorted(frame)
    for column in LAG_COLUMNS:
        for lag in lag_periods:
            frame[f"{column}_lag_{lag}h"] = frame.groupby("city", sort=False)[column].shift(lag)
    return frame


# ---------------------------------------------------------------------------
# Rolling / window features
# ---------------------------------------------------------------------------


def _rolling_over_time(frame: pd.DataFrame, column: str, hours: int, aggregate: str):
    """Aggregate *column* over the inclusive ``[t - hours, t]`` window per city.

    Sample standard deviation (``ddof=1``) and null-skipping means are what
    ``F.stddev``/``F.mean``/``F.min``/``F.max`` computed over the equivalent
    Spark range window.
    """
    result = pd.Series(np.nan, index=frame.index, dtype="float64")
    window = pd.Timedelta(hours=hours)
    for _, group in frame.groupby("city", sort=False):
        timestamps = group["timestamp"]
        usable = timestamps.notna().to_numpy()
        if not usable.any():
            continue
        # A time-based rolling window needs a monotonic index; ``_sorted`` above
        # guarantees the group is timestamp-ordered, and dropped null timestamps
        # cannot contribute to a value.
        series = pd.Series(
            group[column].to_numpy(dtype="float64"),
            index=pd.DatetimeIndex(timestamps.to_numpy()[usable]),
        )
        rolled = getattr(series.rolling(window, closed="both"), aggregate)()
        result.loc[group.index[usable]] = rolled.to_numpy()
    return result


def create_rolling_features(frame: pd.DataFrame, window_sizes) -> pd.DataFrame:
    """Add the mean/std/min/max of every rolling column over each window."""
    frame = _sorted(frame)
    for hours in window_sizes:
        for column in ROLLING_COLUMNS:
            for aggregate in ROLLING_AGGREGATES:
                values = _rolling_over_time(frame, column, hours, aggregate)
                if aggregate == "std" and hours in ZERO_FILLED_STD_WINDOW_HOURS:
                    # 0.0 = "no observed variation in this window" (one
                    # observation or a gap), not a filled-in missing value. See
                    # the module docstring; a null here made the assembler skip
                    # the row.
                    values = values.fillna(0.0)
                frame[f"{column}_{aggregate}_{hours}h"] = values
    return frame


def create_precipitation_rolling_sum(frame: pd.DataFrame) -> pd.DataFrame:
    """6-hour accumulated precipitation (useful rain-risk feature)."""
    frame = _sorted(frame)
    frame["precip_sum_6h"] = _rolling_over_time(frame, "precipitation", 6, "sum")
    return frame


# ---------------------------------------------------------------------------
# Rate-of-change features
# ---------------------------------------------------------------------------


def create_rate_of_change_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the one-observation change of temperature, pressure and humidity."""
    frame = _sorted(frame)
    for column, name in (
        ("temperature", "temp_change_1h"),
        ("pressure", "pressure_change_1h"),
        ("humidity", "humidity_change_1h"),
    ):
        frame[name] = frame[column] - frame.groupby("city", sort=False)[column].shift(1)
    return frame


# ---------------------------------------------------------------------------
# Target variables
# ---------------------------------------------------------------------------


def create_target_variable(frame: pd.DataFrame, horizons) -> pd.DataFrame:
    """Write ``target_temp_{h}h`` + ``target_will_rain_{h}h`` for every ``h`` in
    *horizons* in a single pass (one lead per horizon, per city).

    The rain label is ``1`` when the lead ``rain`` value is above zero and ``0``
    otherwise — including on the rows whose lead is unknown, which is exactly
    what ``F.when(lead > 0, 1).otherwise(0)`` stored.
    """
    frame = _sorted(frame)
    for horizon in horizons:
        grouped = frame.groupby("city", sort=False)
        frame[f"target_temp_{horizon}h"] = grouped["temperature"].shift(-horizon)
        frame[f"target_will_rain_{horizon}h"] = (grouped["rain"].shift(-horizon) > 0).astype(
            "int64"
        )
    return frame


# ---------------------------------------------------------------------------
# Upsert + retention
# ---------------------------------------------------------------------------


def feature_doc_id(city, timestamp_epoch_seconds) -> str:
    """Stable ``weather_features`` ``_id``: ``{city}_{epoch_seconds}``.

    The same composition the predictions write uses, minus the horizon suffix:
    one row per city-hour. Re-running a rebuild replaces the same document
    instead of appending.
    """
    return f"{city}_{int(timestamp_epoch_seconds)}"


def _epoch_seconds(timestamps: pd.Series) -> pd.Series:
    """UTC epoch seconds for *timestamps*, truncated like ``unix_timestamp``."""
    values = pd.to_datetime(timestamps)
    if values.dt.tz is not None:
        values = values.dt.tz_convert("UTC").dt.tz_localize(None)
    return values.astype("datetime64[s]").astype("int64")


def add_feature_id(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the deterministic ``_id`` column (``{city}_{epoch(timestamp)}``)."""
    epoch = _epoch_seconds(frame["timestamp"])
    frame["_id"] = frame["city"].astype(str) + "_" + epoch.astype(str)
    return frame


def prune_cutoff(now=None, retention_days=settings.RETENTION_DAYS) -> datetime:
    """Oldest timestamp to keep: ``now - retention_days`` (UTC aware)."""
    now = now or datetime.now(timezone.utc)
    return now - timedelta(days=retention_days)


def prune_filter(cutoff) -> dict:
    """Bounded, city-agnostic delete predicate for the retention prune.

    This is the one intentional **non-city-prefixed** delete in the job. It is
    safe because it is a plain range predicate on the TTL-aligned ``timestamp``
    field with **no sort** — the ``{city:1,timestamp:-1}`` rule exists for
    sorts, and no global ``{timestamp:-1}`` index is added. ``weather_features``
    is a rolling snapshot, so the scan is small and bounded by the retained
    window.
    """
    return {"timestamp": {"$lt": cutoff}}


def _mongo_values(series: pd.Series) -> list:
    """One column as BSON-ready native values, with NaN/NaT mapped to ``None``.

    MongoDB stores missing values as ``null``; ``NaN`` is a *number* to the
    query planner and to aggregation ranges, so it must never reach a document.
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        return [None if value is pd.NaT else value.to_pydatetime() for value in series]
    if series.dtype.kind == "f":
        return [None if math.isnan(value) else value for value in series.tolist()]
    return series.tolist()


def feature_documents(frame: pd.DataFrame) -> list[dict]:
    """Convert a feature frame into the documents ``weather_features`` stores.

    Column-for-column this is the frame Spark wrote: one field per column, null
    where the value is unknown. ``_id`` must already be present.
    """
    columns = list(frame.columns)
    values = [_mongo_values(frame[column]) for column in columns]
    return [dict(zip(columns, row)) for row in zip(*values)]


def feature_write_operations(documents) -> list[ReplaceOne]:
    """The upsert plan for *documents*: one full-document replace per ``_id``.

    ``ReplaceOne(..., upsert=True)`` inserts a document when the ``_id`` is
    absent and replaces it in place when it is present, so a rebuild lands the
    same rows without a collection drop.
    """
    return [ReplaceOne({"_id": document["_id"]}, document, upsert=True) for document in documents]


def write_features(collection, documents, batch_size=WRITE_BATCH_SIZE) -> int:
    """Replace-or-insert *documents* in fixed-size batches; return how many.

    Each batch is retried on the transient Atlas faults the shared helper
    classifies; the retry is safe because replacing a document by ``_id`` is
    idempotent.
    """
    written = 0
    for start in range(0, len(documents), batch_size):
        operations = feature_write_operations(documents[start : start + batch_size])
        run_with_mongo_retries(
            lambda ops=operations: collection.bulk_write(ops, ordered=False),
            label=f"{settings.FEATURES_COLLECTION} write",
        )
        written += len(operations)
    return written


def prune_old_features(collection, retention_days=settings.RETENTION_DAYS, now=None) -> int:
    """Delete ``weather_features`` rows older than the retention window.

    One bounded, city-agnostic ``delete_many`` range predicate (see
    ``prune_filter``) run after a successful write. Returns the deleted count.
    """
    cutoff = prune_cutoff(now, retention_days)
    deleted = run_with_mongo_retries(
        lambda: collection.delete_many(prune_filter(cutoff)).deleted_count,
        label=f"{settings.FEATURES_COLLECTION} prune",
    )
    logger.info("Pruned %s rows older than %s", deleted, cutoff.isoformat())
    return deleted


def ensure_features_index(collection) -> str:
    """Idempotently (re)create the ``{city:1, timestamp:-1}`` index after a write.

    ``create_index`` is a no-op when an equivalent index already exists, so this
    is safe on every rebuild. It exists because ``ensure_indexes`` in
    ``backend/app/db/mongo.py`` only runs at backend startup: a collection whose
    index was dropped (by the old overwrite write, or by an operator) otherwise
    COLLSCANs on every city-prefixed sort until the API restarts. Run inside
    ``run_with_mongo_retries`` so a transient Atlas blip does not turn index
    repair into a failed pipeline run. Returns the index name.
    """
    name = run_with_mongo_retries(
        lambda: collection.create_index(FEATURES_SORT_INDEX),
        label=f"{settings.FEATURES_COLLECTION} index",
    )
    logger.info(
        "Ensured %s index %s on %s", FEATURES_SORT_INDEX, name, settings.FEATURES_COLLECTION
    )
    return name


def ensure_prediction_errors_indexes(collection) -> list[str]:
    """Idempotently create the ``prediction_errors`` lookup indexes.

    Same contract as :func:`ensure_features_index`: ``create_index`` is a no-op
    for an existing equivalent index, and the call is wrapped in the shared
    transient-fault retry so an Atlas blip cannot fail a rebuild whose feature
    write already succeeded. Returns the index names (existing or created).
    """
    names = [
        run_with_mongo_retries(
            lambda keys=keys: collection.create_index(keys),
            label=f"{settings.PREDICTION_ERRORS_COLLECTION} index",
        )
        for keys in PREDICTION_ERRORS_INDEXES
    ]
    logger.info(
        "Ensured %s indexes on %s: %s",
        list(PREDICTION_ERRORS_INDEXES),
        settings.PREDICTION_ERRORS_COLLECTION,
        names,
    )
    return names


def save_features_to_mongodb(
    frame: pd.DataFrame,
    collection,
    retention_days=settings.RETENTION_DAYS,
    now=None,
    since_by_city=None,
) -> pd.DataFrame:
    """Upsert the rebuilt feature frame into MongoDB, then prune, then re-index.

    The job recomputes the whole history from ``raw_weather`` and replaces each
    row by its deterministic ``_id`` (``{city}_{epoch_seconds(timestamp)}``)
    instead of dropping the collection: readers and the index survive a rebuild,
    and a re-run replaces the same documents (idempotent, retry/backfill-safe).

    The ``dropna`` subset is the *observation inputs only* (``temperature``,
    ``humidity``, ``pressure``, ``wind_speed``). Targets must **not** be in the
    subset: dropping rows on ``target_temp_1h`` discarded the newest observation
    row (whose lead target is always null), so every healthy rebuild landed
    ~6 h stale.

    ``since_by_city`` makes the write incremental: only rows at or after their
    city's start are upserted, because the earlier ones were computed from a
    truncated window (their lags/rolling stats would be wrong). ``None`` writes
    everything.

    After a successful write, rows with ``timestamp < now - retention_days``
    (default 120 d, matching ``raw_weather``'s TTL) are pruned, then the
    ``{city:1,timestamp:-1}`` index is recreated. Both are non-fatal: a failure
    is logged and the next rebuild repairs it.
    """
    frame_clean = (
        frame.dropna(subset=OBSERVATION_INPUT_COLUMNS)
        .drop_duplicates(subset=["city", "timestamp"], keep="first")
        .pipe(add_feature_id)
    )
    if since_by_city:
        limits = frame_clean["city"].map(since_by_city)
        frame_clean = frame_clean[limits.notna() & (frame_clean["timestamp"] >= limits)]

    documents = feature_documents(frame_clean)
    logger.info("AFTER dropna & dropDuplicates: %d rows", len(documents))

    write_features(collection, documents)

    try:
        prune_old_features(collection, retention_days=retention_days, now=now)
    except Exception as exc:
        logger.warning(
            "Could not prune %s older than %d days (%s: %s); the rows stay until "
            "the next rebuild.",
            settings.FEATURES_COLLECTION,
            retention_days,
            type(exc).__name__,
            exc,
        )

    # Repair the city-prefixed sort index the read API/analytics need. A failure
    # here is deliberately non-fatal: the data is already written and a backend
    # restart (``ensure_indexes``) still repairs the index, so the rebuild must
    # not be marked failed for a latency regression.
    try:
        ensure_features_index(collection)
    except Exception as exc:
        logger.warning(
            "Could not recreate the %s index on %s (%s: %s); reads will COLLSCAN "
            "until the next backend restart runs ensure_indexes.",
            FEATURES_SORT_INDEX,
            settings.FEATURES_COLLECTION,
            type(exc).__name__,
            exc,
        )

    return frame_clean


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _summary(frame: pd.DataFrame) -> dict:
    """Compact rebuild summary for the job log."""
    return {
        "rows": len(frame),
        "cities": int(frame["city"].nunique()),
        "newest": str(frame["timestamp"].max()),
        "avg_temperature": frame["temperature"].mean(),
        "avg_humidity": frame["humidity"].mean(),
        "avg_wind_speed": frame["wind_speed"].mean(),
        "avg_specific_humidity": frame["specific_humidity"].mean(),
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Rebuild weather_features from raw_weather (incremental by default)."
    )
    parser.add_argument(
        "--full",
        action="store_true",
        default=os.getenv("FEATURES_FULL") == "1",
        help=(
            "rewrite every retained row instead of the rows that can still change; "
            "the scheduled weekly run does this to self-heal any drift"
        ),
    )
    return parser.parse_args(argv)


def main(argv=None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )
    args = parse_args(argv)
    uri = settings.mongo_uri()
    if not uri:
        raise RuntimeError(
            "MONGO_URI (or MONGO_URL) is not set; the feature rebuild needs raw_weather."
        )

    client = MongoClient(uri)
    try:
        database = client[settings.DB_NAME]
        raw = database[settings.RAW_COLLECTION]
        features = database[settings.FEATURES_COLLECTION]

        city_names = [
            document["name"]
            for document in database[settings.CITIES_COLLECTION].find({}, {"name": 1})
            if document.get("name")
        ]
        if not city_names:
            city_names = sorted(raw.distinct("city"))

        starts = None if args.full else rebuild_window(raw, features, city_names)
        if starts:
            read_since = min(starts.values()) - timedelta(hours=INCREMENTAL_READ_HOURS)
            logger.info(
                "Incremental rebuild: %d city window(s) from %s (history read from %s).",
                len(starts),
                min(starts.values()).isoformat(),
                read_since.isoformat(),
            )
        else:
            read_since = None
            logger.info("Full rebuild of %s.", settings.FEATURES_COLLECTION)

        frame = extract_weather_data(raw, since=read_since)
        frame = add_atmospheric_features(frame)
        frame = create_time_features(frame)
        frame = create_lag_features(frame, settings.FEATURES_CONFIG["lag_periods"])
        frame = create_rolling_features(frame, settings.FEATURES_CONFIG["window_sizes"])
        frame = create_precipitation_rolling_sum(frame)
        frame = create_rate_of_change_features(frame)
        frame = create_target_variable(frame, settings.FEATURES_CONFIG["target_horizons"])

        frame_final = save_features_to_mongodb(frame, features, since_by_city=starts)
        logger.info("Feature rebuild summary: %s", _summary(frame_final))

        # The scored-prediction audit trail has no backend startup hook, so the
        # rebuild is where its indexes get ensured. Non-fatal like the features
        # index: the rows are already durable and the next rebuild repairs it.
        try:
            ensure_prediction_errors_indexes(database[settings.PREDICTION_ERRORS_COLLECTION])
        except Exception as exc:
            logger.warning(
                "Could not ensure the %s indexes (%s: %s); lookups keep scanning "
                "until the next rebuild."
                % (
                    settings.PREDICTION_ERRORS_COLLECTION,
                    type(exc).__name__,
                    exc,
                )
            )
    finally:
        client.close()


if __name__ == "__main__":
    main()
