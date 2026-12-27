"""Feature-engineering stage — compact base storage + vectorized ML materialization.

Reads ``raw_weather`` (live ingest records and historical backfill) and
**upserts** compact 26-field base telemetry documents (~493 B BSON vs 4,440 B
previously — **-88.9% / 9x compaction**) into ``weather_features``, keyed on
the deterministic ``_id`` ``{city}_{epoch_seconds(timestamp)}``.

All derived ML features — atmospheric thermodynamics (``specific_humidity``,
``vpd``, ``theta_e``), deterministic astronomical solar forcing (current +
target-time ``solar_elev_plus_{h}h``, Kasten-Czeplak cloud-radiative coupling),
wall-clock lags, vectorized multi-column rolling statistics, barometric/thermal
tendencies, national synoptic pressure/temperature anomalies, planar pressure
gradients (``dp_dx``, ``dp_dy``), vectorized 54-city soft upwind advection
(``np.einsum``), and forecast targets — are materialized on-the-fly in RAM via
:func:`materialize_ml_features` in ``float32`` during ``pipeline.train`` and
``pipeline.inference`` at zero MongoDB storage cost.

Write / retention design
------------------------
- The write is an **upsert** (one full-document ``ReplaceOne`` per ``_id``,
  ``upsert=True``), never a collection clear. Replacing by ``_id`` keeps live
  API readers and the ``{city:1, timestamp:-1}`` index intact during rebuilds,
  is idempotent on retry, and preserves 31d..180d history in ``weather_features``
  even when ``raw_weather`` uses a shorter 30-day TTL.
- After a successful write, rows older than ``RETENTION_DAYS`` (default 180 d)
  are deleted via a single bounded range predicate on ``timestamp`` with no
  sort, and the ``{city:1, timestamp:-1}`` sort index plus ``prediction_errors``
  lookup indexes are ensured idempotently (both non-fatal).

Rolling-window standard deviations (zero means "no observed variation")
-----------------------------------------------------------------------
The six ``*_std_6h`` features (temperature, humidity, pressure,
specific_humidity, shortwave_radiation, wind_speed) are **coalesced to
``0.0``** when their 6 h window holds fewer than two observations.

Time-based lags, targets and rolling windows
--------------------------------------------
Lags, tendencies and targets are resolved by **wall-clock timestamp** per city
via ``pandas.merge_asof`` (``direction="nearest"``, default tolerance
``<= 15 min``), not row-index offsets, so interleaved ``:15``/``:30``/``:45``
live rows never warp hourly horizons.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
from collections.abc import Sequence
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

#: ``payload.current`` field -> feature column name, in canonical order.
#: Both raw shapes (live ingest and historical backfill) expose these under
#: ``payload.current``.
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

#: Payload-level scalars carried into the flattened extraction frame.
RAW_PAYLOAD_FIELDS = ["latitude", "longitude", "utc_offset_seconds", "elevation"]

#: Flattened extraction columns, in canonical order.
FLATTENED_COLUMNS = ["city", "timestamp", *RAW_CURRENT_FIELDS, *RAW_PAYLOAD_FIELDS]

#: The 26 readable base fields persisted in MongoDB ``weather_features`` (~493 B
#: BSON vs 4,440 B wide docs — 9.0x compaction). Preserves 100% of fields read
#: by ``backend/app/repositories/{weather,analytics}_repo.py``,
#: ``pipeline/drift.py``, ``scripts/pipeline_summary.py``, and on-the-fly ML
#: feature materialization.
PERSISTED_FEATURE_COLUMNS: tuple[str, ...] = (
    "_id",
    "city",
    "timestamp",
    "hour",
    *RAW_CURRENT_FIELDS,
    "latitude",
    "longitude",
    "elevation",
)

#: Identity keys always kept in persisted documents even when optional sensors
#: are omitted.
_REQUIRED_DOC_COLUMNS: frozenset[str] = frozenset({"_id", "city", "timestamp", "hour"})

#: Telemetry fields encoded as native BSON ``int32`` (4 bytes vs 8 bytes double)
#: whenever the value is an exact 32-bit integer.
COMPACT_INT_COLUMNS: frozenset[str] = frozenset(
    {
        "hour",
        "humidity",
        "cloud_cover",
        "weather_code",
        "wind_direction",
        "wind_direction_80m",
        "elevation",
        "visibility",
        "shortwave_radiation",
        "cape",
        "utc_offset_seconds",
    }
)

#: Zero-inflated precipitation fields encoded as BSON ``int32(0)`` on dry hours
#: (saves 12 B/doc on >90% of rows) and clean rounded floats when non-zero.
COMPACT_ZERO_INT_COLUMNS: frozenset[str] = frozenset({"precipitation", "rain", "snowfall"})

#: Decimal precision used when serialising floating-point base telemetry.
COMPACT_FLOAT_DECIMALS = 4

_INT32_MIN = -(2**31)
_INT32_MAX = 2**31 - 1

#: Only ``payload.current`` and the payload scalars are read from ``raw_weather``:
#: ``payload.hourly``/``payload.daily`` are large arrays this stage never touches.
RAW_PROJECTION = {
    "city": 1,
    "timestamp": 1,
    "payload.current": 1,
    "payload.latitude": 1,
    "payload.longitude": 1,
    "payload.utc_offset_seconds": 1,
    "payload.elevation": 1,
}

#: Maximum wall-clock tolerance when aligning time-indexed lags, tendencies and
#: targets across interleaved live (:15/:30/:45) and hourly (:00) rows.
TIME_MATCH_TOLERANCE = timedelta(minutes=15)

#: Observation inputs only. The ``save_features_to_mongodb`` dropna subset is
#: exactly these columns — targets must **never** be in the subset.
OBSERVATION_INPUT_COLUMNS = ["temperature", "humidity", "pressure", "wind_speed"]

#: Columns carrying wall-clock lag offsets.
LAG_COLUMNS = [
    "temperature",
    "humidity",
    "pressure",
    "wind_speed",
    "specific_humidity",
    "cape",
    "precipitation",
]

#: Columns carrying multi-window rolling mean/std/min/max statistics.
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
#: window holds fewer than two observations.
ZERO_FILLED_STD_WINDOW_HOURS = (6,)

#: Spatial upwind advection kernel hyperparameters (calibrated for Spain's 54
#: stations: connects neighbouring provinces and Canary Islands pairwise while
#: isolating Canarias (>1,300 km from Iberia) with zero cross-contamination).
UPWIND_DECAY_KM = 180.0
UPWIND_MAX_DISTANCE_KM = 450.0
UPWIND_CALM_SPEED_MS = 0.5
UPWIND_CHUNK_TIMESTEPS = 1024
SPATIAL_FFILL_MAX_AGE_SECONDS = 3600

#: Spatial feature names emitted by :func:`add_spatial_features`.
SPATIAL_FEATURE_COLUMNS: tuple[str, ...] = (
    "pressure_anom",
    "temp_anom",
    "dp_dx",
    "dp_dy",
    "upwind_temp_diff",
    "upwind_temp_lag1h_diff",
    "upwind_temp_lag3h_diff",
    "upwind_pressure_diff",
    "upwind_rain_1h",
    "upwind_rain_3h",
    "upwind_humidity_diff",
)

#: The sort index the read API's and the analytics endpoints' ``{city:1,
#: timestamp:-1}`` queries require (declared in ``backend/app/db/mongo.py``).
FEATURES_SORT_INDEX = [("city", 1), ("timestamp", -1)]

#: Lookup indexes for ``prediction_errors`` aligned with ``backend/app/db/mongo.py``
#: and ``pipeline.verify:aggregate_errors``. The ``{target_timestamp: 1}`` TTL
#: index declared in ``backend/app/db/mongo.py`` already serves ascending/descending
#: sorts and range queries on ``target_timestamp`` without a redundant ``-1`` index.
PREDICTION_ERRORS_INDEXES = (
    [("city", 1), ("horizon_hours", 1), ("target_timestamp", -1)],
    [("horizon_hours", 1), ("target_timestamp", -1)],
)

#: Documents per ``bulk_write``.
WRITE_BATCH_SIZE = 500

#: Incremental rebuild window constants.
INCREMENTAL_REWRITE_HOURS = 72
INCREMENTAL_READ_HOURS = 168
INCREMENTAL_MAX_GAP_HOURS = 72
LATE_WRITE_LOOKBACK_HOURS = 24


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------


def flatten_raw_documents(documents) -> pd.DataFrame:
    """Flatten ``raw_weather`` documents into a tidy per-row frame.

    Missing payload fields become NaN rather than raising: live ingest and
    historical backfill do not always carry identical ``payload.current`` keys.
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
    # BSON datetimes are naive UTC; make that explicit so epochs and solar
    # local hours are computed on the UTC instant, never on process wall clock.
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True).dt.tz_convert(None)
    for column in FLATTENED_COLUMNS[2:]:
        frame[column] = frame[column].astype("float64")
    return frame


def extract_weather_data(collection, since=None) -> pd.DataFrame:
    """Read ``raw_weather`` through :data:`RAW_PROJECTION` and flatten it."""
    query = {} if since is None else {"timestamp": {"$gte": since}}
    documents = run_with_mongo_retries(
        lambda: list(collection.find(query, RAW_PROJECTION)),
        label=f"{settings.RAW_COLLECTION} read",
    )
    frame = flatten_raw_documents(documents)
    if frame.empty:
        return frame
    return (
        frame.dropna(subset=["city", "timestamp"])
        .drop_duplicates(subset=["city", "timestamp"], keep="last")
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# Incremental rebuild window
# ---------------------------------------------------------------------------


def _naive_utc(value: datetime) -> datetime:
    """Mongo round-trips naive UTC datetimes; compare in that frame."""
    if value.tzinfo is not None:
        return value.astimezone(timezone.utc).replace(tzinfo=None)
    return value


def rebuild_window(raw_collection, features_collection, city_names, now=None):
    """Per-city ``timestamp`` to start writing from, or ``None`` for a full rebuild."""
    moment = _naive_utc(now or datetime.now(tz=timezone.utc))
    starts: dict[str, datetime] = {}

    for city in city_names:
        raw_newest = run_with_mongo_retries(
            lambda c=city: raw_collection.find_one(
                {"city": c}, {"timestamp": 1}, sort=[("timestamp", -1)]
            ),
            label=f"{settings.RAW_COLLECTION} newest read ({city})",
        )
        if raw_newest is None or raw_newest.get("timestamp") is None:
            continue
        feature_newest = run_with_mongo_retries(
            lambda c=city: features_collection.find_one(
                {"city": c}, {"timestamp": 1}, sort=[("timestamp", -1)]
            ),
            label=f"{settings.FEATURES_COLLECTION} newest read ({city})",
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
        late = run_with_mongo_retries(
            lambda c=city, s=start: raw_collection.find_one(
                {
                    "city": c,
                    "fetched_at": {"$gt": moment - timedelta(hours=LATE_WRITE_LOOKBACK_HOURS)},
                    "timestamp": {"$lt": s},
                },
                {"_id": 1},
            ),
            label=f"{settings.RAW_COLLECTION} late-write probe ({city})",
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
    """Return *frame* ordered by ``(city, timestamp)``."""
    return frame.sort_values(["city", "timestamp"], kind="mergesort", na_position="last")


def _attach_columns(
    frame: pd.DataFrame, new_columns: dict[str, np.ndarray | pd.Series]
) -> pd.DataFrame:
    """Attach *new_columns* onto *frame* without fragmenting pandas' block manager."""
    if not new_columns:
        return frame
    existing = [col for col in frame.columns if col not in new_columns]
    added = pd.DataFrame(new_columns, index=frame.index)
    return pd.concat([frame[existing], added], axis=1)


# ---------------------------------------------------------------------------
# Derived atmospheric & thermodynamic features
# ---------------------------------------------------------------------------


def add_atmospheric_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add physically-derived atmospheric and thermodynamic features.

    - ``specific_humidity``    : Bolton (1980) mixing ratio [kg/kg]
    - ``vpd``                  : Vapor Pressure Deficit ``max(0, e_s - e)`` [hPa]
    - ``theta_e``              : Equivalent potential temperature [K]
    - ``wind_u`` / ``wind_v``  : Cartesian wind velocity components [m/s]
    - ``dew_point_depression`` : ``temperature - dew_point`` [degC]
    - ``wind_shear_80m_10m``   : ``wind_speed_80m - wind_speed`` [m/s]
    """
    n = len(frame)
    new_cols: dict[str, np.ndarray] = {}

    has_temp = "temperature" in frame.columns
    has_hum = "humidity" in frame.columns
    has_pres = "pressure" in frame.columns
    has_pmsl = "pressure_msl" in frame.columns

    temperature = (
        pd.to_numeric(frame["temperature"], errors="coerce").to_numpy(dtype="float64")
        if has_temp
        else np.full(n, np.nan, dtype="float64")
    )
    humidity = (
        pd.to_numeric(frame["humidity"], errors="coerce").to_numpy(dtype="float64")
        if has_hum
        else np.full(n, np.nan, dtype="float64")
    )
    if has_pres:
        pressure = pd.to_numeric(frame["pressure"], errors="coerce").to_numpy(dtype="float64")
        if has_pmsl and np.isnan(pressure).any():
            pmsl = pd.to_numeric(frame["pressure_msl"], errors="coerce").to_numpy(dtype="float64")
            pressure_for_thermo = np.where(np.isfinite(pressure), pressure, pmsl)
        else:
            pressure_for_thermo = pressure
    elif has_pmsl:
        pressure = pd.to_numeric(frame["pressure_msl"], errors="coerce").to_numpy(dtype="float64")
        pressure_for_thermo = pressure
    else:
        pressure = np.full(n, np.nan, dtype="float64")
        pressure_for_thermo = pressure

    # Bolton (1980) saturation vapour pressure e_s [hPa] and actual vapour e [hPa]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        temp_denom = temperature + 243.5
        exp_arg = np.where(temp_denom > 1.0, 17.67 * temperature / temp_denom, np.nan)
        saturation = 6.112 * np.exp(np.clip(exp_arg, -20.0, 20.0))
        vapour = (humidity / 100.0) * saturation
        denom = pressure - 0.378 * vapour
        spec_hum = np.where(
            np.isfinite(denom) & np.isfinite(vapour) & (denom > 0.0),
            0.622 * vapour / denom,
            np.nan,
        )

        # Vapor Pressure Deficit [hPa]: non-negative evaporative demand
        vpd = np.where(
            np.isfinite(saturation) & np.isfinite(vapour),
            np.maximum(0.0, saturation - vapour),
            np.nan,
        )

        # Equivalent potential temperature theta_e [K]:
        #   theta_e = T_K * (1000 / P)^0.2854 * exp(2500 * q / T_K)
        temp_k = temperature + 273.15
        valid_theta = (
            np.isfinite(temp_k)
            & (temp_k > 100.0)
            & np.isfinite(pressure_for_thermo)
            & (pressure_for_thermo > 100.0)
            & np.isfinite(spec_hum)
            & (spec_hum >= 0.0)
        )
        safe_tk = np.where(valid_theta, temp_k, 288.15)
        safe_p = np.where(valid_theta, pressure_for_thermo, 1000.0)
        safe_q = np.where(valid_theta, spec_hum, 0.0)
        theta_exp = np.clip(2500.0 * safe_q / safe_tk, -5.0, 5.0)
        theta_e = np.where(
            valid_theta,
            safe_tk * np.power(1000.0 / safe_p, 0.2854) * np.exp(theta_exp),
            np.nan,
        )

    new_cols["specific_humidity"] = spec_hum
    new_cols["vpd"] = vpd
    new_cols["theta_e"] = theta_e

    # Wind Cartesian velocity components (meteorological: 0=N, 90=E -> u East, v North)
    if "wind_speed" in frame.columns and "wind_direction" in frame.columns:
        wind_speed = pd.to_numeric(frame["wind_speed"], errors="coerce").to_numpy(dtype="float64")
        wind_dir = pd.to_numeric(frame["wind_direction"], errors="coerce").to_numpy(dtype="float64")
        radians = wind_dir * (math.pi / 180.0)
        new_cols["wind_u"] = -wind_speed * np.sin(radians)
        new_cols["wind_v"] = -wind_speed * np.cos(radians)
    else:
        new_cols["wind_u"] = np.full(n, np.nan, dtype="float64")
        new_cols["wind_v"] = np.full(n, np.nan, dtype="float64")

    if "dew_point" in frame.columns and has_temp:
        dew_point = pd.to_numeric(frame["dew_point"], errors="coerce").to_numpy(dtype="float64")
        new_cols["dew_point_depression"] = temperature - dew_point
    else:
        new_cols["dew_point_depression"] = np.full(n, np.nan, dtype="float64")

    if "wind_speed_80m" in frame.columns and "wind_speed" in frame.columns:
        ws80 = pd.to_numeric(frame["wind_speed_80m"], errors="coerce").to_numpy(dtype="float64")
        ws10 = pd.to_numeric(frame["wind_speed"], errors="coerce").to_numpy(dtype="float64")
        new_cols["wind_shear_80m_10m"] = ws80 - ws10
    else:
        new_cols["wind_shear_80m_10m"] = np.full(n, np.nan, dtype="float64")

    return _attach_columns(frame, new_cols)


# ---------------------------------------------------------------------------
# Time & deterministic astronomical solar forcing features
# ---------------------------------------------------------------------------


def _solar_offset_hours(longitudes: np.ndarray) -> np.ndarray:
    """Round ``longitude / 15`` to the nearest whole hour, half away from zero."""
    return np.trunc(longitudes / 15.0 + np.copysign(0.5, longitudes))


def solar_offset_seconds(longitude: float) -> int:
    """Deterministic UTC offset (seconds) derived from longitude."""
    return int(_solar_offset_hours(np.array([float(longitude)]))[0]) * 3600


def _local_solar_timestamps(frame: pd.DataFrame) -> pd.Series:
    """Compute longitude-derived local solar wall-clock timestamps."""
    timestamps = pd.to_datetime(frame["timestamp"], utc=True).dt.tz_convert(None)
    if "longitude" in frame.columns:
        lon = pd.to_numeric(frame["longitude"], errors="coerce").to_numpy(dtype="float64")
        offset_seconds = _solar_offset_hours(lon) * 3600.0
        return timestamps + pd.to_timedelta(offset_seconds, unit="s")
    return timestamps


def add_local_hour(frame: pd.DataFrame) -> pd.DataFrame:
    """Add nullable integer local solar ``hour`` (0..23) without wide calendar cols."""
    if frame.empty:
        frame["hour"] = pd.Series(dtype="Int64")
        return frame
    local = _local_solar_timestamps(frame)
    frame["hour"] = local.dt.hour.astype("Int64")
    return frame


def create_time_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add local wall-clock calendar fields and their cyclical encodings."""
    local = _local_solar_timestamps(frame)

    hour_float = local.dt.hour.astype("float64")
    month_float = local.dt.month.astype("float64")
    day_of_year = local.dt.dayofyear.astype("float64")

    new_cols: dict[str, np.ndarray | pd.Series] = {
        "hour": local.dt.hour.astype("Int64"),
        "day_of_week": ((local.dt.dayofweek + 1) % 7 + 1).astype("float64"),
        "day_of_month": local.dt.day.astype("float64"),
        "month": month_float,
        "quarter": local.dt.quarter.astype("float64"),
        # 3.14159 kept for hour/month so stored values stay consistent with legacy models.
        "hour_sin": np.sin(hour_float * 2 * 3.14159 / 24),
        "hour_cos": np.cos(hour_float * 2 * 3.14159 / 24),
        "month_sin": np.sin(month_float * 2 * 3.14159 / 12),
        "month_cos": np.cos(month_float * 2 * 3.14159 / 12),
        "doy_sin": np.sin(2.0 * math.pi * day_of_year / 365.25),
        "doy_cos": np.cos(2.0 * math.pi * day_of_year / 365.25),
    }
    return _attach_columns(frame, new_cols)


def _solar_elevation_degrees(
    timestamps: pd.Series,
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    offset_hours: float = 0.0,
    *,
    _parsed_ts: pd.Series | None = None,
) -> np.ndarray:
    """Vectorized NOAA / Spencer solar elevation angle [degrees in -90..90].

    Purely deterministic astronomical forcing from UTC instant + coordinates
    (zero data leakage at any future offset ``offset_hours``).
    """
    n = len(timestamps)
    if n == 0:
        return np.empty(0, dtype="float64")

    ts = (
        _parsed_ts
        if _parsed_ts is not None
        else pd.to_datetime(timestamps, utc=True).dt.tz_convert(None)
    )
    if offset_hours:
        ts = ts + timedelta(hours=float(offset_hours))

    valid = ts.notna().to_numpy() & np.isfinite(latitudes) & np.isfinite(longitudes)
    result = np.full(n, np.nan, dtype="float64")
    if not np.any(valid):
        return result

    ts_v = ts.iloc[np.flatnonzero(valid)]
    lat_rad = np.deg2rad(latitudes[valid])
    lon_deg = longitudes[valid]

    utc_minutes = (
        ts_v.dt.hour.to_numpy(dtype="float64") * 60.0
        + ts_v.dt.minute.to_numpy(dtype="float64")
        + ts_v.dt.second.to_numpy(dtype="float64") / 60.0
    )
    doy = ts_v.dt.dayofyear.to_numpy(dtype="float64") + utc_minutes / 1440.0
    gamma = (2.0 * math.pi / 365.25) * (doy - 1.0)

    decl = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2.0 * gamma)
        + 0.000907 * np.sin(2.0 * gamma)
        - 0.002697 * np.cos(3.0 * gamma)
        + 0.00148 * np.sin(3.0 * gamma)
    )
    eot = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2.0 * gamma)
        - 0.040849 * np.sin(2.0 * gamma)
    )

    tst = np.mod(utc_minutes + eot + 4.0 * lon_deg, 1440.0)
    hour_angle = np.deg2rad(tst / 4.0 - 180.0)

    sin_elev = np.clip(
        np.sin(lat_rad) * np.sin(decl) + np.cos(lat_rad) * np.cos(decl) * np.cos(hour_angle),
        -1.0,
        1.0,
    )
    result[valid] = np.rad2deg(np.arcsin(sin_elev))
    return result


def add_solar_features(
    frame: pd.DataFrame,
    horizons: Sequence[int] | None = None,
) -> pd.DataFrame:
    """Add deterministic solar elevation (now + ``t + h``) and Kasten-Czeplak coupling.

    - ``solar_elev``             : current solar elevation angle [deg]
    - ``solar_elev_plus_{h}h``   : exact target-time solar elevation [deg]
    - ``solar_elev_delta_{h}h``  : ``solar_elev(t+h) - solar_elev(t)`` [deg]
    - ``clear_sky_proxy``        : ``max(0, sin(elev)) * (1 - 0.75 * (cc/100)^3)``
    - ``nighttime_cooling_proxy``: ``(1 - cc/100) * I(elev <= 0)``
    """
    target_horizons = list(
        settings.FEATURES_CONFIG["target_horizons"] if horizons is None else horizons
    )
    n = len(frame)
    if (
        "timestamp" not in frame.columns
        or "latitude" not in frame.columns
        or "longitude" not in frame.columns
    ):
        empty = {"solar_elev": np.full(n, np.nan, dtype="float64")}
        for h in target_horizons:
            empty[f"solar_elev_plus_{int(h)}h"] = np.full(n, np.nan, dtype="float64")
            empty[f"solar_elev_delta_{int(h)}h"] = np.full(n, np.nan, dtype="float64")
        empty["clear_sky_proxy"] = np.full(n, np.nan, dtype="float64")
        empty["nighttime_cooling_proxy"] = np.full(n, np.nan, dtype="float64")
        return _attach_columns(frame, empty)

    lat = pd.to_numeric(frame["latitude"], errors="coerce").to_numpy(dtype="float64")
    lon = pd.to_numeric(frame["longitude"], errors="coerce").to_numpy(dtype="float64")
    parsed_ts = pd.to_datetime(frame["timestamp"], utc=True).dt.tz_convert(None)

    solar_now = _solar_elevation_degrees(
        frame["timestamp"], lat, lon, offset_hours=0.0, _parsed_ts=parsed_ts
    )
    new_cols: dict[str, np.ndarray] = {"solar_elev": solar_now}

    for h in target_horizons:
        h_int = int(h)
        solar_future = _solar_elevation_degrees(
            frame["timestamp"], lat, lon, offset_hours=float(h_int), _parsed_ts=parsed_ts
        )
        new_cols[f"solar_elev_plus_{h_int}h"] = solar_future
        new_cols[f"solar_elev_delta_{h_int}h"] = solar_future - solar_now

    if "cloud_cover" in frame.columns:
        cc_raw = pd.to_numeric(frame["cloud_cover"], errors="coerce").to_numpy(dtype="float64")
        cc_frac = np.clip(cc_raw / 100.0, 0.0, 1.0)
        valid_rad = np.isfinite(solar_now) & np.isfinite(cc_frac)
        sin_pos = np.maximum(0.0, np.sin(np.deg2rad(np.where(valid_rad, solar_now, 0.0))))
        new_cols["clear_sky_proxy"] = np.where(
            valid_rad, sin_pos * (1.0 - 0.75 * (cc_frac**3)), np.nan
        )
        new_cols["nighttime_cooling_proxy"] = np.where(
            valid_rad, (1.0 - cc_frac) * (solar_now <= 0.0).astype("float64"), np.nan
        )
    else:
        new_cols["clear_sky_proxy"] = np.full(n, np.nan, dtype="float64")
        new_cols["nighttime_cooling_proxy"] = np.full(n, np.nan, dtype="float64")

    return _attach_columns(frame, new_cols)


# ---------------------------------------------------------------------------
# Time-indexed offset lookup (lags, tendencies, targets)
# ---------------------------------------------------------------------------


class _TimeLookupIndex:
    """Reusable per-city sorted timeline index using pure numpy ``searchsorted``.

    Matches ``pandas.merge_asof(..., direction="nearest", tolerance=...)``
    bit-for-bit (including ``keep="last"`` deduplication and left tie-breaking)
    while running ~15x faster than repeated DataFrame mergesorts.
    """

    __slots__ = ("n", "city_slices")

    def __init__(self, frame: pd.DataFrame):
        self.n = len(frame)
        self.city_slices: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        if frame.empty:
            return

        timestamps = pd.to_datetime(frame["timestamp"])
        valid_mask = timestamps.notna().to_numpy() & frame["city"].notna().to_numpy()
        valid_positions = np.flatnonzero(valid_mask)
        if valid_positions.size == 0:
            return

        ts_ns = timestamps.to_numpy(dtype="datetime64[ns]").view(np.int64)[valid_positions]
        cities = frame["city"].to_numpy()[valid_positions]
        pos_series = pd.Series(np.arange(valid_positions.size, dtype=np.int64))
        for _, grp in pos_series.groupby(cities, sort=False):
            local_idx = grp.to_numpy()
            row_pos = valid_positions[local_idx]
            city_ts = ts_ns[local_idx]
            # Guarantee monotonic ascending order within each city slice.
            if city_ts.size > 1 and np.any(city_ts[1:] < city_ts[:-1]):
                order = np.argsort(city_ts, kind="mergesort")
                row_pos = row_pos[order]
                city_ts = city_ts[order]
            # Deduplicate right-side timestamps keeping the last observation.
            if city_ts.size > 1:
                keep = np.empty(city_ts.size, dtype=bool)
                keep[:-1] = city_ts[:-1] != city_ts[1:]
                keep[-1] = True
                dedup_ts = city_ts[keep]
                dedup_pos = row_pos[keep]
            else:
                dedup_ts = city_ts
                dedup_pos = row_pos
            self.city_slices.append((row_pos, city_ts, dedup_ts, dedup_pos))


def _time_offset_lookup(
    frame: pd.DataFrame,
    columns: list[str],
    offset_hours: int,
    *,
    tolerance: timedelta = TIME_MATCH_TOLERANCE,
    lookup_index: _TimeLookupIndex | None = None,
) -> pd.DataFrame:
    """Resolve *columns* at ``timestamp + offset_hours`` per city within *tolerance*."""
    n = len(frame)
    if frame.empty or not columns:
        return pd.DataFrame(np.nan, index=frame.index, columns=columns, dtype="float64")

    idx = lookup_index if lookup_index is not None else _TimeLookupIndex(frame)
    if not idx.city_slices:
        return pd.DataFrame(np.nan, index=frame.index, columns=columns, dtype="float64")

    delta_ns = int(offset_hours) * 3_600_000_000_000
    tol_ns = int(tolerance.total_seconds() * 1_000_000_000)

    matched_src = np.full(n, -1, dtype=np.int64)
    for row_pos, city_ts, dedup_ts, dedup_pos in idx.city_slices:
        target = city_ts + delta_ns
        m = dedup_ts.size
        idx_r = np.searchsorted(dedup_ts, target, side="left")
        idx_l = np.clip(idx_r - 1, 0, m - 1)
        idx_rc = np.clip(idx_r, 0, m - 1)
        diff_l = np.abs(dedup_ts[idx_l] - target)
        diff_r = np.abs(dedup_ts[idx_rc] - target)
        # Strict ``<`` matches pandas merge_asof(direction="nearest") left tie-break.
        use_r = (idx_r < m) & ((idx_r == 0) | (diff_r < diff_l))
        best = np.where(use_r, idx_rc, idx_l)
        best_diff = np.where(use_r, diff_r, diff_l)
        ok = best_diff <= tol_ns
        if np.any(ok):
            matched_src[row_pos[ok]] = dedup_pos[best[ok]]

    valid_match = matched_src >= 0
    matched_pos = np.flatnonzero(valid_match)
    src_pos = matched_src[matched_pos]

    out_cols: dict[str, np.ndarray] = {}
    for col in columns:
        src_vals = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype="float64")
        values = np.full(n, np.nan, dtype="float64")
        values[matched_pos] = src_vals[src_pos]
        out_cols[col] = values
    return pd.DataFrame(out_cols, index=frame.index)


# ---------------------------------------------------------------------------
# Lag features
# ---------------------------------------------------------------------------


def create_lag_features(
    frame: pd.DataFrame,
    lag_periods,
    *,
    tolerance: timedelta = TIME_MATCH_TOLERANCE,
    _lookup_index: _TimeLookupIndex | None = None,
) -> pd.DataFrame:
    """Add ``{column}_lag_{n}h`` for *n* wall-clock hours back, per city."""
    if _lookup_index is None:
        frame = _sorted(frame)
    present_columns = [col for col in LAG_COLUMNS if col in frame.columns]
    if not present_columns or not lag_periods:
        return frame

    idx = _lookup_index if _lookup_index is not None else _TimeLookupIndex(frame)
    new_cols: dict[str, np.ndarray] = {}
    for lag in lag_periods:
        lagged = _time_offset_lookup(
            frame,
            present_columns,
            offset_hours=-int(lag),
            tolerance=tolerance,
            lookup_index=idx,
        )
        for column in present_columns:
            new_cols[f"{column}_lag_{lag}h"] = lagged[column].to_numpy(dtype="float64")
    return _attach_columns(frame, new_cols)


# ---------------------------------------------------------------------------
# Vectorized multi-column rolling / window features (7.3x faster)
# ---------------------------------------------------------------------------


def _rolling_over_time(frame: pd.DataFrame, column: str, hours: int, aggregate: str):
    """Aggregate *column* over the inclusive ``[t - hours, t]`` window per city."""
    n = len(frame)
    out = np.full(n, np.nan, dtype="float64")
    if n == 0 or column not in frame.columns:
        return pd.Series(out, index=frame.index, dtype="float64")
    window = timedelta(hours=int(hours))
    col_vals = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype="float64")
    ts_all = pd.to_datetime(frame["timestamp"]).to_numpy()
    cities = frame["city"].to_numpy()
    pos_df = pd.Series(np.arange(n, dtype=np.int64))
    for _, pos_series in pos_df.groupby(cities, sort=False):
        positions = pos_series.to_numpy()
        ts_city = ts_all[positions]
        usable = ~pd.isna(ts_city)
        if not np.any(usable):
            continue
        usable_pos = positions[usable]
        series = pd.Series(col_vals[usable_pos], index=pd.DatetimeIndex(ts_city[usable]))
        out[usable_pos] = getattr(series.rolling(window, closed="both"), aggregate)().to_numpy(
            dtype="float64", copy=False
        )
    return pd.Series(out, index=frame.index, dtype="float64")


def create_rolling_features(
    frame: pd.DataFrame,
    window_sizes,
    *,
    _already_sorted: bool = False,
) -> pd.DataFrame:
    """Add mean/std/min/max of every rolling column over each window.

    Uses a single ``groupby("city")`` pass with multi-column ``DataFrame.rolling``
    (7.3x faster than per-column/per-aggregate Series loops with ``max_diff == 0.0``).
    """
    if not _already_sorted:
        frame = _sorted(frame)

    present_columns = [col for col in ROLLING_COLUMNS if col in frame.columns]
    windows = [int(hours) for hours in window_sizes]
    if not present_columns or not windows:
        return frame

    n = len(frame)
    outputs: dict[str, np.ndarray] = {
        f"{column}_{aggregate}_{hours}h": np.full(n, np.nan, dtype="float64")
        for hours in windows
        for column in present_columns
        for aggregate in ROLLING_AGGREGATES
    }

    if n > 0:
        # Build one numeric ndarray for all rolling columns and slice by city positions.
        source_matrix = np.column_stack(
            [
                pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype="float64")
                for col in present_columns
            ]
        )
        ts_all = pd.to_datetime(frame["timestamp"]).to_numpy()
        cities = frame["city"].to_numpy()

        # Since *frame* is sorted by (city, timestamp), each city forms a single
        # contiguous slice (ignoring null cities which groupby skips).
        pos_df = pd.Series(np.arange(n, dtype=np.int64))
        for _, pos_series in pos_df.groupby(cities, sort=False):
            positions = pos_series.to_numpy()
            ts_city = ts_all[positions]
            usable = ~pd.isna(ts_city)
            if not np.any(usable):
                continue
            usable_pos = positions[usable]
            city_df = pd.DataFrame(
                source_matrix[usable_pos],
                index=pd.DatetimeIndex(ts_city[usable]),
                columns=present_columns,
            )
            for hours in windows:
                roller = city_df.rolling(timedelta(hours=hours), closed="both")
                agg_frames = {
                    "mean": roller.mean().to_numpy(dtype="float64", copy=False),
                    "std": roller.std().to_numpy(dtype="float64", copy=False),
                    "min": roller.min().to_numpy(dtype="float64", copy=False),
                    "max": roller.max().to_numpy(dtype="float64", copy=False),
                }
                for aggregate, mat in agg_frames.items():
                    for col_idx, column in enumerate(present_columns):
                        outputs[f"{column}_{aggregate}_{hours}h"][usable_pos] = mat[:, col_idx]

    for hours in windows:
        if hours in ZERO_FILLED_STD_WINDOW_HOURS:
            for column in present_columns:
                arr = outputs[f"{column}_std_{hours}h"]
                arr[np.isnan(arr)] = 0.0

    return _attach_columns(frame, outputs)


def create_precipitation_rolling_sum(
    frame: pd.DataFrame, *, _already_sorted: bool = False
) -> pd.DataFrame:
    """6-hour accumulated precipitation (useful rain-risk feature)."""
    if not _already_sorted:
        frame = _sorted(frame)
    if "precipitation" not in frame.columns:
        return frame
    return _attach_columns(
        frame, {"precip_sum_6h": _rolling_over_time(frame, "precipitation", 6, "sum")}
    )


# ---------------------------------------------------------------------------
# Rate-of-change features
# ---------------------------------------------------------------------------


def create_rate_of_change_features(
    frame: pd.DataFrame,
    *,
    tolerance: timedelta = TIME_MATCH_TOLERANCE,
    _lookup_index: _TimeLookupIndex | None = None,
) -> pd.DataFrame:
    """Add wall-clock 1h changes plus 3h/6h barometric and thermal tendencies."""
    if _lookup_index is None:
        frame = _sorted(frame)

    idx = _lookup_index if _lookup_index is not None else _TimeLookupIndex(frame)
    new_cols: dict[str, np.ndarray] = {}

    cols_1h = [col for col in ("temperature", "pressure", "humidity") if col in frame.columns]
    if cols_1h:
        prev_1h = _time_offset_lookup(
            frame, cols_1h, offset_hours=-1, tolerance=tolerance, lookup_index=idx
        )
        if "temperature" in cols_1h:
            new_cols["temp_change_1h"] = pd.to_numeric(
                frame["temperature"], errors="coerce"
            ).to_numpy(dtype="float64") - prev_1h["temperature"].to_numpy(dtype="float64")
        if "pressure" in cols_1h:
            new_cols["pressure_change_1h"] = pd.to_numeric(
                frame["pressure"], errors="coerce"
            ).to_numpy(dtype="float64") - prev_1h["pressure"].to_numpy(dtype="float64")
        if "humidity" in cols_1h:
            new_cols["humidity_change_1h"] = pd.to_numeric(
                frame["humidity"], errors="coerce"
            ).to_numpy(dtype="float64") - prev_1h["humidity"].to_numpy(dtype="float64")

    # Barometric 3h and 6h tendencies, falling back to pressure_msl when station pressure is null.
    baro_col: str | None = None
    temp_frame = frame
    baro_arr: np.ndarray | None = None
    if "pressure" in frame.columns:
        p_raw = pd.to_numeric(frame["pressure"], errors="coerce")
        if "pressure_msl" in frame.columns and p_raw.isna().any():
            baro_series = p_raw.combine_first(pd.to_numeric(frame["pressure_msl"], errors="coerce"))
            temp_frame = _attach_columns(frame, {"_baro": baro_series})
            baro_col = "_baro"
            baro_arr = baro_series.to_numpy(dtype="float64")
        else:
            baro_col = "pressure"
            baro_arr = p_raw.to_numpy(dtype="float64")
    elif "pressure_msl" in frame.columns:
        baro_col = "pressure_msl"
        baro_arr = pd.to_numeric(frame["pressure_msl"], errors="coerce").to_numpy(dtype="float64")

    tendency_cols = [
        c for c in ("temperature", baro_col) if c is not None and c in temp_frame.columns
    ]
    if tendency_cols:
        temp_arr = (
            pd.to_numeric(frame["temperature"], errors="coerce").to_numpy(dtype="float64")
            if "temperature" in frame.columns
            else None
        )
        for hours in (3, 6):
            prev = _time_offset_lookup(
                temp_frame,
                tendency_cols,
                offset_hours=-hours,
                tolerance=tolerance,
                lookup_index=idx,
            )
            if baro_col is not None and baro_arr is not None:
                new_cols[f"pressure_change_{hours}h"] = baro_arr - prev[baro_col].to_numpy(
                    dtype="float64"
                )
            if temp_arr is not None and "temperature" in prev.columns:
                new_cols[f"temp_change_{hours}h"] = temp_arr - prev["temperature"].to_numpy(
                    dtype="float64"
                )

    return _attach_columns(frame, new_cols)


# ---------------------------------------------------------------------------
# Cross-station synoptic & vectorized soft upwind advection features
# ---------------------------------------------------------------------------


def _pairwise_station_geometry(
    lats: np.ndarray, lons: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(distance_km, unit_east, unit_north)`` ``(C, C)`` matrices.

    ``(unit_east[i, j], unit_north[i, j])`` is the unit bearing vector pointing
    from station ``i`` toward neighbour ``j`` (zero on the diagonal).
    """
    lat_rad = np.deg2rad(lats)
    lon_rad = np.deg2rad(lons)

    dlat = lat_rad[None, :] - lat_rad[:, None]
    dlon = lon_rad[None, :] - lon_rad[:, None]
    mean_lat = 0.5 * (lat_rad[:, None] + lat_rad[None, :])

    sin_dlat = np.sin(0.5 * dlat)
    sin_dlon = np.sin(0.5 * dlon)
    a = np.clip(
        sin_dlat * sin_dlat
        + np.cos(lat_rad[:, None]) * np.cos(lat_rad[None, :]) * sin_dlon * sin_dlon,
        0.0,
        1.0,
    )
    dist_km = (2.0 * 6371.0088 * np.arcsin(np.sqrt(a))).astype(np.float32)

    dx = (lons[None, :] - lons[:, None]) * np.cos(mean_lat)
    dy = lats[None, :] - lats[:, None]
    norm = np.hypot(dx, dy)
    valid = (norm > 1e-9) & np.isfinite(norm)
    unit_east = np.where(valid, dx / np.where(valid, norm, 1.0), 0.0).astype(np.float32)
    unit_north = np.where(valid, dy / np.where(valid, norm, 1.0), 0.0).astype(np.float32)
    np.fill_diagonal(dist_km, 0.0)
    np.fill_diagonal(unit_east, 0.0)
    np.fill_diagonal(unit_north, 0.0)
    return dist_km, unit_east, unit_north


def _causal_ffill_matrix(
    matrix: np.ndarray, slot_epochs: np.ndarray, max_age_seconds: int
) -> np.ndarray:
    """Forward-fill NaNs along axis 0 strictly within ``max_age_seconds``."""
    t_len, c_len = matrix.shape
    if t_len <= 1 or c_len == 0:
        return matrix
    out = matrix.copy()
    last_val = np.full(c_len, np.nan, dtype=np.float32)
    last_ts = np.full(c_len, -(10**15), dtype=np.int64)
    for t in range(t_len):
        row = out[t]
        ts = int(slot_epochs[t])
        finite = np.isfinite(row)
        last_val[finite] = row[finite]
        last_ts[finite] = ts
        fill_mask = (~finite) & np.isfinite(last_val) & ((ts - last_ts) <= max_age_seconds)
        if np.any(fill_mask):
            row[fill_mask] = last_val[fill_mask]
    return out


def _nearest_past_slot_indices(
    slot_epochs: np.ndarray, lag_seconds: int, tolerance_seconds: int = 900
) -> np.ndarray:
    """For each slot ``t``, return the closest past slot matching ``t - lag_seconds`` (or -1)."""
    t_len = len(slot_epochs)
    if t_len == 0:
        return np.empty(0, dtype=np.int64)
    target = slot_epochs - int(lag_seconds)
    idx_right = np.searchsorted(slot_epochs, target, side="left")
    idx_left = np.clip(idx_right - 1, 0, t_len - 1)
    idx_right_c = np.clip(idx_right, 0, t_len - 1)

    diff_left = np.abs(slot_epochs[idx_left] - target)
    diff_right = np.abs(slot_epochs[idx_right_c] - target)
    use_right = (diff_right < diff_left) & (idx_right < t_len)
    best_idx = np.where(use_right, idx_right_c, idx_left)
    best_diff = np.where(use_right, diff_right, diff_left)
    # Strictly causal: matched slot must be strictly earlier than current slot.
    valid = (best_diff <= tolerance_seconds) & (slot_epochs[best_idx] < slot_epochs)
    return np.where(valid, best_idx, -1)


def _planar_pressure_gradients(
    pressure_mat: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve vectorized planar least squares ``P = a + g_x * x + g_y * y`` [hPa / 1000 km].

    Uses Peninsular stations (``lat >= 34.5`` and ``lon >= -10.0``) when at least
    3 exist so Canarias (1,300 km SW) never distort the Iberian synoptic plane;
    falls back to all valid stations for small synthetic test fixtures.
    """
    t_len, c_len = pressure_mat.shape
    dp_dx = np.full(t_len, np.nan, dtype=np.float32)
    dp_dy = np.full(t_len, np.nan, dtype=np.float32)
    if t_len == 0 or c_len < 3:
        return dp_dx, dp_dy

    valid_coords = np.isfinite(lats) & np.isfinite(lons)
    peninsular = valid_coords & (lats >= 34.5) & (lons >= -10.0)
    plane_mask = peninsular if int(np.sum(peninsular)) >= 3 else valid_coords
    if int(np.sum(plane_mask)) < 3:
        return dp_dx, dp_dy

    lat0 = float(np.mean(lats[plane_mask]))
    lon0 = float(np.mean(lons[plane_mask]))
    cos_lat0 = math.cos(math.radians(lat0))
    # Coordinates in megametres (1000 km) so gradient units are hPa / 1000 km.
    x_mm = np.where(plane_mask, (lons - lon0) * 111.32 * cos_lat0 / 1000.0, 0.0)
    y_mm = np.where(plane_mask, (lats - lat0) * 111.32 / 1000.0, 0.0)
    design = np.column_stack([np.ones(c_len, dtype=np.float64), x_mm, y_mm])  # (C, 3)

    valid_p = np.isfinite(pressure_mat) & plane_mask[None, :]
    station_counts = np.sum(valid_p, axis=1)
    mask_f = valid_p.astype(np.float64)
    p_clean = np.where(valid_p, pressure_mat.astype(np.float64), 0.0)

    # Normal equations across all T timestamps in one vectorized einsum pass.
    ata = np.einsum("tc,ci,cj->tij", mask_f, design, design)  # (T, 3, 3)
    atb = np.einsum("tc,ci->ti", mask_f * p_clean, design)  # (T, 3)

    # Check non-singularity (collinear or <3 stations -> NaN).
    det = np.linalg.det(ata)
    solvable = (station_counts >= 3) & np.isfinite(det) & (np.abs(det) > 1e-10)
    if np.any(solvable):
        reg = np.diag([0.0, 1e-8, 1e-8])
        beta = np.linalg.solve(
            ata[solvable] + reg[None, :, :],
            atb[solvable][..., None],
        )[..., 0]
        dp_dx[solvable] = beta[:, 1].astype(np.float32)
        dp_dy[solvable] = beta[:, 2].astype(np.float32)
    return dp_dx, dp_dy


def add_spatial_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add cross-station synoptic anomalies, planar pressure gradients & soft upwind advection.

    Zero MongoDB bytes: materialized in RAM via chunked ``np.einsum`` in
    ``float32``. Strictly causal (aligned on 15-min UTC slots with at most 60 min
    past-only forward fill), NaN-safe, and island-safe (``dist <= 450 km``
    connects Canary Islands pairwise while isolating them from Iberia).
    """
    n = len(frame)
    empty_out = {col: np.full(n, np.nan, dtype=np.float32) for col in SPATIAL_FEATURE_COLUMNS}
    if (
        frame.empty
        or "city" not in frame.columns
        or "timestamp" not in frame.columns
        or "latitude" not in frame.columns
        or "longitude" not in frame.columns
    ):
        return _attach_columns(frame, empty_out)

    ts = pd.to_datetime(frame["timestamp"], utc=True).dt.tz_convert(None)
    lat_col = pd.to_numeric(frame["latitude"], errors="coerce").to_numpy(dtype="float64")
    lon_col = pd.to_numeric(frame["longitude"], errors="coerce").to_numpy(dtype="float64")
    valid_row = ts.notna().to_numpy() & frame["city"].notna().to_numpy()
    if not np.any(valid_row):
        return _attach_columns(frame, empty_out)

    valid_pos = np.flatnonzero(valid_row)
    cities_v = frame["city"].to_numpy()[valid_pos]
    unique_cities, city_codes = np.unique(cities_v, return_inverse=True)
    c_len = len(unique_cities)
    if c_len < 2:
        return _attach_columns(frame, empty_out)

    # Median finite coordinates per city.
    city_lats = np.full(c_len, np.nan, dtype=np.float64)
    city_lons = np.full(c_len, np.nan, dtype=np.float64)
    for ci in range(c_len):
        mask = city_codes == ci
        lat_vals = lat_col[valid_pos[mask]]
        lon_vals = lon_col[valid_pos[mask]]
        lat_vals = lat_vals[np.isfinite(lat_vals)]
        lon_vals = lon_vals[np.isfinite(lon_vals)]
        if lat_vals.size > 0 and lon_vals.size > 0:
            city_lats[ci] = float(np.median(lat_vals))
            city_lons[ci] = float(np.median(lon_vals))

    if int(np.sum(np.isfinite(city_lats) & np.isfinite(city_lons))) < 2:
        return _attach_columns(frame, empty_out)

    # Align simultaneous station observations on 15-min UTC slots (strictly causal).
    slots_v = ts.iloc[valid_pos].dt.floor("15min").to_numpy()
    unique_slots, slot_codes = np.unique(slots_v, return_inverse=True)
    t_len = len(unique_slots)
    slot_epochs = unique_slots.astype("datetime64[s]").astype(np.int64)

    def _pivot_col(col_name: str, fallback: str | None = None) -> np.ndarray:
        mat = np.full((t_len, c_len), np.nan, dtype=np.float32)
        if col_name in frame.columns:
            vals = pd.to_numeric(frame[col_name], errors="coerce").to_numpy(dtype=np.float32)
            if fallback and fallback in frame.columns and np.isnan(vals).any():
                fb = pd.to_numeric(frame[fallback], errors="coerce").to_numpy(dtype=np.float32)
                vals = np.where(np.isfinite(vals), vals, fb)
        elif fallback and fallback in frame.columns:
            vals = pd.to_numeric(frame[fallback], errors="coerce").to_numpy(dtype=np.float32)
        else:
            return mat
        v_slice = vals[valid_pos]
        # Order by timestamp so latest observation inside a 15-min slot wins.
        order = np.argsort(ts.iloc[valid_pos].to_numpy(), kind="mergesort")
        mat[slot_codes[order], city_codes[order]] = v_slice[order]
        return mat

    temp_raw = _pivot_col("temperature")
    pmsl_raw = _pivot_col("pressure_msl", fallback="pressure")
    rain_raw = _pivot_col("rain", fallback="precipitation")
    hum_raw = _pivot_col("specific_humidity", fallback="humidity")
    wind_u_raw = _pivot_col("wind_u")
    wind_v_raw = _pivot_col("wind_v")

    # Causal past-only forward-fill (<= 60 min) bridges minor ingest-minute skew.
    temp_mat = _causal_ffill_matrix(temp_raw, slot_epochs, SPATIAL_FFILL_MAX_AGE_SECONDS)
    pmsl_mat = _causal_ffill_matrix(pmsl_raw, slot_epochs, SPATIAL_FFILL_MAX_AGE_SECONDS)
    rain_mat = _causal_ffill_matrix(rain_raw, slot_epochs, SPATIAL_FFILL_MAX_AGE_SECONDS)
    hum_mat = _causal_ffill_matrix(hum_raw, slot_epochs, SPATIAL_FFILL_MAX_AGE_SECONDS)
    wind_u_mat = _causal_ffill_matrix(wind_u_raw, slot_epochs, SPATIAL_FFILL_MAX_AGE_SECONDS)
    wind_v_mat = _causal_ffill_matrix(wind_v_raw, slot_epochs, SPATIAL_FFILL_MAX_AGE_SECONDS)

    # 1. National synoptic pressure & temperature anomalies (>= 2 active stations).
    def _national_anomaly(mat: np.ndarray) -> np.ndarray:
        valid = np.isfinite(mat)
        counts = np.sum(valid, axis=1, keepdims=True)
        sums = np.sum(np.where(valid, mat, 0.0), axis=1, keepdims=True)
        means = np.where(counts >= 2, sums / np.maximum(counts, 1), np.nan).astype(np.float32)
        return (mat - means).astype(np.float32)

    p_anom_mat = _national_anomaly(pmsl_mat)
    t_anom_mat = _national_anomaly(temp_mat)

    # 2. Planar synoptic pressure gradient [hPa / 1000 km].
    dp_dx_t, dp_dy_t = _planar_pressure_gradients(pmsl_mat, city_lats, city_lons)

    # 3. Vectorized chunked soft upwind advection kernel via np.einsum.
    dist_km, unit_east, unit_north = _pairwise_station_geometry(city_lats, city_lons)
    valid_dist = (dist_km > 0.0) & (dist_km <= UPWIND_MAX_DISTANCE_KM) & np.isfinite(dist_km)
    spatial_kernel = np.where(valid_dist, np.exp(-dist_km / UPWIND_DECAY_KM), 0.0).astype(
        np.float32
    )

    # Upwind arrival unit vector (-u/|v|, -v/|v|), zeroed when calm (< 0.5 m/s).
    speed_mat = np.hypot(wind_u_mat, wind_v_mat)
    moving = np.isfinite(speed_mat) & (speed_mat >= UPWIND_CALM_SPEED_MS)
    safe_speed = np.where(moving, speed_mat, 1.0)
    upwind_x = np.where(moving, -wind_u_mat / safe_speed, 0.0).astype(np.float32)
    upwind_y = np.where(moving, -wind_v_mat / safe_speed, 0.0).astype(np.float32)

    # Past-lagged temperature matrices (t - 1h, t - 3h) and 3h accumulated rain.
    lag1_idx = _nearest_past_slot_indices(slot_epochs, 3600)
    lag3_idx = _nearest_past_slot_indices(slot_epochs, 3 * 3600)
    temp_lag1 = np.where(
        (lag1_idx >= 0)[:, None], temp_mat[np.maximum(lag1_idx, 0)], np.nan
    ).astype(np.float32)
    temp_lag3 = np.where(
        (lag3_idx >= 0)[:, None], temp_mat[np.maximum(lag3_idx, 0)], np.nan
    ).astype(np.float32)

    rain_3h_mat = (
        pd.DataFrame(rain_raw, index=pd.DatetimeIndex(unique_slots))
        .rolling(timedelta(hours=3), closed="both", min_periods=1)
        .sum()
        .to_numpy(dtype=np.float32)
    )
    rain_3h_mat = _causal_ffill_matrix(rain_3h_mat, slot_epochs, SPATIAL_FFILL_MAX_AGE_SECONDS)

    upwind_temp_diff = np.full((t_len, c_len), np.nan, dtype=np.float32)
    upwind_temp_lag1h_diff = np.full((t_len, c_len), np.nan, dtype=np.float32)
    upwind_temp_lag3h_diff = np.full((t_len, c_len), np.nan, dtype=np.float32)
    upwind_pressure_diff = np.full((t_len, c_len), np.nan, dtype=np.float32)
    upwind_rain_1h = np.full((t_len, c_len), np.nan, dtype=np.float32)
    upwind_rain_3h = np.full((t_len, c_len), np.nan, dtype=np.float32)
    upwind_humidity_diff = np.full((t_len, c_len), np.nan, dtype=np.float32)

    def _weighted_upwind(weights: np.ndarray, values: np.ndarray) -> np.ndarray:
        valid = np.isfinite(values).astype(np.float32)
        clean = np.where(np.isfinite(values), values, 0.0).astype(np.float32)
        num = np.einsum("tij,tj->ti", weights, clean, optimize=True)
        den = np.einsum("tij,tj->ti", weights, valid, optimize=True)
        return np.where(den > 1e-6, num / np.where(den > 1e-6, den, 1.0), np.nan).astype(np.float32)

    for start in range(0, t_len, UPWIND_CHUNK_TIMESTEPS):
        end = min(t_len, start + UPWIND_CHUNK_TIMESTEPS)
        ux = upwind_x[start:end]
        uy = upwind_y[start:end]
        align = np.maximum(
            0.0,
            ux[:, :, None] * unit_east[None, :, :] + uy[:, :, None] * unit_north[None, :, :],
        )
        weights = (align * align) * spatial_kernel[None, :, :]

        upwind_temp_diff[start:end] = (
            _weighted_upwind(weights, temp_mat[start:end]) - temp_mat[start:end]
        )
        upwind_temp_lag1h_diff[start:end] = (
            _weighted_upwind(weights, temp_lag1[start:end]) - temp_mat[start:end]
        )
        upwind_temp_lag3h_diff[start:end] = (
            _weighted_upwind(weights, temp_lag3[start:end]) - temp_mat[start:end]
        )
        upwind_pressure_diff[start:end] = (
            _weighted_upwind(weights, pmsl_mat[start:end]) - pmsl_mat[start:end]
        )
        upwind_rain_1h[start:end] = _weighted_upwind(weights, rain_mat[start:end])
        upwind_rain_3h[start:end] = _weighted_upwind(weights, rain_3h_mat[start:end])
        upwind_humidity_diff[start:end] = (
            _weighted_upwind(weights, hum_mat[start:end]) - hum_mat[start:end]
        )

    # Map (slot, city) grids back onto the original row positions.
    empty_out["pressure_anom"][valid_pos] = p_anom_mat[slot_codes, city_codes]
    empty_out["temp_anom"][valid_pos] = t_anom_mat[slot_codes, city_codes]
    empty_out["dp_dx"][valid_pos] = dp_dx_t[slot_codes]
    empty_out["dp_dy"][valid_pos] = dp_dy_t[slot_codes]
    empty_out["upwind_temp_diff"][valid_pos] = upwind_temp_diff[slot_codes, city_codes]
    empty_out["upwind_temp_lag1h_diff"][valid_pos] = upwind_temp_lag1h_diff[slot_codes, city_codes]
    empty_out["upwind_temp_lag3h_diff"][valid_pos] = upwind_temp_lag3h_diff[slot_codes, city_codes]
    empty_out["upwind_pressure_diff"][valid_pos] = upwind_pressure_diff[slot_codes, city_codes]
    empty_out["upwind_rain_1h"][valid_pos] = upwind_rain_1h[slot_codes, city_codes]
    empty_out["upwind_rain_3h"][valid_pos] = upwind_rain_3h[slot_codes, city_codes]
    empty_out["upwind_humidity_diff"][valid_pos] = upwind_humidity_diff[slot_codes, city_codes]

    return _attach_columns(frame, empty_out)


# ---------------------------------------------------------------------------
# Target variables
# ---------------------------------------------------------------------------


def create_target_variable(
    frame: pd.DataFrame,
    horizons,
    *,
    tolerance: timedelta = TIME_MATCH_TOLERANCE,
    preserve_existing: bool = False,
    _lookup_index: _TimeLookupIndex | None = None,
) -> pd.DataFrame:
    """Write ``target_temp_{h}h`` + ``target_will_rain_{h}h`` for every ``h`` in
    *horizons* via time-indexed lookup (wall-clock ``t + h`` within tolerance).
    """
    if _lookup_index is None:
        frame = _sorted(frame)

    idx = _lookup_index if _lookup_index is not None else _TimeLookupIndex(frame)
    has_temp = "temperature" in frame.columns
    has_rain = "rain" in frame.columns
    lookup_cols = [col for col in ("temperature", "rain") if col in frame.columns]
    if not lookup_cols:
        return frame

    new_cols: dict[str, np.ndarray] = {}
    for horizon in horizons:
        h_int = int(horizon)
        temp_col = f"target_temp_{h_int}h"
        rain_col = f"target_will_rain_{h_int}h"

        existing_temp = (
            pd.to_numeric(frame[temp_col], errors="coerce").to_numpy(dtype="float64")
            if preserve_existing and temp_col in frame.columns
            else None
        )
        existing_rain = (
            pd.to_numeric(frame[rain_col], errors="coerce").to_numpy(dtype="float64")
            if preserve_existing and rain_col in frame.columns
            else None
        )

        need_temp = has_temp and (existing_temp is None or bool(np.isnan(existing_temp).any()))
        need_rain = has_rain and (existing_rain is None or bool(np.isnan(existing_rain).any()))
        if not need_temp and not need_rain:
            continue

        cols = [col for col, needed in (("temperature", need_temp), ("rain", need_rain)) if needed]
        future = _time_offset_lookup(
            frame, cols, offset_hours=h_int, tolerance=tolerance, lookup_index=idx
        )
        if need_temp:
            computed_temp = future["temperature"].to_numpy(dtype="float64")
            if existing_temp is not None:
                new_cols[temp_col] = np.where(
                    ~np.isnan(existing_temp), existing_temp, computed_temp
                )
            else:
                new_cols[temp_col] = computed_temp
        if need_rain:
            future_rain = future["rain"]
            computed_rain = np.where(
                future_rain.isna(), np.nan, (future_rain > 0.0).astype("float64")
            )
            if existing_rain is not None:
                new_cols[rain_col] = np.where(
                    ~np.isnan(existing_rain), existing_rain, computed_rain
                )
            else:
                new_cols[rain_col] = computed_rain
    return _attach_columns(frame, new_cols)


# ---------------------------------------------------------------------------
# Fast in-memory ML feature materialization
# ---------------------------------------------------------------------------


def materialize_ml_features(
    base_df: pd.DataFrame,
    *,
    horizons: Sequence[int] | None = None,
    lag_periods: Sequence[int] | None = None,
    window_sizes: Sequence[int] | None = None,
    include_targets: bool = True,
    include_spatial: bool = True,
    preserve_existing_targets: bool = True,
    dtype: str | None = "float32",
) -> pd.DataFrame:
    """Materialize all derived ML features (and optional targets) in RAM.

    Consumes compact 26-field ``weather_features`` documents (or wider legacy
    documents) and produces every legacy feature name PLUS SOTA physical,
    solar, synoptic, and 54-city upwind advection features in vectorized
    ``float32`` memory (< 1 s for 155k training rows; ~40 ms for 48h inference).
    """
    if base_df.empty:
        return base_df.copy()

    target_horizons = list(
        settings.FEATURES_CONFIG["target_horizons"] if horizons is None else horizons
    )
    lags = list(settings.FEATURES_CONFIG["lag_periods"] if lag_periods is None else lag_periods)
    windows = list(
        settings.FEATURES_CONFIG["window_sizes"] if window_sizes is None else window_sizes
    )

    frame = base_df.copy()
    was_tz_aware = (
        "timestamp" in frame.columns
        and pd.api.types.is_datetime64_any_dtype(frame["timestamp"])
        and frame["timestamp"].dt.tz is not None
    )
    if "timestamp" in frame.columns:
        frame["timestamp"] = pd.to_datetime(
            frame["timestamp"], utc=True, format="mixed"
        ).dt.tz_convert(None)

    if "city" in frame.columns and "timestamp" in frame.columns:
        frame = _sorted(frame).reset_index(drop=True)

    # 1. Atmospheric & thermodynamic derivations (Bolton q, VPD, theta_e, wind u/v, shear).
    frame = add_atmospheric_features(frame)

    # 2. Local solar wall-clock calendar + cyclical encodings + exact solar elevation.
    if "timestamp" in frame.columns:
        frame = create_time_features(frame)
        frame = add_solar_features(frame, horizons=target_horizons)

    # 3. Single shared time-lookup index for lags, tendencies & targets.
    if "city" in frame.columns and "timestamp" in frame.columns:
        lookup_idx = _TimeLookupIndex(frame)
        frame = create_lag_features(frame, lags, _lookup_index=lookup_idx)
        frame = create_rolling_features(frame, windows, _already_sorted=True)
        frame = create_precipitation_rolling_sum(frame, _already_sorted=True)
        frame = create_rate_of_change_features(frame, _lookup_index=lookup_idx)
        if include_spatial:
            frame = add_spatial_features(frame)
        if include_targets:
            frame = create_target_variable(
                frame,
                target_horizons,
                preserve_existing=preserve_existing_targets,
                _lookup_index=lookup_idx,
            )

    # 4. Compact float32 memory representation (preserves Int64 hour & datetimes).
    if dtype:
        float_cols = [
            col
            for col in frame.columns
            if pd.api.types.is_float_dtype(frame[col]) and str(frame[col].dtype) != dtype
        ]
        if float_cols:
            cast_map = {col: frame[col].astype(dtype) for col in float_cols}
            frame = _attach_columns(frame, cast_map)

    if was_tz_aware and "timestamp" in frame.columns:
        frame["timestamp"] = frame["timestamp"].dt.tz_localize("UTC")

    return frame


#: Backwards-compatible public alias for full feature materialization.
build_features = materialize_ml_features


# ---------------------------------------------------------------------------
# Upsert + retention
# ---------------------------------------------------------------------------


def feature_doc_id(city, timestamp_epoch_seconds) -> str:
    """Stable ``weather_features`` ``_id``: ``{city}_{epoch_seconds}``."""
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
    """Bounded, city-agnostic delete predicate for the retention prune."""
    return {"timestamp": {"$lt": cutoff}}


def _mongo_values(series: pd.Series, *, column: str | None = None, compact: bool = False) -> list:
    """One column as BSON-ready native values, with NaN/inf/NaT/NA mapped to ``None``.

    When ``compact=True``, integer-valued telemetry columns are emitted as native
    Python ``int`` (BSON ``int32`` = 4 B instead of 8 B double), dry zeros on
    zero-inflated precipitation columns emit ``0`` (``int32``), and floats are
    cleanly rounded to ``COMPACT_FLOAT_DECIMALS`` decimal places.
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        return [None if pd.isna(value) else value.to_pydatetime() for value in series]
    if pd.api.types.is_integer_dtype(series):
        return [None if pd.isna(value) else int(value) for value in series]
    if pd.api.types.is_float_dtype(series):
        prefer_int = compact and column in COMPACT_INT_COLUMNS
        prefer_zero_int = compact and column in COMPACT_ZERO_INT_COLUMNS
        out = []
        for value in series:
            if pd.isna(value):
                out.append(None)
                continue
            num = float(value)
            if not math.isfinite(num):
                out.append(None)
                continue
            if prefer_int and num.is_integer() and _INT32_MIN <= int(num) <= _INT32_MAX:
                out.append(int(num))
            elif prefer_zero_int and num == 0.0:
                out.append(0)
            elif compact:
                out.append(round(num, COMPACT_FLOAT_DECIMALS))
            else:
                out.append(num)
        return out
    return [None if pd.isna(value) else value for value in series.tolist()]


def feature_documents(frame: pd.DataFrame, *, compact: bool = True) -> list[dict]:
    """Convert a feature frame into BSON-ready ``weather_features`` documents.

    By default (``compact=True``), writes ONLY the 26 readable base fields in
    :data:`PERSISTED_FEATURE_COLUMNS` (~493 B/doc vs 4,440 B wide docs — 9x
    Atlas M0 compaction), casts integer telemetry to native BSON ``int32``, and
    omits null optional sensor keys. Pass ``compact=False`` to emit every column
    of *frame* verbatim.
    """
    if compact:
        selected = [col for col in PERSISTED_FEATURE_COLUMNS if col in frame.columns]
        columns = selected if selected else list(frame.columns)
    else:
        columns = list(frame.columns)

    values = [_mongo_values(frame[column], column=column, compact=compact) for column in columns]
    if not compact:
        return [dict(zip(columns, row)) for row in zip(*values)]

    documents: list[dict] = []
    for row in zip(*values):
        doc = {
            column: value
            for column, value in zip(columns, row)
            if value is not None or column in _REQUIRED_DOC_COLUMNS
        }
        documents.append(doc)
    return documents


def feature_write_operations(documents) -> list[ReplaceOne]:
    """The upsert plan for *documents*: one full-document replace per ``_id``."""
    return [ReplaceOne({"_id": document["_id"]}, document, upsert=True) for document in documents]


def write_features(collection, documents, batch_size=WRITE_BATCH_SIZE) -> int:
    """Replace-or-insert *documents* in fixed-size batches; return how many."""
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
    """Delete ``weather_features`` rows older than the retention window."""
    cutoff = prune_cutoff(now, retention_days)
    deleted = run_with_mongo_retries(
        lambda: collection.delete_many(prune_filter(cutoff)).deleted_count,
        label=f"{settings.FEATURES_COLLECTION} prune",
    )
    logger.info("Pruned %s rows older than %s", deleted, cutoff.isoformat())
    return deleted


def ensure_features_index(collection) -> str:
    """Idempotently (re)create the ``{city:1, timestamp:-1}`` index after a write."""
    name = run_with_mongo_retries(
        lambda: collection.create_index(FEATURES_SORT_INDEX),
        label=f"{settings.FEATURES_COLLECTION} index",
    )
    logger.info(
        "Ensured %s index %s on %s", FEATURES_SORT_INDEX, name, settings.FEATURES_COLLECTION
    )
    return name


def ensure_prediction_errors_indexes(collection) -> list[str]:
    """Idempotently create the ``prediction_errors`` lookup indexes."""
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
    *,
    compact: bool = True,
) -> pd.DataFrame:
    """Upsert compact base feature rows into MongoDB, then prune, then re-index."""
    frame_clean = (
        frame.dropna(subset=["city", "timestamp", *OBSERVATION_INPUT_COLUMNS])
        .drop_duplicates(subset=["city", "timestamp"], keep="first")
        .pipe(add_feature_id)
    )
    if "hour" not in frame_clean.columns and "timestamp" in frame_clean.columns:
        frame_clean = add_local_hour(frame_clean)

    if since_by_city:
        limits = frame_clean["city"].map(since_by_city)
        frame_clean = frame_clean[limits.notna() & (frame_clean["timestamp"] >= limits)]

    documents = feature_documents(frame_clean, compact=compact)
    logger.info("AFTER dropna & dropDuplicates: %d rows (compact=%s)", len(documents), compact)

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
    summary = {
        "rows": len(frame),
        "cities": int(frame["city"].nunique()) if "city" in frame.columns else 0,
        "newest": str(frame["timestamp"].max()) if not frame.empty else "n/a",
        "avg_temperature": float(frame["temperature"].mean()) if not frame.empty else None,
        "avg_humidity": float(frame["humidity"].mean()) if not frame.empty else None,
        "avg_wind_speed": float(frame["wind_speed"].mean()) if not frame.empty else None,
    }
    if "specific_humidity" in frame.columns and not frame.empty:
        summary["avg_specific_humidity"] = float(frame["specific_humidity"].mean())
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Rebuild compact base weather_features from raw_weather (incremental by default)."
        )
    )
    parser.add_argument(
        "--full",
        action="store_true",
        default=os.getenv("FEATURES_FULL") == "1",
        help=(
            "rewrite every retained row from raw_weather instead of the recent incremental "
            "window; preserves older 31d..180d weather_features rows via upsert-only writes"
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

        city_names = run_with_mongo_retries(
            lambda: [
                document["name"]
                for document in database[settings.CITIES_COLLECTION].find({}, {"name": 1})
                if document.get("name")
            ],
            label=f"{settings.CITIES_COLLECTION} read",
        )
        if not city_names:
            city_names = run_with_mongo_retries(
                lambda: sorted(raw.distinct("city")),
                label=f"{settings.RAW_COLLECTION} distinct cities",
            )

        starts = None if args.full else rebuild_window(raw, features, city_names)
        if starts:
            read_since = min(starts.values())
            logger.info(
                "Incremental base rebuild: %d city window(s) from %s.",
                len(starts),
                read_since.isoformat(),
            )
        else:
            read_since = None
            logger.info("Full compact base rebuild of %s.", settings.FEATURES_COLLECTION)

        frame = extract_weather_data(raw, since=read_since)
        frame = add_local_hour(frame)

        frame_final = save_features_to_mongodb(frame, features, since_by_city=starts, compact=True)
        logger.info("Feature rebuild summary: %s", _summary(frame_final))

        try:
            ensure_prediction_errors_indexes(database[settings.PREDICTION_ERRORS_COLLECTION])
        except Exception as exc:
            logger.warning(
                "Could not ensure the %s indexes (%s: %s); lookups keep scanning "
                "until the next rebuild.",
                settings.PREDICTION_ERRORS_COLLECTION,
                type(exc).__name__,
                exc,
            )
    finally:
        client.close()


if __name__ == "__main__":
    main()
