"""inference.py
============
Batch inference for the pandas pipeline (``python -m pipeline.inference``).

Loads the selected temperature-prediction and rain-prediction artifacts for
every configured horizon, scores the newest feature row per city, and upserts
the results into ``weather_predictions``.

Design decisions
----------------
- Artifacts are joblib payloads in GridFS (``pipeline.artifacts``), not zipped
  Spark ``PipelineModel`` directories.  A registry document whose
  ``artifact_format`` is not ``joblib-v1`` is skipped with a warning naming the
  model: only the old Spark stack can load it, and the operator has to retrain
  and promote a new artifact.  One unloadable model never aborts the run.
- Which document is scored is decided by ``model_selection.select_entry``:
  ``stage="production"`` when a human promoted one, otherwise the newest
  ``staging`` document with a logged warning (never a silent promotion).
- One feature frame is projected once (identity columns plus the union of every
  selected artifact's feature list) and reused for every horizon.  The sklearn
  pipeline owns imputation: a row with a missing feature is scored, never
  silently dropped.
- Both models are scored so one document per city per horizon carries both
  predictions.
- Shadow A/B (M5): when a production model is selected and a newer ``staging``
  document exists for the same prefix, the shadow model scores the same feature
  frame and ONE idempotent doc per ``(production_id, shadow_id)`` goes into
  ``model_shadow``.  Pieces are bounded by construction: O(#model-pairs), never
  O(#predictions) — no prediction rows are written by the A/B path, and a
  shadow failure logs and is skipped rather than failing the run.
- The job is idempotent: every prediction row carries a stable ``_id`` derived
  from (city, source_timestamp, horizon), and the write replaces (upserts) that
  ``_id``, so re-runs after a failure replace the same document instead of
  appending duplicates.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

# Pre-import every sklearn submodule used by persisted estimators before the
# ThreadPoolExecutor below unpickles models concurrently. Two worker threads
# importing overlapping sklearn submodules simultaneously can deadlock in
# importlib's module lock (observed in production on 2026-12-27).
import sklearn  # noqa: F401
import sklearn.calibration  # noqa: F401
import sklearn.ensemble  # noqa: F401
import sklearn.frozen  # noqa: F401
import sklearn.impute  # noqa: F401
import sklearn.linear_model  # noqa: F401
import sklearn.pipeline  # noqa: F401
import sklearn.preprocessing  # noqa: F401
from gridfs import GridFS
from pymongo import MongoClient, ReplaceOne

from pipeline import features as feature_pipeline
from pipeline.artifacts import get_payload
from pipeline.model_selection import STAGE_PRODUCTION, select_entry, shadow_entry
from pipeline.mongo_retry import run_with_mongo_retries
from pipeline.settings import (
    ARTIFACT_FORMAT,
    CITIES_COLLECTION,
    DB_NAME,
    FEATURES_COLLECTION,
    FEATURES_CONFIG,
    INFERENCE_WINDOW_HOURS,
    PREDICTIONS_COLLECTION,
    mongo_uri,
)

# The freshness/coverage thresholds have ONE authority: ``backend/app/core/
# thresholds.py``, a module of plain constants with no imports of its own, shared
# with the API, ``scripts/watchdog.py`` and ``scripts/pipeline_summary.py``.
# Nothing in this file may restate a number (2026-10-31 audit, finding 5).
# Two layouts exist: a repo checkout (``pipeline/`` and ``backend/`` siblings)
# and the container image, which bind-mounts ``backend/app`` at ``/backend``.
# Never copy the numbers here.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _backend_candidate in (os.path.join(_REPO_ROOT, "backend"), "/backend"):
    if os.path.isdir(os.path.join(_backend_candidate, "app", "core")):
        if _backend_candidate not in sys.path:
            sys.path.insert(0, _backend_candidate)
        break

try:
    from app.core.thresholds import (  # noqa: E402 - path is set just above
        PREDICTION_COVERAGE_WARN_RATIO,
        PREDICTION_OK_AGE_HOURS,
    )
except ModuleNotFoundError as exc:  # pragma: no cover - layout error, not a data path
    raise ModuleNotFoundError(
        "app.core.thresholds is not importable. It is the single authority for these "
        "thresholds (backend/app/core/thresholds.py): run the job from a repo checkout "
        "where pipeline/ and backend/ are siblings, or in the image bind-mount backend/app "
        "at /backend (docker-compose does this). Do not restate the numbers in this file "
        "(docs/audit-2026-10-31.md finding 5)."
    ) from exc

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

#: Shadow A/B collection (M5): one doc per (production model, shadow model) pair.
SHADOW_COLLECTION = "model_shadow"
#: Rows per bulk upsert (one round trip instead of one per row).
PREDICTION_WRITE_BATCH = 200

#: Rain probability treated as "rain" when counting shadow/production disagreement.
SHADOW_RAIN_THRESHOLD = 0.5

#: Columns every scoring frame needs, whatever the artifact feature list says.
IDENTITY_COLUMNS = ("city", "timestamp", "temperature")

#: Prediction-coverage tripwires. The write is never blocked (a partial scoring
#: run still beats no run), but a silently shrunk prediction set must be visible
#: in the log and as a GitHub annotation: on 2026-10-30 the assembler's
#: ``handleInvalid="skip"`` dropped 14 of 15 cities and only the oldest row was
#: written, and nothing said so. The numbers are imported, not restated: 90 %
#: coverage and a 12 h source age are the same gates the API and the watchdog
#: apply. The names below are aliases so ``coverage_warning`` keeps reading the
#: same; changing either means changing ``app/core/thresholds.py``.
COVERAGE_WARN_RATIO = PREDICTION_COVERAGE_WARN_RATIO
STALE_SOURCE_HOURS = PREDICTION_OK_AGE_HOURS


#: Thread-safe per-GridFS-instance in-memory model cache so loaded artifacts are
#: reused across cities, horizons, and shadow comparisons without repeated
#: GridFS downloads. Weak-keyed on ``fs`` so distinct test fakes never collide.
_MODEL_CACHE_LOCK = threading.Lock()
_MODEL_CACHE: weakref.WeakKeyDictionary[object, dict[tuple[str, str | None], dict]] = (
    weakref.WeakKeyDictionary()
)


def clear_model_cache() -> None:
    """Clear the in-memory GridFS artifact cache."""
    with _MODEL_CACHE_LOCK:
        _MODEL_CACHE.clear()


def load_model_entry(fs, entry) -> dict:
    """Load the joblib payload of one registry *entry* from GridFS (with RAM cache).

    GridFS is the canonical artifact store (M6) and the only one that carries a
    deterministic ``_id`` for a registry document, so a document with a
    ``gridfs_file_id`` is *always* served from GridFS. When the registry entry
    records ``lineage.artifact_sha256`` (or top-level ``artifact_sha256``), the
    digest is verified before deserialisation.
    """
    lineage = entry.get("lineage") if isinstance(entry.get("lineage"), dict) else {}
    expected_sha256 = lineage.get("artifact_sha256") or entry.get("artifact_sha256")
    file_id = entry["gridfs_file_id"]
    cache_key = (str(file_id), str(expected_sha256).lower() if expected_sha256 else None)

    try:
        with _MODEL_CACHE_LOCK:
            bucket = _MODEL_CACHE.get(fs)
            if bucket is not None and cache_key in bucket:
                return bucket[cache_key]
    except TypeError:
        bucket = None

    if expected_sha256:
        payload = get_payload(fs, file_id, expected_sha256=expected_sha256)
    else:
        payload = get_payload(fs, file_id)

    try:
        with _MODEL_CACHE_LOCK:
            bucket = _MODEL_CACHE.setdefault(fs, {})
            bucket[cache_key] = payload
    except TypeError:
        pass

    logger.info("Loaded model '%s' (version %s).", entry.get("model_name"), entry.get("version"))
    return payload


def _warn_unsupported_artifact(entry: dict, prefix: str) -> None:
    """Say why a registry document cannot be served and what the operator must do."""
    logger.warning(
        "Registry entry '%s' (%s) has artifact_format=%r, not %r. Only joblib artifacts "
        "can be scored; skipping prefix '%s'. Retrain this model with `python -m "
        "pipeline.train` and promote it with scripts/promote_model.py.",
        entry.get("model_name"),
        entry.get("_id"),
        entry.get("artifact_format"),
        ARTIFACT_FORMAT,
        prefix,
    )


def load_latest_model(db, fs, prefix: str):
    """Fetch the selected (production, else staging) model and its registry metadata.

    Order of resolution:

    1. the registry document comes from ``model_selection.select_entry`` (so
       ``stage="production"`` wins; staging is only a flagged fallback);
    2. the artifact is loaded from GridFS;
    3. only a ``joblib-v1`` payload is loadable. The old zipped Spark
       ``PipelineModel`` artifacts are skipped with a warning instead of
       crashing the whole run (MLflow is gone: it could only serve Spark models).

    Returns ``(payload, metadata_dict)`` or ``(None, None)``.
    """
    entry, is_fallback = select_entry(db, prefix)
    if is_fallback:
        logger.warning(
            "No production model for prefix '%s'; falling back to staging model '%s' "
            "(promote one with scripts/promote_model.py).",
            prefix,
            entry.get("model_name"),
        )

    if entry is None:
        logger.warning("No model found for prefix '%s'. Skipping.", prefix)
        return None, None

    if entry.get("artifact_format") != ARTIFACT_FORMAT:
        _warn_unsupported_artifact(entry, prefix)
        return None, None

    if not entry.get("gridfs_file_id"):
        logger.warning(
            "Registry entry '%s' (%s) has no gridfs_file_id; skipping prefix '%s'.",
            entry.get("model_name"),
            entry.get("_id"),
            prefix,
        )
        return None, None

    return load_model_entry(fs, entry), entry


# ---------------------------------------------------------------------------
# Feature loading
# ---------------------------------------------------------------------------


def latest_per_city(df: pd.DataFrame) -> pd.DataFrame:
    """Newest feature row per city, deduplicated on ``(city, timestamp)``.

    The inner join on ``(city, timestamp)`` turns duplicate feature rows into
    duplicate predictions with the SAME ``_id`` (one row per city/epoch/horizon),
    so the ``drop_duplicates`` is not cosmetic: legacy ObjectId-keyed rows made
    that duplication real once, and a stale duplicate must never inflate the
    scored row count or the write batch.
    """
    if df.empty or "city" not in df.columns or "timestamp" not in df.columns:
        return df
    latest = df.groupby("city", as_index=False)["timestamp"].max()
    merged = df.merge(latest, on=["city", "timestamp"], how="inner")
    return merged.drop_duplicates(subset=["city", "timestamp"], keep="last").reset_index(drop=True)


def _naive_utc(value: datetime) -> datetime:
    """Normalise *value* to naive UTC for consistent MongoDB/mongomock queries."""
    if value.tzinfo is not None:
        return value.astimezone(timezone.utc).replace(tzinfo=None)
    return value


def _bulk_tail_query(
    features_col,
    cities: list[str],
    cutoff: datetime,
    projection: dict,
    *,
    upper: datetime | None = None,
) -> list[dict]:
    """Fetch the trailing feature window for *cities* in ONE index-backed query."""
    ts_filter: dict = {"$gte": cutoff}
    if upper is not None:
        ts_filter["$lte"] = upper
    query = {"city": {"$in": cities}, "timestamp": ts_filter}
    return list(features_col.find(query, projection=projection))


def load_latest_features(
    db,
    columns=None,
    *,
    now: datetime | None = None,
    window_hours: int = INFERENCE_WINDOW_HOURS,
) -> pd.DataFrame:
    """Fetch the trailing 48 h feature tail in 1 bulk query and materialize ML features.

    Instead of issuing N per-city round trips or scanning the 180-day history,
    pulls ``{city: {$in: cities}, timestamp: {$gte: anchor - 48h}}`` (~1.2 MiB
    for 54 stations) via the ``{city: 1, timestamp: -1}`` index, materializes
    all lags, rolling stats, solar forcing, synoptic anomalies, and upwind
    advection features in RAM (~40-150 ms), and returns the newest row per city.
    When the live 48 h tail is empty (e.g. a stale database or historical test
    fixture), anchors the 48 h bulk query on the newest stored observation.
    """
    started = time.perf_counter()
    requested = set(columns or ())
    wanted = set(IDENTITY_COLUMNS)
    wanted.update(col for col in feature_pipeline.PERSISTED_FEATURE_COLUMNS if col != "_id")
    wanted.update(requested)
    projection = {column: 1 for column in sorted(wanted)}
    projection["_id"] = 0

    features_col = db[FEATURES_COLLECTION]
    cities = [
        document.get("name")
        for document in db[CITIES_COLLECTION].find({}, projection={"name": 1})
        if document.get("name")
    ]
    if not cities:
        cities = sorted(city for city in features_col.distinct("city") if city)
    if not cities:
        logger.warning("No feature rows found in %s.", FEATURES_COLLECTION)
        return pd.DataFrame()

    anchor = _naive_utc(now or datetime.now(timezone.utc))
    cutoff = anchor - timedelta(hours=max(1, int(window_hours)))
    upper = anchor if now is not None else None
    docs = _bulk_tail_query(features_col, cities, cutoff, projection, upper=upper)

    if not docs:
        # Stale DB (>48h outage) or historical fixture: probe newest timestamp
        # via indexed per-city find_one and pull a bounded 48h tail around it.
        newest_ts: datetime | None = None
        for city in cities:
            probe = features_col.find_one(
                {"city": city}, projection={"timestamp": 1}, sort=[("timestamp", -1)]
            )
            ts = (probe or {}).get("timestamp")
            if isinstance(ts, datetime):
                ts_naive = _naive_utc(ts)
                if newest_ts is None or ts_naive > newest_ts:
                    newest_ts = ts_naive
        if newest_ts is not None:
            fallback_cutoff = newest_ts - timedelta(hours=max(1, int(window_hours)))
            docs = _bulk_tail_query(features_col, cities, fallback_cutoff, projection)

    if not docs:
        logger.warning("No feature rows found in %s.", FEATURES_COLLECTION)
        return pd.DataFrame()

    frame = pd.DataFrame(docs)
    if "_id" in frame.columns:
        frame = frame.drop(columns=["_id"])
    if "timestamp" in frame.columns:
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)

    # Materialize derived, solar, synoptic & upwind features on the 48h window
    # whenever any requested artifact feature is absent from compact base docs
    # OR is null on the newest row per city (mixed legacy-wide + compact tail).
    has_base_telemetry = {"humidity", "wind_speed"}.issubset(frame.columns) and (
        "pressure" in frame.columns or "pressure_msl" in frame.columns
    )
    missing_requested = [col for col in requested if col not in frame.columns]
    preview_latest: pd.DataFrame | None = None
    latest_has_null_requested = False
    if not missing_requested and requested and has_base_telemetry:
        preview_latest = latest_per_city(frame)
        latest_has_null_requested = any(preview_latest[col].isna().any() for col in requested)

    if missing_requested or latest_has_null_requested or not requested:
        mat_started = time.perf_counter()
        frame = feature_pipeline.materialize_ml_features(
            frame,
            include_targets=False,
            include_spatial=True,
            dtype="float32",
        )
        logger.info(
            "Materialized %d inference window rows (%d cols) in %.1f ms.",
            len(frame),
            frame.shape[1],
            (time.perf_counter() - mat_started) * 1000.0,
        )
        df_latest = latest_per_city(frame)
    else:
        df_latest = preview_latest if preview_latest is not None else latest_per_city(frame)

    expected_cities = len(set(cities))
    present_cities = int(df_latest["city"].nunique())
    df_latest.attrs["expected_cities"] = expected_cities
    if present_cities < expected_cities:
        missing_cities = sorted(set(cities) - set(df_latest["city"].unique()))
        preview = ", ".join(missing_cities[:5])
        if len(missing_cities) > 5:
            preview = f"{preview} (+{len(missing_cities) - 5} more)"
        tail_warning = (
            f"{len(missing_cities)}/{expected_cities} registered cities silent "
            f"in last {window_hours}h ({preview})"
        )
        logger.warning("Feature tail coverage is short: %s.", tail_warning)
        print(f"::warning title=Feature tail coverage::{tail_warning}", file=sys.stderr)

    logger.info(
        "Loaded latest features for %d/%d cities from %d tail rows in %.1f ms.",
        present_cities,
        expected_cities,
        len(docs),
        (time.perf_counter() - started) * 1000.0,
    )
    return df_latest


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------


def output_schema_columns() -> list[str]:
    """Exact write-column names, in write order, for ``weather_predictions``.

    Pure and importable without a database connection; the CI output-schema
    guard imports this and asserts the contract verbatim.
    """
    return [
        "_id",
        "city",
        "source_timestamp",
        "prediction_timestamp",
        "predicted_temperature",
        "predicted_rain",
        "observed_temperature",
        "horizon_hours",
        "temp_model_name",
        "temp_model_version",
        "rain_model_name",
        "rain_model_version",
        "temp_lower",
        "temp_upper",
        "interval_level",
    ]


def utc_epoch_seconds(value) -> int | None:
    """Epoch seconds for a datetime-like *value*, pinned to UTC; None stays None.

    A naive value (pandas' default for a TIMESTAMP read back from Mongo) is
    *defined* to be UTC, so the resulting key never depends on the process
    ``TZ``.  This is the guarantee the Spark job had via
    ``F.to_utc_timestamp``: a timezone change must not mint a new prediction
    ``_id`` for the same observation (that would re-insert rows).
    """
    if value is None:
        return None
    timestamp = pd.Timestamp(value)
    if timestamp is pd.NaT or pd.isna(timestamp):
        return None
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return int(timestamp.timestamp())


def prediction_id(city: str, epoch_seconds, horizon: int) -> str:
    """Stable prediction ``_id``: ``{city}_{utc_epoch(source_timestamp)}_{h}h``."""
    epoch = "" if epoch_seconds is None else int(epoch_seconds)
    return f"{city}_{epoch}_{horizon}h"


def build_output_df(
    pred_df: pd.DataFrame,
    temp_meta: dict | None = None,
    rain_meta: dict | None = None,
    horizon=None,
) -> pd.DataFrame:
    """Add the additive interval columns and project the final write schema.

    ``temp_lower`` / ``temp_upper`` / ``interval_level`` come from the loaded
    temperature model's ``interval`` registry block; all three are null when the
    model carries no interval (legacy document) or no temperature model loaded.
    ``horizon`` drives ``horizon_hours`` and the ``_id`` suffix; it defaults to
    the first configured horizon for callers that build a single horizon.
    """
    if horizon is None:
        horizon = FEATURES_CONFIG["target_horizons"][0]
    temp_meta = temp_meta or {}
    rain_meta = rain_meta or {}

    interval = temp_meta.get("interval") or {}
    lower = interval.get("lower_offset")
    upper = interval.get("upper_offset")
    level = interval.get("level")

    predicted = pred_df["predicted_temperature"]
    has_per_row_bounds = (
        "temp_lower" in pred_df.columns
        and "temp_upper" in pred_df.columns
        and "interval_level" in pred_df.columns
        and pred_df["temp_lower"].notna().any()
        and pred_df["temp_upper"].notna().any()
    )
    if has_per_row_bounds:
        temp_lower = pd.to_numeric(pred_df["temp_lower"], errors="coerce")
        temp_upper = pd.to_numeric(pred_df["temp_upper"], errors="coerce")
        interval_level = pd.to_numeric(pred_df["interval_level"], errors="coerce").to_numpy()
    elif lower is not None and upper is not None and level is not None:
        temp_lower = predicted + float(lower)
        temp_upper = predicted + float(upper)
        interval_level = float(level)
    else:
        temp_lower = pd.Series(float("nan"), index=pred_df.index, dtype=float)
        temp_upper = pd.Series(float("nan"), index=pred_df.index, dtype=float)
        interval_level = float("nan")

    epochs = [utc_epoch_seconds(value) for value in pred_df["timestamp"]]
    prediction_timestamp = datetime.now(timezone.utc)

    result = pd.DataFrame(
        {
            "_id": [
                prediction_id(city, epoch, horizon) for city, epoch in zip(pred_df["city"], epochs)
            ],
            "city": pred_df["city"].to_numpy(),
            "source_timestamp": pred_df["timestamp"].to_numpy(),
            "prediction_timestamp": prediction_timestamp,
            "predicted_temperature": predicted.to_numpy(),
            "predicted_rain": pred_df["predicted_rain"].to_numpy(),
            "observed_temperature": pred_df["temperature"].to_numpy(),
            "horizon_hours": horizon,
            "temp_model_name": temp_meta.get("model_name", "unknown"),
            "temp_model_version": temp_meta.get("version", "unknown"),
            "rain_model_name": rain_meta.get("model_name", "unknown"),
            "rain_model_version": rain_meta.get("version", "unknown"),
            "temp_lower": temp_lower.to_numpy(),
            "temp_upper": temp_upper.to_numpy(),
            "interval_level": interval_level,
        },
        index=pred_df.index,
    )
    return result[output_schema_columns()]


def _positive_proba(model, X) -> np.ndarray:
    """P(rain) from ``predict_proba``, tolerating single-class dry-summer fits."""
    proba = np.asarray(model.predict_proba(X), dtype=float)
    if proba.ndim == 1:
        return proba
    if proba.shape[1] == 1:
        classes = getattr(model, "classes_", None)
        pos = float(classes[0]) if classes is not None and len(classes) else 0.0
        return np.full(len(X), pos, dtype=float)
    classes = getattr(model, "classes_", None)
    if classes is not None:
        for idx, cls in enumerate(classes):
            if float(cls) == 1.0:
                return proba[:, idx]
    return proba[:, 1]


def _feature_matrix(payload: dict, frame: pd.DataFrame) -> pd.DataFrame:
    """Build the float32 feature matrix matching the artifact's feature order."""
    features = list(payload.get("features") or [])
    missing = [column for column in features if column not in frame.columns]
    matrix = pd.DataFrame(
        {
            column: (
                pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=np.float32)
                if column in frame.columns
                else np.full(len(frame), np.nan, dtype=np.float32)
            )
            for column in features
        },
        index=frame.index,
    )
    if missing:
        logger.warning(
            "Artifact needs feature column(s) absent from %s: %s; passing NaN to model.",
            FEATURES_COLLECTION,
            ", ".join(missing),
        )
    return matrix


def _imputer_statistics(pipeline):
    """Extract imputer ``statistics_`` from a Pipeline or ResidualBlendRegressor, if any."""
    named_steps = getattr(pipeline, "named_steps", None)
    if isinstance(named_steps, dict):
        imputer = named_steps.get("imputer")
        stats = getattr(imputer, "statistics_", None)
        if stats is not None:
            return stats
    linear = getattr(pipeline, "linear", None)
    if linear is not None:
        return _imputer_statistics(linear)
    return None


def _baseline_values(
    frame: pd.DataFrame,
    baseline_col: str,
    pipeline,
    features: list[str],
    *,
    baseline_median: float | None = None,
) -> np.ndarray:
    """Extract numeric baseline values for residual reconstruction, imputing NaNs if needed."""
    if baseline_col in frame.columns:
        baseline = pd.to_numeric(frame[baseline_col], errors="coerce").to_numpy(dtype=float)
    else:
        baseline = np.full(len(frame), np.nan, dtype=float)

    if np.isnan(baseline).any():
        statistics = _imputer_statistics(pipeline)
        if statistics is not None and baseline_col in features:
            idx = features.index(baseline_col)
            if idx < len(statistics) and np.isfinite(statistics[idx]):
                baseline = np.where(np.isnan(baseline), float(statistics[idx]), baseline)
        if (
            np.isnan(baseline).any()
            and baseline_median is not None
            and np.isfinite(baseline_median)
        ):
            baseline = np.where(np.isnan(baseline), float(baseline_median), baseline)
    return baseline


def _predict(payload: dict, frame: pd.DataFrame) -> pd.Series:
    """Score *frame* with one artifact payload; NaN inputs are the pipeline's job.

    Supports both legacy absolute temperature models (no ``target_mode`` or
    ``target_mode == "absolute"``) and residual temperature models
    (``target_mode == "residual"``, reconstructing ``T_hat = T(t) + delta_T``),
    including single-estimator pipelines and ``ResidualBlendRegressor`` payloads.
    """
    features = list(payload.get("features") or [])
    matrix = _feature_matrix(payload, frame)
    pipeline = payload["pipeline"]
    if payload.get("kind") == "rain" and hasattr(pipeline, "predict_proba"):
        predictions = _positive_proba(pipeline, matrix)
    else:
        predictions = np.asarray(pipeline.predict(matrix), dtype=float)
        if payload.get("target_mode") == "residual":
            baseline_col = payload.get("baseline_feature") or "temperature"
            baseline = _baseline_values(
                frame,
                baseline_col,
                pipeline,
                features,
                baseline_median=payload.get("baseline_median"),
            )
            predictions = baseline + predictions
    return pd.Series(predictions, index=frame.index, dtype=float)


def _predict_intervals(
    payload: dict, frame: pd.DataFrame, predicted: pd.Series
) -> tuple[pd.Series, pd.Series, float] | None:
    """Compute per-row heteroscedastic CQR intervals when bundled in *payload*."""
    qm = payload.get("quantile_models")
    if not isinstance(qm, dict):
        return None
    q_lo = qm.get("q_lo")
    q_hi = qm.get("q_hi")
    q_cal = qm.get("q_cal")
    level = qm.get("level")
    if q_lo is None or q_hi is None or q_cal is None or level is None:
        return None

    features = list(payload.get("features") or [])
    matrix = _feature_matrix(payload, frame)
    lo_raw = np.asarray(q_lo.predict(matrix), dtype=float)
    hi_raw = np.asarray(q_hi.predict(matrix), dtype=float)
    if payload.get("target_mode") == "residual":
        baseline_col = payload.get("baseline_feature") or "temperature"
        baseline = _baseline_values(
            frame,
            baseline_col,
            payload["pipeline"],
            features,
            baseline_median=payload.get("baseline_median"),
        )
        lo_raw = baseline + lo_raw
        hi_raw = baseline + hi_raw

    lo_raw, hi_raw = np.minimum(lo_raw, hi_raw), np.maximum(lo_raw, hi_raw)
    margin = float(q_cal)
    pred_arr = predicted.to_numpy(dtype=float)
    temp_lower = np.minimum(lo_raw - margin, pred_arr)
    temp_upper = np.maximum(hi_raw + margin, pred_arr)
    return (
        pd.Series(temp_lower, index=frame.index, dtype=float),
        pd.Series(temp_upper, index=frame.index, dtype=float),
        float(level),
    )


def run_inference(
    temp_model,
    rain_model,
    df_features: pd.DataFrame,
    temp_meta: dict,
    rain_meta: dict,
    horizon: int,
) -> pd.DataFrame:
    """Apply both artifacts to *df_features* for one *horizon* and return that
    horizon's output rows (not yet written). The caller concatenates every
    horizon's rows into a single upsert write."""

    pred_df = df_features.reindex(columns=list(IDENTITY_COLUMNS)).copy()
    cqr_bounds = None

    if temp_model is not None:
        pred_df["predicted_temperature"] = _predict(temp_model, df_features)
        cqr_bounds = _predict_intervals(temp_model, df_features, pred_df["predicted_temperature"])
        if cqr_bounds is not None:
            pred_df["temp_lower"], pred_df["temp_upper"], pred_df["interval_level"] = cqr_bounds
    else:
        pred_df["predicted_temperature"] = float("nan")

    if rain_model is not None:
        pred_df["predicted_rain"] = _predict(rain_model, df_features)
    else:
        pred_df["predicted_rain"] = float("nan")

    if temp_model is not None and cqr_bounds is None and not (temp_meta or {}).get("interval"):
        logger.warning(
            "Loaded temperature model has no 'interval' block; "
            "temp_lower/temp_upper/interval_level will be null."
        )

    return build_output_df(pred_df, temp_meta, rain_meta, horizon)


def prediction_coverage(
    output: pd.DataFrame,
    df_features: pd.DataFrame,
    *,
    expected_cities: int | None = None,
) -> dict:
    """Counts behind the coverage signal.

    ``available_cities`` is the full expected city population (registry size
    when supplied via *expected_cities* or ``df_features.attrs["expected_cities"]``,
    falling back to distinct cities in *df_features*); ``scored_cities`` is how
    many cities actually survived the model transform into *output*.
    ``oldest_behind_hours`` is how far the oldest scored city's
    ``source_timestamp`` trails the newest one — the staleness signal on its own.
    """
    scored_cities = int(output["city"].nunique())
    feature_cities = int(df_features["city"].nunique())
    if expected_cities is None:
        attr_expected = df_features.attrs.get("expected_cities")
        if isinstance(attr_expected, int) and attr_expected > 0:
            expected_cities = attr_expected
    available_cities = (
        max(feature_cities, int(expected_cities))
        if expected_cities is not None and expected_cities > 0
        else feature_cities
    )

    newest = output["source_timestamp"].max() if not output.empty else None
    oldest = output["source_timestamp"].min() if not output.empty else None
    if oldest is None or newest is None or pd.isna(oldest) or pd.isna(newest):
        oldest = newest = None
        behind = None
    else:
        behind = (newest - oldest).total_seconds() / 3600.0

    return {
        "scored_cities": scored_cities,
        "available_cities": available_cities,
        "oldest_source_timestamp": oldest,
        "newest_source_timestamp": newest,
        "oldest_behind_hours": behind,
    }


def coverage_warning(stats: dict) -> str | None:
    """Warning body when coverage is short or a scored row is stale; else ``None``.

    Fires when fewer than ``COVERAGE_WARN_RATIO`` (90 %) of the available cities
    were scored, or when the oldest scored ``source_timestamp`` trails the newest
    by more than ``STALE_SOURCE_HOURS`` (12 h). Pure: no I/O.
    """
    scored = int(stats.get("scored_cities") or 0)
    available = int(stats.get("available_cities") or 0)
    behind = stats.get("oldest_behind_hours")

    reasons = []
    if available and scored < COVERAGE_WARN_RATIO * available:
        reasons.append(f"scored {scored}/{available} cities")
    if behind is not None and behind > STALE_SOURCE_HOURS:
        reasons.append(f"oldest source_timestamp {behind:.1f} h behind the newest")
    if not reasons:
        return None
    return "; ".join(reasons)


def report_prediction_coverage(
    output: pd.DataFrame,
    df_features: pd.DataFrame,
    *,
    expected_cities: int | None = None,
) -> str | None:
    """Log coverage, print a ``::warning`` annotation when it is short, never raise.

    Always logs ``Scored %d/%d cities`` so a shrunken prediction set is traceable
    in every run. The annotation goes to stderr (the workflow redirects stdout to
    ``$GITHUB_STEP_SUMMARY``; only the step log surfaces it). Returns the warning
    body, or ``None``. Any failure inside the check is logged and swallowed: the
    write must still happen.
    """
    try:
        stats = prediction_coverage(output, df_features, expected_cities=expected_cities)
        logger.info("Scored %d/%d cities", stats["scored_cities"], stats["available_cities"])
        warning = coverage_warning(stats)
    except Exception as exc:  # noqa: BLE001 - a diagnostic must never fail the run
        logger.warning("Prediction coverage check skipped (%s: %s)", type(exc).__name__, exc)
        return None

    if warning:
        logger.warning(
            "Prediction coverage is short: %s (the write still proceeds).",
            warning,
        )
        print(f"::warning title=Prediction coverage::{warning}", file=sys.stderr)
    return warning


def _mongo_value(value):
    """Mongo-safe scalar: pandas/numpy NaN, NaT and inf become None."""
    if value is None or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            return None
        timestamp = value
        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize("UTC")
        else:
            timestamp = timestamp.tz_convert("UTC")
        return timestamp.to_pydatetime()
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return None
        return value
    if hasattr(value, "item"):
        return _mongo_value(value.item())
    return value


def write_predictions(output: pd.DataFrame, db) -> None:
    """Upsert the concatenated prediction rows into ``weather_predictions``.

    One unordered ``bulk_write`` per batch of ``PREDICTION_WRITE_BATCH`` rows,
    each a full-document replace on the deterministic ``_id`` with ``upsert``:
    a retried run replaces the same documents instead of appending duplicates,
    and 70 rows no longer cost 70 Atlas round trips (the hourly step's second
    largest cost after the model downloads).
    """
    collection = db[PREDICTIONS_COLLECTION]
    records = [
        {column: _mongo_value(value) for column, value in row.items()}
        for row in output.to_dict("records")
    ]
    logger.info("Writing %d prediction rows to %s…", len(records), PREDICTIONS_COLLECTION)
    for start in range(0, len(records), PREDICTION_WRITE_BATCH):
        batch = records[start : start + PREDICTION_WRITE_BATCH]
        collection.bulk_write(
            [ReplaceOne({"_id": record["_id"]}, record, upsert=True) for record in batch],
            ordered=False,
        )
    logger.info("Predictions saved successfully.")


# ---------------------------------------------------------------------------
# Shadow A/B
# ---------------------------------------------------------------------------


def _model_predictions(payload: dict, df_features: pd.DataFrame, alias: str) -> pd.DataFrame:
    """Score *df_features* with *payload* and keep ``city``/``timestamp``/``alias``."""
    return pd.DataFrame(
        {
            "city": df_features["city"].to_numpy(),
            "timestamp": df_features["timestamp"].to_numpy(),
            alias: _predict(payload, df_features).to_numpy(),
        }
    )


def _as_utc_datetime(value):
    """UTC-aware ``datetime`` from an epoch or datetime-like value; None stays None."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(int(value), tz=timezone.utc)
    timestamp = pd.Timestamp(value)
    if timestamp is pd.NaT or pd.isna(timestamp):
        return None
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return timestamp.to_pydatetime()


def _as_float(value):
    """Mongo-safe float (NaN/inf and nulls become None)."""
    if value is None:
        return None
    value = float(value)
    if value != value or value in (float("inf"), float("-inf")):
        return None
    return value


def shadow_comparison(
    df_features: pd.DataFrame, production_model: dict, shadow_model: dict, target: str
) -> dict:
    """Compare production and shadow predictions on the SAME feature frame.

    No prediction rows are written. The join is on ``(city, timestamp)`` so a
    model that silently drops rows cannot shift the deltas, and null predictions
    are excluded from both sides.
    """
    production = _model_predictions(production_model, df_features, "pred_production")
    shadow = _model_predictions(shadow_model, df_features, "pred_shadow")

    joined = production.merge(shadow, on=["city", "timestamp"], how="inner")
    joined = joined.dropna(subset=["pred_production", "pred_shadow"])

    n_samples = int(len(joined))
    metrics = {
        "n_samples": n_samples,
        "last_source_timestamp": (
            _as_utc_datetime(joined["timestamp"].max()) if n_samples else None
        ),
    }
    if n_samples == 0:
        metrics["delta_mean"] = None
        metrics["delta_max"] = None
        metrics["disagreement_rate"] = None
    else:
        delta = (joined["pred_shadow"] - joined["pred_production"]).abs()
        metrics["delta_mean"] = delta.mean()
        metrics["delta_max"] = delta.max()
        production_rain = joined["pred_production"] >= SHADOW_RAIN_THRESHOLD
        shadow_rain = joined["pred_shadow"] >= SHADOW_RAIN_THRESHOLD
        metrics["disagreement_rate"] = float((production_rain != shadow_rain).mean())

    if target == "rain":
        metrics["rain_prob_delta_mean"] = _as_float(metrics.pop("delta_mean"))
        metrics["rain_disagreement_rate"] = _as_float(metrics.pop("disagreement_rate"))
        metrics.pop("delta_max")
    else:
        metrics["temp_abs_delta_mean"] = _as_float(metrics.pop("delta_mean"))
        metrics["temp_abs_delta_max"] = _as_float(metrics.pop("delta_max"))
        metrics.pop("disagreement_rate")
    return metrics


def shadow_doc_id(production_id, shadow_id) -> str:
    """Stable ``model_shadow`` ``_id`` — one doc per (production, shadow) pair."""
    return f"{production_id}_{shadow_id}"


def build_shadow_doc(
    production_entry: dict,
    shadow_entry_doc: dict,
    target: str,
    horizon: int,
    metrics: dict,
    updated_at: datetime | None = None,
) -> dict:
    """Registry-shape document for ``model_shadow`` (pure: no Mongo, no I/O)."""
    doc = {
        "_id": shadow_doc_id(production_entry.get("_id"), shadow_entry_doc.get("_id")),
        "target": target,
        "horizon_hours": horizon,
        "production_model_name": production_entry.get("model_name"),
        "production_model_version": production_entry.get("version"),
        "shadow_model_name": shadow_entry_doc.get("model_name"),
        "shadow_model_version": shadow_entry_doc.get("version"),
        "last_source_timestamp": metrics.get("last_source_timestamp"),
        "n_samples": int(metrics.get("n_samples") or 0),
        "updated_at": updated_at or datetime.now(timezone.utc),
    }
    if target == "rain":
        doc["rain_prob_delta_mean"] = metrics.get("rain_prob_delta_mean")
        doc["rain_disagreement_rate"] = metrics.get("rain_disagreement_rate")
    else:
        doc["temp_abs_delta_mean"] = metrics.get("temp_abs_delta_mean")
        doc["temp_abs_delta_max"] = metrics.get("temp_abs_delta_max")
    return doc


def write_shadow(db, doc: dict) -> None:
    """Idempotent write: ``replace_one(_id, upsert=True)`` — a re-run never duplicates."""
    db[SHADOW_COLLECTION].replace_one({"_id": doc["_id"]}, doc, upsert=True)


def run_shadow_ab(
    db,
    fs,
    prefix: str,
    production_model,
    production_entry: dict,
    df_features: pd.DataFrame,
    horizon: int,
    target: str,
) -> dict | None:
    """Score the shadow challenger and upsert its A/B doc; never raises.

    Skipped (returns None) when there is no production model, no staged
    challenger, no comparable rows, or the challenger cannot be loaded/run: a
    shadow fault must never fail inference.
    """
    if production_model is None or not production_entry:
        return None
    if production_entry.get("stage") != STAGE_PRODUCTION:
        return None

    try:
        challenger = shadow_entry(db, prefix, production_entry)
        if challenger is None or not challenger.get("gridfs_file_id"):
            return None
        if challenger.get("artifact_format") != ARTIFACT_FORMAT:
            _warn_unsupported_artifact(challenger, prefix)
            return None

        shadow_model = load_model_entry(fs, challenger)
        metrics = shadow_comparison(df_features, production_model, shadow_model, target)
        if metrics["n_samples"] == 0:
            logger.info("Shadow A/B '%s' skipped: no comparable rows for %sh.", prefix, horizon)
            return None

        doc = build_shadow_doc(production_entry, challenger, target, horizon, metrics)
        run_with_mongo_retries(
            lambda: write_shadow(db, doc),
            label=f"write shadow A/B {doc['_id']}",
        )
        logger.info(
            "Shadow A/B '%s': production=%s shadow=%s n=%d",
            doc["_id"],
            doc["production_model_version"],
            doc["shadow_model_version"],
            doc["n_samples"],
        )
        return doc
    except Exception as exc:
        logger.warning("Shadow A/B for '%s' skipped after %s: %s", prefix, type(exc).__name__, exc)
        return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    uri = mongo_uri()
    if not uri:
        raise RuntimeError("MONGO_URI environment variable is not set.")

    client = MongoClient(uri)
    db = client[DB_NAME]
    fs = GridFS(db)

    try:
        horizons = FEATURES_CONFIG["target_horizons"]

        # Models are resolved first: their payloads declare the feature columns
        # the one projected read must include.
        selected: list[tuple] = []
        needed_columns: set[str] = set()

        # Ten artifacts from GridFS, one round trip each: fetch them
        # concurrently. `fs.get` is per-call (its own GridOut), so the threads
        # never share a cursor; the retries and the selection order are the same.
        prefixes = [
            f"{kind}_prediction_{horizon}h" for horizon in horizons for kind in ("temp", "rain")
        ]

        def _load(prefix: str):
            return prefix, run_with_mongo_retries(
                lambda: load_latest_model(db, fs, prefix), label=f"load {prefix} model"
            )

        with ThreadPoolExecutor(max_workers=min(5, len(prefixes))) as pool:
            loaded = dict(pool.map(_load, prefixes))

        for horizon in horizons:
            temp_model, temp_meta = loaded[f"temp_prediction_{horizon}h"]
            rain_model, rain_meta = loaded[f"rain_prediction_{horizon}h"]

            if temp_model is None and rain_model is None:
                # A missing horizon is skipped, never fatal: the remaining
                # horizons still produce predictions.
                logger.warning(
                    "No trained models found for horizon %sh. Skipping this horizon.",
                    horizon,
                )
                continue

            for payload in (temp_model, rain_model):
                if payload is not None:
                    needed_columns.update(payload.get("features") or ())
                    if payload.get("baseline_feature"):
                        needed_columns.add(payload["baseline_feature"])

            selected.append((horizon, temp_model, temp_meta, rain_model, rain_meta))

        if not selected:
            logger.warning("No horizon produced predictions. Run pipeline.train first.")
            return

        df_features = run_with_mongo_retries(
            lambda: load_latest_features(db, needed_columns),
            label="load latest features",
        )
        if df_features.empty:
            logger.warning("No feature rows found in %s. Nothing to predict.", FEATURES_COLLECTION)
            return

        outputs = []
        shadow_jobs: list[tuple] = []
        for horizon, temp_model, temp_meta, rain_model, rain_meta in selected:
            outputs.append(
                run_inference(
                    temp_model,
                    rain_model,
                    df_features,
                    temp_meta or {},
                    rain_meta or {},
                    horizon,
                )
            )

            # Shadow A/B (M5) candidates, deferred until after the prediction
            # write so the A/B can never delay the critical path. It runs only
            # when a real production model was selected — never on the staging
            # fallback.
            for target, prefix, prod_model, prod_meta in (
                ("temperature", f"temp_prediction_{horizon}h", temp_model, temp_meta),
                ("rain", f"rain_prediction_{horizon}h", rain_model, rain_meta),
            ):
                if not prod_meta or prod_meta.get("stage") != STAGE_PRODUCTION:
                    continue
                if prod_model is None:
                    continue
                shadow_jobs.append((target, prefix, prod_model, prod_meta, horizon))

        output = pd.concat(outputs, ignore_index=True)

        # Coverage signal (never fatal): a shrunken prediction set is logged and
        # annotated before the write, which still happens.
        report_prediction_coverage(
            output,
            df_features,
            expected_cities=df_features.attrs.get("expected_cities"),
        )

        # Retrying this write cannot duplicate rows: it is an idempotent upsert
        # keyed on _id, so a re-run replaces the same documents instead of
        # appending.
        run_with_mongo_retries(
            lambda: write_predictions(output, db),
            label="write predictions",
        )

        # Shadow A/B (M5): bounded to one doc per (production, shadow) pair,
        # scored on the SAME feature frame, and never fatal — run_shadow_ab logs
        # and skips on any fault.
        for target, prefix, prod_model, prod_meta, horizon in shadow_jobs:
            run_shadow_ab(
                db,
                fs,
                prefix,
                prod_model,
                prod_meta,
                df_features,
                horizon,
                target,
            )

    except Exception as exc:
        logger.error("Inference job failed: %s", exc)
        raise
    finally:
        client.close()


if __name__ == "__main__":
    main()
