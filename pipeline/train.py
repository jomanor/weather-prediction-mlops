"""
pipeline/train.py
=================
Training stage: fits the temperature and rain models for every configured
horizon and publishes them. Pandas + scikit-learn port of
``spark/spark-jobs/ml_training.py`` (Batch E drops Spark); the MongoDB document
shapes, ``_id`` keys, metric/diagnostics *fields* and retention behaviour are
unchanged, so the API and ``scripts/pipeline_summary.py`` keep reading the same
registry contract. The one metric definition that moved is the rain skill's
reference forecast: it is the climatological base rate, not persistence (see
``_climatology_brier``); the registry fields themselves are the same.

Canonical model store
---------------------
- **GridFS holds the artifact.** ``save_model`` joblib-serialises the fitted
  sklearn ``Pipeline`` into GridFS and records the file's ``_id`` as
  ``gridfs_file_id``. ``pipeline/inference.py`` loads the model from there.
- **``model_registry`` holds the metadata.** One document per trained model
  (``metrics``, ``interval``, ``diagnostics``, ``split``, ``data_snapshot``,
  ``params``, ``feature_importance``, ``commit``, ``stage``) — it is the only
  source of lineage and prediction-interval information, and the backend's
  ``/api/models`` reads it directly. Promotion (staging -> production) is a
  field on that document; see ``docs/model-lifecycle.md``.
- **MLflow is optional and experimental.** A training run logs to MLflow only
  when ``MLFLOW_TRACKING_URI`` is set. The import is lazy (inside
  ``_log_to_mlflow``), so this module imports and trains with ``mlflow``
  uninstalled, and a failed MLflow log is a warning, never a failed run: the
  GridFS artifact and the registry document are already durable at that point.
  MLflow is never the system of record — the CI file store is ephemeral and
  carries no lineage (see ``docs/model-lifecycle.md``).

Run it with ``python -m pipeline.train``.
"""

from __future__ import annotations

import itertools
import json
import logging
import math
import os
import platform
import resource
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from bson import ObjectId
from gridfs import GridFS
from joblib import parallel_backend
from pymongo import MongoClient
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.metaestimators import available_if
from threadpoolctl import threadpool_limits

from pipeline import artifacts, drift, features
from pipeline.blending import ResidualBlendRegressor, solve_convex_blend_weight
from pipeline.mongo_retry import run_with_mongo_retries
from pipeline.settings import (
    ARTIFACT_FORMAT,
    DB_NAME,
    FEATURES_COLLECTION,
    FEATURES_CONFIG,
    ML_CONFIG,
    REGISTRY_COLLECTION,
    TRAIN_WINDOW_DAYS,
    mongo_uri,
)

logger = logging.getLogger(__name__)

#: Streaming batch size for ``weather_features`` MongoDB reads (avoids ~800 MiB
#: transient Python dict-list spikes at 54 cities x 180d).
FEATURE_LOAD_BATCH_SIZE = 10_000

#: Per-thread CPU budget set by ``main()`` when running ``temp || rain`` in
#: parallel so two concurrent branches never oversubscribe a 4-vCPU runner.
_THREAD_STATE = threading.local()


def _current_cpu_budget() -> int | None:
    return getattr(_THREAD_STATE, "cpu_budget", None)


def _peak_rss_mib() -> float:
    """Process peak RSS in MiB (Linux ``ru_maxrss`` is reported in KiB)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024.0 * 1024.0) if platform.system() == "Darwin" else rss / 1024.0


# ---------------------------------------------------------------------------
# Feature loading + ML frame preparation
# ---------------------------------------------------------------------------


def _chunked_features_frame(collection) -> pd.DataFrame:
    """Stream ``weather_features`` in 10k-doc batches directly into ``float32``."""
    cursor = collection.find({}, {"_id": 0})
    if hasattr(cursor, "batch_size"):
        cursor = cursor.batch_size(FEATURE_LOAD_BATCH_SIZE)

    iterator = iter(cursor)
    chunks: list[pd.DataFrame] = []
    while True:
        batch = list(itertools.islice(iterator, FEATURE_LOAD_BATCH_SIZE))
        if not batch:
            break
        chunk = pd.DataFrame(batch)
        for col in chunk.columns:
            if pd.api.types.is_float_dtype(chunk[col]):
                chunk[col] = chunk[col].astype(np.float32)
        chunks.append(chunk)

    if not chunks:
        return pd.DataFrame()
    if len(chunks) == 1:
        return chunks[0]
    return pd.concat(chunks, ignore_index=True)


def _needs_feature_materialization(frame: pd.DataFrame) -> bool:
    """True when *frame* holds compact or mixed wide+compact docs needing ML materialization."""
    horizons = FEATURES_CONFIG["target_horizons"]
    has_base_telemetry = {"humidity", "wind_speed"}.issubset(frame.columns) and (
        "pressure" in frame.columns or "pressure_msl" in frame.columns
    )
    missing_targets = any(
        f"target_temp_{h}h" not in frame.columns or f"target_will_rain_{h}h" not in frame.columns
        for h in horizons
    )
    missing_derived = any(
        col not in frame.columns
        for col in ("solar_elev", "temperature_lag_1h", "hour_sin", "vpd", "upwind_temp_diff")
    )
    if has_base_telemetry and (missing_targets or missing_derived):
        return True
    if has_base_telemetry:
        # Mixed legacy-wide + compact frames expose derived/target column names from
        # older wide docs while newer compact docs carry NaNs on non-tail rows.
        if frame["hour_sin"].isna().any():
            return True
        if {"latitude", "longitude"}.issubset(frame.columns):
            has_coords = frame["latitude"].notna() & frame["longitude"].notna()
            if (has_coords & frame["solar_elev"].isna()).any():
                return True

        ts = pd.to_datetime(frame["timestamp"], utc=True, format="mixed")
        city_max_ts = ts.groupby(frame["city"]).transform("max")
        city_min_ts = ts.groupby(frame["city"]).transform("min")

        non_head = ts >= (city_min_ts + pd.Timedelta(hours=1))
        if (non_head & frame["temperature_lag_1h"].isna()).any():
            return True

        for h in horizons:
            non_tail = ts <= (city_max_ts - pd.Timedelta(hours=int(h)))
            for target_col in (f"target_temp_{h}h", f"target_will_rain_{h}h"):
                if (non_tail & frame[target_col].isna()).any():
                    return True

    return bool(missing_targets and "rain" in frame.columns)


def load_features(db, *, materialize: bool = True) -> pd.DataFrame:
    """Read ``weather_features`` in float32 chunks, deduplicate, and materialize ML features.

    Supports both the new 26-field compact base ``weather_features`` schema and
    legacy wide feature tables seamlessly. Pre-supplied ``target_*`` columns in
    synthetic test fixtures are preserved without overwriting.
    """
    started = time.perf_counter()
    frame = _chunked_features_frame(db[FEATURES_COLLECTION])
    if frame.empty:
        raise ValueError(f"{FEATURES_COLLECTION} returned no documents; nothing to train on.")
    frame = frame.dropna(subset=["city", "timestamp", "temperature"])

    # An overlapping scheduled run can write the same city+hour twice; keep one
    # observation per (city, timestamp).
    frame = frame.drop_duplicates(subset=["city", "timestamp"], keep="first")
    if frame.empty:
        raise ValueError(
            f"{FEATURES_COLLECTION} has no complete observation rows; nothing to train."
        )

    # Optional read window (``PIPELINE_TRAIN_WINDOW_DAYS``). Keep 48 h of
    # pre-window slack before materializing lags/rolling, then trim cleanly to
    # the exact cutoff so the window's leading rows have full rolling history.
    window_days = TRAIN_WINDOW_DAYS
    window_cutoff = None
    if window_days:
        ts = pd.to_datetime(frame["timestamp"], utc=True, format="mixed")
        window_cutoff = ts.max() - pd.Timedelta(days=window_days)
        slack_cutoff = window_cutoff - pd.Timedelta(hours=48)
        frame = frame[ts > slack_cutoff]
        if frame.empty:
            raise ValueError(
                f"TRAIN_WINDOW_DAYS={window_days} left no rows in {FEATURES_COLLECTION}."
            )

    if materialize and _needs_feature_materialization(frame):
        mat_started = time.perf_counter()
        frame = features.materialize_ml_features(
            frame,
            include_targets=True,
            include_spatial=True,
            preserve_existing_targets=True,
            dtype="float32",
        )
        logger.info(
            "Materialized %d x %d float32 ML features in %.2fs (peak RSS %.1f MiB).",
            len(frame),
            frame.shape[1],
            time.perf_counter() - mat_started,
            _peak_rss_mib(),
        )

    if window_cutoff is not None:
        ts = pd.to_datetime(frame["timestamp"], utc=True, format="mixed")
        frame = frame[ts > window_cutoff]
        if frame.empty:
            raise ValueError(
                f"TRAIN_WINDOW_DAYS={window_days} left no rows in {FEATURES_COLLECTION}."
            )
        print(
            f"Training window: last {window_days} days "
            f"({len(frame)} rows, since {window_cutoff.isoformat()})"
        )

    logger.info(
        "Loaded %d training rows (%d cols) in %.2fs (peak RSS %.1f MiB).",
        len(frame),
        frame.shape[1],
        time.perf_counter() - started,
        _peak_rss_mib(),
    )
    return frame


def prepare_features_for_ml(df: pd.DataFrame, target_col: str, horizon: int = 1) -> list[str]:
    """Return the feature columns the estimator may consume for *target_col*.

    ``city``/``timestamp``/the weather text columns and the target itself are
    excluded, plus **every** column starting with ``target_``: a future-horizon
    label (e.g. ``target_temp_3h``) is numeric, ~always present, and would
    otherwise survive the 50%-presence filter and leak the actual future
    temperature into the features — and the newest feature row has all of them
    null, so the imputer would have to invent them at inference time.
    """
    target_temp_col = f"target_temp_{horizon}h"
    target_rain_col = f"target_will_rain_{horizon}h"

    exclude_cols = {
        "city",
        "timestamp",
        "weather_main",
        "weather_description",
        target_col,
        target_temp_col,
        target_rain_col,
    }
    exclude_cols.update(c for c in df.columns if c.startswith("target_"))

    # Text, arrays and booleans are equally unusable as features, so keep only
    # the numeric columns the scaler can actually accept.
    feature_cols = [
        col
        for col in df.columns
        if col not in exclude_cols
        and pd.api.types.is_numeric_dtype(df[col])
        and not pd.api.types.is_bool_dtype(df[col])
    ]

    # A column that is empty in most rows costs every row it touches: the
    # imputer would fill it with a median computed from a sliver of the history,
    # so the feature carries almost nothing. cloud_coverage, for instance, is
    # written only by the older generation of feature documents and is null in
    # 93% of them, so keeping it would add a fabricated signal.
    total = len(df)
    feature_cols = [c for c in feature_cols if int(df[c].notna().sum()) >= total * 0.5]
    if not feature_cols:
        raise ValueError("No usable feature columns: every numeric column is mostly null.")
    return feature_cols


# ---------------------------------------------------------------------------
# Temporal split + honest-metric helpers
# ---------------------------------------------------------------------------


def _iso(value):
    """Convert a NumPy datetime64 / pandas Timestamp / datetime to ISO-8601."""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, np.datetime64):
        value = None if np.isnat(value) else pd.Timestamp(value)
    if value is None or pd.isna(value):
        return None
    return value.isoformat()


#: Default purge gap (hours) enforced across train/val and val/test boundaries
#: so 24h-horizon targets never leak future labels across temporal splits.
DEFAULT_PURGE_HOURS = 24

#: Minimum rows required to fit heteroscedastic CQR quantile regressors cleanly;
#: smaller frames fall back to split-conformal residual calibration on val_df.
MIN_CQR_TRAIN_ROWS = 30
MIN_CQR_VAL_ROWS = 10

#: Minimum validation rows and per-class samples to fit Platt/isotonic rain calibration.
MIN_RAIN_CAL_VAL_ROWS = 6
MIN_RAIN_CAL_CLASS_SAMPLES = 2
ISOTONIC_MIN_POSITIVES = 500


class TrainingResult(tuple):
    """8-element trainer return tuple with additive calibration & lineage attributes.

    Preserves full positional unpacking compatibility with ``train.main``,
    ``scripts/compare_train_windows.py`` (``result[3]``), and existing tests,
    while carrying P1 calibration, target_mode, CQR quantile models and
    reference distributions cleanly to ``save_model``.
    """

    calibration: dict | None = None
    target_mode: str = "absolute"
    quantile_models: dict | None = None
    reference_distribution: dict | None = None
    training_duration_seconds: float | None = None
    baseline_median: float | None = None

    def __new__(
        cls,
        items,
        *,
        calibration: dict | None = None,
        target_mode: str = "absolute",
        quantile_models: dict | None = None,
        reference_distribution: dict | None = None,
        training_duration_seconds: float | None = None,
        baseline_median: float | None = None,
    ):
        instance = super().__new__(cls, items)
        instance.calibration = calibration
        instance.target_mode = target_mode
        instance.quantile_models = quantile_models
        instance.reference_distribution = reference_distribution
        instance.training_duration_seconds = training_duration_seconds
        instance.baseline_median = baseline_median
        return instance


def temporal_split(
    df: pd.DataFrame,
    *,
    purge_hours: int | None = DEFAULT_PURGE_HOURS,
    horizon: int | None = None,
):
    """Split *df* chronologically by ``timestamp`` with a purge gap at boundaries.

    The cut is made on distinct timestamps at the cumulative train/val ratios
    from ``ML_CONFIG["data_split"]``. A purge gap (default 24h, covering the
    longest forecast horizon) removes the trailing ``purge_hours`` before ``b1``
    (val start) and before ``b2`` (test start) so forward targets ``T(t + h)``
    never overlap into the next split. When a tiny synthetic frame is too short
    for the requested purge gap, it steps down to ``horizon`` (if supplied) and
    then ``0`` with a warning so unit fixtures remain splittable.

    Falls back to a seeded row shuffle when the frame carries fewer than 3
    distinct timestamps (there is no meaningful time ordering to cut on).
    """
    split_config = ML_CONFIG["data_split"]
    train_ratio = split_config["train"]
    val_ratio = split_config["validation"]
    seed = split_config["seed"]
    kind = split_config.get("kind", "random")

    def _random_fallback():
        order = np.random.default_rng(seed).permutation(len(df))
        n_train = int(len(df) * train_ratio)
        n_val = int(len(df) * (train_ratio + val_ratio))
        return (
            df.iloc[order[:n_train]],
            df.iloc[order[n_train:n_val]],
            df.iloc[order[n_val:]],
            {
                "kind": "random",
                "train_end": None,
                "val_end": None,
                "test_start": None,
            },
        )

    if kind != "temporal":
        return _random_fallback()

    ts = pd.to_datetime(df["timestamp"])
    ts_sorted = np.sort(pd.unique(ts.dropna()))
    if len(ts_sorted) < 3:
        return _random_fallback()

    n = len(ts_sorted)
    b1 = pd.Timestamp(ts_sorted[int(n * train_ratio)])
    b2 = pd.Timestamp(ts_sorted[int(n * (train_ratio + val_ratio))])

    if purge_hours is None:
        requested_purge = (
            max(DEFAULT_PURGE_HOURS, int(horizon)) if horizon is not None else DEFAULT_PURGE_HOURS
        )
    else:
        requested_purge = max(0, int(purge_hours))

    candidates_purge = [requested_purge]
    if horizon is not None and 0 < int(horizon) < requested_purge:
        candidates_purge.append(int(horizon))
    if 0 not in candidates_purge:
        candidates_purge.append(0)

    train_df = df.iloc[0:0]
    val_df = df.iloc[0:0]
    test_df = df[ts >= b2]
    effective_purge = 0

    for gap_hours in candidates_purge:
        gap = timedelta(hours=gap_hours)
        cand_train = df[ts < b1 - gap]
        cand_val = df[(ts >= b1) & (ts < b2 - gap)]
        if not cand_train.empty and not cand_val.empty and not test_df.empty:
            train_df = cand_train
            val_df = cand_val
            effective_purge = gap_hours
            break

    if effective_purge < requested_purge:
        logger.warning(
            "Dataset span too short for %dh purge gap; fell back to %dh purge.",
            requested_purge,
            effective_purge,
        )

    return (
        train_df,
        val_df,
        test_df,
        {
            "kind": "temporal",
            "train_end": _iso(train_df["timestamp"].max()),
            "val_start": _iso(val_df["timestamp"].min()),
            "val_end": _iso(val_df["timestamp"].max()),
            "test_start": _iso(b2),
            "purge_hours": int(effective_purge),
        },
    )


def _build_data_snapshot(df: pd.DataFrame, feature_cols) -> dict:
    """Rows / time range / city count / feature list of the training frame."""
    return {
        "rows": int(len(df)),
        "from": _iso(df["timestamp"].min()),
        "to": _iso(df["timestamp"].max()),
        "cities": int(df["city"].nunique()),
        "features": list(feature_cols),
    }


def _persistence_rmse(df, target_col, observed_col="temperature"):
    """RMSE of the persistence baseline (prediction = current observed value)."""
    error = df[target_col].to_numpy(dtype=float) - df[observed_col].to_numpy(dtype=float)
    return float(np.sqrt(np.mean(error**2)))


def _climatology_rmse(df, test_df, target_col, city_col="city", observed_col="temperature"):
    """RMSE of the per-city train-window mean applied to the test frame.

    A test city absent from the train frame gets no city mean; its residual is
    null and ``np.nanmean`` drops it, so the climatology RMSE is computed only
    over test cities present in the training window.
    """
    city_means = df.groupby(city_col)[observed_col].mean()
    climatology = test_df[city_col].map(city_means)
    error = test_df[target_col].to_numpy(dtype=float) - climatology.to_numpy(dtype=float)
    return float(np.sqrt(np.nanmean(error**2)))


def _brier_score(df, prob, target_col):
    """Brier score: mean squared error of a probability column vs the binary
    target. ``prob`` is a probability Series/array in [0, 1]."""
    prob = np.asarray(prob, dtype=float)
    target = df[target_col].to_numpy(dtype=float)
    return float(np.mean((prob - target) ** 2))


def _persistence_brier(df, rain_col, target_col):
    """Brier score of the persistence baseline: predict "will rain" = "it is
    raining now" (current ``rain`` > 0), matching the target definition in the
    feature stage.

    Reported as a diagnostic only. It is not the reference of ``skill_score``:
    a 0/1 forecast is a badly calibrated probability for a rare event, so it is
    not comparable with the model's Brier under a proper-score skill (see
    :func:`_climatology_brier`).
    """
    persist = (df[rain_col].to_numpy(dtype=float) > 0).astype(float)
    target = df[target_col].to_numpy(dtype=float)
    return float(np.mean((persist - target) ** 2))


def _prevalence(df, target_col):
    """Positive rate of the binary target."""
    return float(df[target_col].mean())


def _climatology_brier(prevalence):
    """Brier score of the constant climatological forecast ``P(rain) = prevalence``.

    For a constant probability ``p`` the mean squared error against a 0/1 target
    is exactly ``p * (1 - p)``. That is the reference the Brier skill score is
    defined with (``BSS = 1 - BS / BS_climatology``), and the rain counterpart of
    :func:`_climatology_rmse` for temperature.

    ``persistence_brier`` is **not** that reference. "It rains now" is a 0/1
    forecast, so on a rare event it claims certainty where the climatology
    claims the base rate, and on this table it scored worse than the base-rate
    forecast at every horizon (h=1: 0.0235 vs 0.0168 on the July window). Using
    it as the denominator made the sign of ``skill_score`` depend on how wet the
    test window happened to be: four walk-forward windows gave -0.250, +0.231,
    -0.041, +0.339, while the climatology reference was stable (+0.004 to
    +0.075). The persistence Brier stays in the metrics as a diagnostic.

    The base rate is the test-window ``prevalence`` (the best constant forecast
    for the verified sample) and it is already stored in the registry, so
    ``skill_score`` stays recomputable from the document alone.
    """
    return float(prevalence) * (1.0 - float(prevalence))


def _skill_score(model_score, baseline_score, reference):
    """``(1 - model/baseline, reference)``; the score is None when the baseline
    is 0, missing, or NaN.

    The caller passes the name of the forecast that *is* the denominator and
    gets it back paired with the score, so the registry cannot store a
    ``skill_reference`` the number was not actually computed against. Every
    target has exactly one reference: ``persistence_rmse`` for temperature and
    humidity, ``climatology_brier`` for rain (see :func:`_climatology_brier`).
    """
    if baseline_score is None or baseline_score == 0.0:
        return None, reference
    if isinstance(baseline_score, float) and math.isnan(baseline_score):
        return None, reference
    return 1.0 - model_score / baseline_score, reference


def _interval_offsets(residuals, level=0.8):
    """p_lower/p_upper offsets of the ``(target - prediction)`` residuals plus
    their coverage.

    Offsets are the (1-level)/2 and 1-(1-level)/2 quantiles of the residuals;
    coverage is the fraction of residuals inside ``[lower_offset,
    upper_offset]``. The empirical (inverted-CDF) quantile is used, matching the
    exact quantile the Spark job requested (``approxQuantile`` with
    relativeError 0). Coverage is **in-sample by design**: the offsets are the
    empirical quantiles of the same residuals they are applied to, so coverage
    is ~``level`` by construction. It is reported as a calibration diagnostic,
    not an out-of-sample guarantee.
    """
    lower_q = (1.0 - level) / 2.0
    upper_q = 1.0 - lower_q
    values = pd.Series(residuals).dropna().to_numpy(dtype=float)
    lo, hi = np.quantile(values, [lower_q, upper_q], method="inverted_cdf")
    total = len(values)
    coverage = 0.0 if total == 0 else float(np.mean((values >= lo) & (values <= hi)))
    return {
        "level": float(level),
        "lower_offset": float(lo),
        "upper_offset": float(hi),
        "coverage": float(coverage),
    }


def _conformal_quantile(scores, level: float = 0.8) -> float:
    """Finite-sample split-conformal quantile at coverage ``level``."""
    values = np.asarray(scores, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0
    n = values.size
    q_level = min(1.0, math.ceil((n + 1) * float(level)) / float(n))
    return float(np.quantile(values, q_level, method="higher"))


def compute_reliability_curve(y_true, y_prob, n_bins: int = 10) -> tuple[float | None, list[dict]]:
    """Compute Expected Calibration Error (ECE) and a 10-bin reliability curve."""
    targets = np.asarray(y_true, dtype=float)
    probs = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    valid = np.isfinite(targets) & np.isfinite(probs)
    targets = targets[valid]
    probs = probs[valid]
    total = int(targets.size)

    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    bins: list[dict] = []
    ece = 0.0
    for idx in range(int(n_bins)):
        lo = float(edges[idx])
        hi = float(edges[idx + 1])
        if idx == int(n_bins) - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        count = int(np.sum(mask))
        if count > 0:
            mean_pred = float(np.mean(probs[mask]))
            frac_pos = float(np.mean(targets[mask]))
            ece += (count / total) * abs(mean_pred - frac_pos)
        else:
            mean_pred = None
            frac_pos = None
        bins.append(
            {
                "bin_lower": round(lo, 4),
                "bin_upper": round(hi, 4),
                "bin_mid": round((lo + hi) / 2.0, 4),
                "mean_pred": mean_pred,
                "frac_pos": frac_pos,
                "n": count,
            }
        )
    return (float(ece) if total > 0 else None), bins


# ---------------------------------------------------------------------------
# M4 diagnostics: slices + drift PSI (Contract 3)
# ---------------------------------------------------------------------------

#: Core numeric features the drift PSI covers. Includes ``pressure_msl`` (sea
#: level pressure, removing 14-city altitude multimodality) alongside legacy
#: physical inputs so offline diagnostics and online drift stay aligned.
DRIFT_FEATURES = (
    "temperature",
    "humidity",
    "pressure_msl",
    "pressure",
    "wind_speed",
    "specific_humidity",
    "precipitation",
)

#: by_hour_of_day emits all 24 local hours; by_rain_bucket all 4 buckets.
HOUR_LABELS = [str(h) for h in range(24)]
RAIN_BUCKET_LABELS = ["dry", "light", "moderate", "heavy"]

#: Rain buckets on observed precipitation (mm): dry <0.1, light 0.1–2,
#: moderate 2–8, heavy >=8.
RAIN_BUCKET_EDGES = [0.1, 2.0, 8.0]


def _to_float(value):
    """Collapse a NumPy scalar to a finite float, or None."""
    if value is None:
        return None
    value = float(value)
    if math.isnan(value) or math.isinf(value):
        return None
    return value


def _grid_config(section: str, horizon: int) -> dict:
    """Param grid for *section*, reduced to one value per parameter (the first)
    for long horizons (``horizon >= ML_CONFIG["long_horizon_from"]``).

    The keys of ``ML_CONFIG``'s grids are already the scikit-learn estimator
    parameter names, so no per-parameter renaming is needed.
    """
    config = ML_CONFIG[section]
    if horizon >= ML_CONFIG["long_horizon_from"]:
        return {name: [values[0]] for name, values in config.items()}
    return config


def _psi_bin_index(value, lo, width, n_bins):
    """Bin index for a PSI histogram, clamped to ``[0, n_bins-1]``.

    Values below ``lo`` (or at/above the last edge) are clamped rather than let
    negative-index wraparound send them to the last bin.
    """
    return max(0, min(int((value - lo) / width), n_bins - 1))


def compute_drift_psi(train_df, test_df, features=None):
    """Quantile-binned Population Stability Index of *test_df* vs *train_df*.

    Uses quantile bin edges derived from ``train_df`` (and physical intensity
    cutpoints for zero-inflated precipitation/rain) via :mod:`pipeline.drift`,
    so altitude-multimodal or outlier-heavy features do not collapse into empty
    bins. A feature is ``None`` when absent, constant, or below 10 finite rows.
    """
    features = list(features if features is not None else DRIFT_FEATURES)
    result = {}
    for col in features:
        if col not in train_df.columns or col not in test_df.columns:
            result[col] = None
            continue
        result[col] = drift.compute_quantile_psi(
            train_df[col].to_numpy(dtype=float, na_value=np.nan),
            test_df[col].to_numpy(dtype=float, na_value=np.nan),
            feature_name=col,
        )
    return result


def _rain_bucket_column(df):
    """Add ``_rain_bucket`` from observed ``precipitation`` (null-safe).

    ``np.digitize`` rather than ``pd.cut``: a categorical's iteration yields the
    float ``NaN`` in some pandas majors and ``None`` in others, and the bucket
    list is written to Mongo, where the two are different values.
    """
    frame = df.copy()
    precipitation = pd.to_numeric(frame["precipitation"], errors="coerce").to_numpy(dtype=float)
    codes = np.digitize(precipitation, RAIN_BUCKET_EDGES, right=False)
    frame["_rain_bucket"] = pd.Series(
        [
            None if math.isnan(value) else RAIN_BUCKET_LABELS[code]
            for value, code in zip(precipitation, codes)
        ],
        index=frame.index,
        dtype=object,
    )
    return frame


def _slice_row(label, n, metrics):
    return {
        "label": str(label),
        "n": n,
        "rmse": _to_float(metrics["rmse"]) if metrics is not None else None,
        "mae": _to_float(metrics["mae"]) if metrics is not None else None,
        "bias": _to_float(metrics["bias"]) if metrics is not None else None,
        "brier": _to_float(metrics["brier"]) if metrics is not None else None,
    }


def _normalize_slice_label(label) -> str:
    """Normalize integer-valued float64 labels (e.g. ``0.0`` -> ``"0"``).

    ``weather_features.hour`` historically round-tripped from MongoDB as
    ``float64`` (``0.0``..``23.0``), which caused ``str(label)`` lookups
    against ``HOUR_LABELS = ["0", ..., "23"]`` to miss all 24 hours.
    """
    if isinstance(label, (int, np.integer)) and not isinstance(label, bool):
        return str(int(label))
    if isinstance(label, (float, np.floating)):
        val = float(label)
        if math.isfinite(val) and val.is_integer():
            return str(int(val))
    return str(label)


def _grouped_slices(test_scored, group_col, value_fn):
    """``{label: (n, metric dict)}`` for every group present in the frame."""
    index = {}
    for label, group in test_scored.groupby(group_col):
        index[_normalize_slice_label(label)] = (int(len(group)), value_fn(group))
    return index


def _temperature_slice_rows(test_scored, group_col, target_col, labels):
    """Temperature slice rows: rmse/mae/bias per group (brier always null).

    *labels* fixes the emitted cardinality (every label is returned, with
    ``n:0`` and nulls when the group has no rows); ``None`` uses the groups
    actually present in the frame.
    """

    def _metrics(group):
        error = group["prediction"].to_numpy(dtype=float) - group[target_col].to_numpy(dtype=float)
        return {
            "rmse": float(np.sqrt(np.mean(error**2))),
            "mae": float(np.mean(np.abs(error))),
            "bias": float(np.mean(error)),
            "brier": None,
        }

    index = _grouped_slices(test_scored, group_col, _metrics)
    if labels is None:
        labels = sorted(index)
    return [_slice_row(label, *index.get(str(label), (0, None))) for label in labels]


def _rain_slice_rows(test_scored, group_col, target_col, labels):
    """Rain slice rows: Brier score per group (rmse/mae/bias always null)."""

    def _metrics(group):
        error = group["probability"].to_numpy(dtype=float) - group[target_col].to_numpy(dtype=float)
        return {
            "rmse": None,
            "mae": None,
            "bias": None,
            "brier": float(np.mean(error**2)),
        }

    index = _grouped_slices(test_scored, group_col, _metrics)
    if labels is None:
        labels = sorted(index)
    return [_slice_row(label, *index.get(str(label), (0, None))) for label in labels]


def build_diagnostics(train_df, test_scored, target_col, kind):
    """M4 diagnostics computed on the temporal test split (``test_scored``).

    ``kind`` selects the metric family: ``"temperature"`` fills rmse/mae/bias
    per slice, ``"rain"`` fills Brier. ``drift_psi`` is the train→test feature
    distribution proxy and is identical for both kinds.
    """
    if kind == "temperature":
        slice_rows = _temperature_slice_rows
    elif kind == "rain":
        slice_rows = _rain_slice_rows
    else:
        raise ValueError(f"unknown diagnostics kind: {kind!r}")

    bucketed = _rain_bucket_column(test_scored)
    # Normalize hour column explicitly so float64 ("0.0"), nullable Int64, int64
    # and string-encoded integer hours all align cleanly to HOUR_LABELS ("0".."23").
    if "hour" in bucketed.columns:
        hour_numeric = pd.to_numeric(bucketed["hour"], errors="coerce")
        bucketed["_hour_key"] = pd.Series(
            [
                None if (pd.isna(v) or not math.isfinite(float(v))) else str(int(round(float(v))))
                for v in hour_numeric
            ],
            index=bucketed.index,
            dtype=object,
        )
    else:
        bucketed["_hour_key"] = pd.Series(None, index=bucketed.index, dtype=object)

    return {
        "by_city": slice_rows(test_scored, "city", target_col, None),
        "by_hour_of_day": slice_rows(bucketed, "_hour_key", target_col, HOUR_LABELS),
        "by_rain_bucket": slice_rows(bucketed, "_rain_bucket", target_col, RAIN_BUCKET_LABELS),
        "drift_psi": compute_drift_psi(train_df, test_scored),
    }


# ---------------------------------------------------------------------------
# Candidate search (imputer -> scaler -> estimator)
# ---------------------------------------------------------------------------

#: (registry algorithm name, estimator class, ``ML_CONFIG`` grid section).
#: The reported ``model_type`` and the artifact's ``features`` list are what
#: inference keys on, so the class name is the algorithm name.
#:
#: ``HistGradientBoosting`` replaces sklearn's exact ``GradientBoosting``: it bins
#: the features and is multi-threaded, which is faster by an order of magnitude
#: above ~10k rows (this table is 30-60k rows x ~60 features) and is the
#: boosting family scikit-learn recommends for that size. The nightly train was
#: dominated by the exact-GB fits.
TEMPERATURE_CANDIDATES = (
    ("HistGradientBoostingRegressor", HistGradientBoostingRegressor, "gradient_boosted_trees"),
    ("RandomForestRegressor", RandomForestRegressor, "random_forest"),
    ("ElasticNet", ElasticNet, "linear"),
)

RAIN_CANDIDATES = (
    ("HistGradientBoostingClassifier", HistGradientBoostingClassifier, "gradient_boosted_trees"),
    ("RandomForestClassifier", RandomForestClassifier, "random_forest"),
    ("LogisticRegression", LogisticRegression, "logistic"),
)


def _is_native_nan_estimator(estimator) -> bool:
    """True for estimators that handle NaNs and unscaled numeric splits natively."""
    return isinstance(estimator, (HistGradientBoostingRegressor, HistGradientBoostingClassifier))


def _can_early_stop(estimator_cls, y) -> bool:
    """True when *y* can support HGB's internal 10% early-stopping split safely."""
    y_arr = np.asarray(y)
    if y_arr.size < 30:
        return False
    if issubclass(estimator_cls, HistGradientBoostingClassifier):
        _, counts = np.unique(y_arr, return_counts=True)
        return len(counts) < 2 or int(counts.min()) >= 10
    return True


def _instantiate(estimator_cls, seed: int, jobs: int, *, enable_early_stopping: bool = False):
    """Estimator instance whose own ``n_jobs`` uses *jobs* threads.

    Random forests parallelise their trees internally, so their ``n_jobs`` is
    pinned to the per-fit thread budget. ``HistGradientBoosting`` uses native
    NaN splits and optional ``early_stopping=True`` (``n_iter_no_change=15``)
    bounded by :class:`_ThreadPinnedPipeline`.
    """
    params: dict = {"random_state": seed}
    valid_params = estimator_cls().get_params()
    if "n_jobs" in valid_params:
        params["n_jobs"] = jobs
    if issubclass(estimator_cls, (HistGradientBoostingRegressor, HistGradientBoostingClassifier)):
        if enable_early_stopping:
            params["early_stopping"] = True
            params["n_iter_no_change"] = 15
        else:
            params["early_stopping"] = False
    return estimator_cls(**params)


def _final_estimator_has(method: str):
    """``available_if`` predicate mirroring ``Pipeline``'s own method gating."""

    def check(self):
        return hasattr(self._final_estimator, method)

    return check


class _ThreadPinnedPipeline(Pipeline):
    """Pipeline that pins its OpenMP pool around every estimator call."""

    def __init__(self, steps, *, n_threads=1):
        super().__init__(steps)
        self.n_threads = n_threads

    def _call(self, method, *args, **kwargs):
        with threadpool_limits(limits=self.n_threads, user_api="openmp"):
            return method(*args, **kwargs)

    def fit(self, X, y=None, **params):
        return self._call(super().fit, X, y, **params)

    def predict(self, X, **params):
        return self._call(super().predict, X, **params)

    @available_if(_final_estimator_has("predict_proba"))
    def predict_proba(self, X, **params):
        return self._call(super().predict_proba, X, **params)

    @available_if(_final_estimator_has("decision_function"))
    def decision_function(self, X, **params):
        return self._call(super().decision_function, X, **params)


def _make_pipeline(estimator, n_threads: int = 1) -> Pipeline:
    """Build a thread-pinned pipeline, skipping redundant imputer/scaler on HGB."""
    if _is_native_nan_estimator(estimator):
        return _ThreadPinnedPipeline([("model", estimator)], n_threads=n_threads)
    return _ThreadPinnedPipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", estimator),
        ],
        n_threads=n_threads,
    )


def _search_parallelism(cpu_count: int | None = None) -> tuple[int, int]:
    """``(workers, threads_per_fit)`` for the candidate search."""
    if cpu_count is None:
        cpu_count = _current_cpu_budget()
    cpus = max(1, cpu_count if cpu_count is not None else (os.cpu_count() or 1))
    workers = min(4, cpus)
    return workers, max(1, cpus // workers)


def _make_plain_pipeline(estimator) -> Pipeline:
    """Plain serialisable sklearn Pipeline (native 1-step for HGB, 3-step otherwise)."""
    if _is_native_nan_estimator(estimator):
        return Pipeline([("model", estimator)])
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", estimator),
        ]
    )


def _numeric_matrix(frame: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Coerce *feature_cols* to ``float32`` (halves fit RAM & avoids HGB float64 copy)."""
    return pd.DataFrame(
        {
            col: pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=np.float32)
            for col in feature_cols
        },
        index=frame.index,
    )


def _estimator_grid(estimator_cls, section: str, horizon: int) -> dict:
    """Map ``ML_CONFIG`` grid keys cleanly onto the installed scikit-learn API."""
    raw = _grid_config(section, horizon)
    # scikit-learn 1.10+ deprecated LogisticRegression(C=...) in favour of alpha=1/C.
    if (
        estimator_cls is LogisticRegression
        and "C" in raw
        and "alpha" in estimator_cls().get_params()
    ):
        translated = {k: v for k, v in raw.items() if k != "C"}
        translated["alpha"] = [1.0 / float(c) for c in raw["C"]]
        return {f"model__{key}": values for key, values in translated.items()}
    return {f"model__{key}": values for key, values in raw.items()}


def _select_candidate(
    candidates,
    X_train,
    y_train,
    X_val,
    y_val,
    *,
    scoring,
    score_name,
    horizon,
    higher_is_better,
):
    """Grid search per candidate: one fit per combination, scored on validation."""
    seed = ML_CONFIG["search"]["seed"]
    workers, threads = _search_parallelism()
    in_parallel_branch = _current_cpu_budget() is not None

    X_fit = pd.concat([X_train, X_val])
    y_fit = np.concatenate([y_train, y_val])
    split = [(np.arange(len(X_train)), np.arange(len(X_train), len(X_fit)))]
    single_class_train = len(np.unique(y_train)) < 2
    skip_rf = horizon >= ML_CONFIG["long_horizon_from"]

    best = None
    best_score = -float("inf") if higher_is_better else float("inf")
    for name, estimator_cls, section in candidates:
        if single_class_train and estimator_cls is LogisticRegression:
            logger.warning(
                "Skipping %s candidate on single-class training split.",
                name,
            )
            continue
        if skip_rf and section == "random_forest" and len(candidates) > 1:
            logger.info("Skipping %s candidate on long horizon %sh.", name, horizon)
            continue

        early_stop = _can_early_stop(estimator_cls, y_train)
        pipeline = _make_pipeline(
            _instantiate(estimator_cls, seed, threads, enable_early_stopping=early_stop),
            n_threads=threads,
        )
        grid = _estimator_grid(estimator_cls, section, horizon)
        search = GridSearchCV(
            pipeline,
            grid,
            scoring=scoring,
            cv=split,
            n_jobs=workers,
            refit=False,
            error_score="raise",
        )
        started = time.perf_counter()
        if in_parallel_branch:
            # Outer ``main()`` already pins process-global BLAS threads for concurrent branches.
            with parallel_backend("threading"):
                search.fit(X_fit, y_fit)
        else:
            with threadpool_limits(limits=threads, user_api="blas"), parallel_backend("threading"):
                search.fit(X_fit, y_fit)
        elapsed = time.perf_counter() - started

        result = search.cv_results_
        for params, fit_seconds in zip(result["params"], result["mean_fit_time"]):
            shown = {key.removeprefix("model__"): value for key, value in params.items()}
            print(f"  [search] {name} {shown} fitted in {fit_seconds:.2f}s", flush=True)
        print(
            f"{name}: {len(result['params'])} combos in {elapsed:.2f}s "
            f"({workers} workers x {threads} threads)",
            flush=True,
        )

        val_score = (
            -float(search.best_score_) if scoring.startswith("neg_") else float(search.best_score_)
        )
        print(f"\n{name} Validation {score_name}: {val_score:.4f}")
        is_better = val_score > best_score if higher_is_better else val_score < best_score
        if is_better:
            best_score = val_score
            best = (name, search)

    return best


def _refit_best(search, X_fit, y_fit):
    """Refit the winning candidate's tuned pipeline on *X_fit* / *y_fit*.

    Strips ``_ThreadPinnedPipeline`` so the saved artifact is a plain sklearn
    ``Pipeline`` that ``pipeline.inference`` can load without importing
    ``pipeline.train``, while respecting the active OpenMP thread budget during
    refit.
    """
    template = clone(search.estimator)
    if isinstance(template, _ThreadPinnedPipeline):
        template = Pipeline([(name, clone(step)) for name, step in template.steps])
    fitted_template = template.set_params(**search.best_params_)
    budget = _current_cpu_budget()
    if budget is not None:
        with threadpool_limits(limits=budget, user_api="openmp"):
            return fitted_template.fit(X_fit, y_fit)
    return fitted_template.fit(X_fit, y_fit)


def _positive_proba(model, X) -> np.ndarray:
    """P(rain) from a *fit* ``predict_proba``, tolerating a single-class fit."""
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


def _unwrap_pipeline(fitted) -> Pipeline | None:
    """Extract the underlying sklearn ``Pipeline`` from a calibrated/blend/frozen wrapper."""
    if isinstance(fitted, Pipeline):
        return fitted
    if isinstance(fitted, ResidualBlendRegressor):
        return _unwrap_pipeline(fitted.primary)
    if isinstance(fitted, CalibratedClassifierCV) and getattr(
        fitted, "calibrated_classifiers_", None
    ):
        inner = fitted.calibrated_classifiers_[0].estimator
        if isinstance(inner, FrozenEstimator):
            inner = inner.estimator
        if isinstance(inner, Pipeline):
            return inner
    return None


def _feature_importance(fitted, feature_cols, X, y, *, kind: str = "temperature"):
    """Top-15 ``(name, value)`` pairs for the fitted model.

    Forests expose ``feature_importances_``; linear/logistic models expose
    coefficients; ``HistGradientBoosting`` (including Ridge blends) gets
    permutation importance capped at ``<= 3000`` samples.
    """
    base_pipeline = _unwrap_pipeline(fitted)
    estimator = base_pipeline.named_steps["model"] if base_pipeline is not None else fitted
    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        values = np.abs(np.ravel(estimator.coef_))
    else:
        from sklearn.inspection import permutation_importance

        y_arr = np.asarray(y, dtype=float)
        if kind == "rain":
            if len(np.unique(y_arr)) < 2:
                return [(name, 0.0) for name in list(feature_cols)[:15]]
            scoring_candidates = ("roc_auc", "neg_log_loss")
        else:
            scoring_candidates = ("neg_root_mean_squared_error",)

        max_cap = int(ML_CONFIG.get("permutation_importance_max_samples", 3000))
        if len(X) < 100:
            max_samples = len(X)
        else:
            max_samples = min(max_cap, max(100, int(0.3 * len(X))))
        budget = _current_cpu_budget()
        n_jobs = min(4, budget if budget is not None else (os.cpu_count() or 1))
        sampled = None
        for scoring in scoring_candidates:
            try:
                sampled = permutation_importance(
                    fitted,
                    X,
                    y_arr,
                    scoring=scoring,
                    n_repeats=3,
                    random_state=ML_CONFIG["search"]["seed"],
                    max_samples=max_samples,
                    n_jobs=n_jobs,
                )
                break
            except ValueError:
                continue
        if sampled is None:
            return [(name, 0.0) for name in list(feature_cols)[:15]]
        values = np.clip(np.asarray(sampled.importances_mean, dtype=float), 0.0, None)
        pairs = sorted(zip(feature_cols, values), key=lambda item: item[1], reverse=True)[:15]
        return [(name, float(value)) for name, value in pairs]

    # A column with no observed value in the fit frame is dropped by the
    # imputer (its median is NaN), so map the estimator's positions through the
    # imputer's surviving statistics rather than assuming an identity layout.
    if base_pipeline is not None and "imputer" in base_pipeline.named_steps:
        statistics = np.asarray(base_pipeline.named_steps["imputer"].statistics_, dtype=float)
        names = (
            [col for col, kept in zip(feature_cols, ~np.isnan(statistics)) if kept]
            if len(statistics) == len(feature_cols)
            else list(feature_cols)
        )
    else:
        names = list(feature_cols)
    if len(names) != len(values):
        names = list(feature_cols[: len(values)])
    pairs = sorted(zip(names, values), key=lambda item: item[1], reverse=True)[:15]
    return [(name, float(value)) for name, value in pairs]


def _calibrate_temperature_intervals(
    *,
    X_train: pd.DataFrame,
    y_train_fit: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    val_base: np.ndarray,
    val_pred: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    test_base: np.ndarray,
    test_pred: np.ndarray,
    target_mode: str,
    level: float = 0.8,
    seed: int = 42,
) -> tuple[dict, dict, dict | None]:
    """Fit out-of-sample 80% uncertainty calibration on purged ``val_df`` and
    evaluate honestly on held-out ``test_df``.

    Uses Conformalized Quantile Regression (CQR) when enough train/val rows are
    available, falling back to split-conformal residual calibration on smaller
    frames. ``test_df`` is NEVER used to fit or calibrate offsets.
    """
    alpha = 1.0 - float(level)
    add_val_base = val_base if target_mode == "residual" else np.zeros_like(val_pred)
    add_test_base = test_base if target_mode == "residual" else np.zeros_like(test_pred)

    if len(X_train) >= MIN_CQR_TRAIN_ROWS and len(X_val) >= MIN_CQR_VAL_ROWS:
        early_stop = _can_early_stop(HistGradientBoostingRegressor, y_train_fit)
        budget = _current_cpu_budget()
        total_threads = budget if budget is not None else (os.cpu_count() or 1)
        q_threads = max(1, total_threads // 2)

        def _fit_quantile(q_value: float) -> Pipeline:
            pipe = _make_plain_pipeline(
                HistGradientBoostingRegressor(
                    loss="quantile",
                    quantile=q_value,
                    max_iter=150,
                    max_depth=5,
                    l2_regularization=1.0,
                    early_stopping=early_stop,
                    n_iter_no_change=15,
                    random_state=seed,
                )
            )
            with threadpool_limits(limits=q_threads, user_api="openmp"):
                return pipe.fit(X_train, y_train_fit)

        if total_threads >= 2:
            with ThreadPoolExecutor(max_workers=2) as pool:
                f_lo = pool.submit(_fit_quantile, alpha / 2.0)
                f_hi = pool.submit(_fit_quantile, 1.0 - alpha / 2.0)
                q_lo_pipe = f_lo.result()
                q_hi_pipe = f_hi.result()
        else:
            q_lo_pipe = _fit_quantile(alpha / 2.0)
            q_hi_pipe = _fit_quantile(1.0 - alpha / 2.0)

        val_lo_raw = add_val_base + q_lo_pipe.predict(X_val)
        val_hi_raw = add_val_base + q_hi_pipe.predict(X_val)
        val_lo_raw, val_hi_raw = (
            np.minimum(val_lo_raw, val_hi_raw),
            np.maximum(val_lo_raw, val_hi_raw),
        )
        scores = np.maximum(val_lo_raw - y_val, y_val - val_hi_raw)
        q_cal = _conformal_quantile(scores, level=level)

        val_lo = np.minimum(val_lo_raw - q_cal, val_pred)
        val_hi = np.maximum(val_hi_raw + q_cal, val_pred)
        val_coverage = float(np.mean((y_val >= val_lo) & (y_val <= val_hi)))

        test_lo_raw = add_test_base + q_lo_pipe.predict(X_test)
        test_hi_raw = add_test_base + q_hi_pipe.predict(X_test)
        test_lo_raw, test_hi_raw = (
            np.minimum(test_lo_raw, test_hi_raw),
            np.maximum(test_lo_raw, test_hi_raw),
        )
        test_lo = np.minimum(test_lo_raw - q_cal, test_pred)
        test_hi = np.maximum(test_hi_raw + q_cal, test_pred)
        test_coverage = float(np.mean((y_test >= test_lo) & (y_test <= test_hi)))
        mean_width = float(np.mean(test_hi - test_lo))

        lower_offset = float(np.median(val_lo - val_pred))
        upper_offset = float(np.median(val_hi - val_pred))
        method = "cqr"
        quantile_models = {
            "q_lo": q_lo_pipe,
            "q_hi": q_hi_pipe,
            "q_cal": float(q_cal),
            "level": float(level),
        }
    else:
        val_residuals = y_val - val_pred
        raw = _interval_offsets(val_residuals, level=level)
        lo_raw = raw["lower_offset"]
        hi_raw = raw["upper_offset"]
        scores = np.maximum(lo_raw - val_residuals, val_residuals - hi_raw)
        q_cal = _conformal_quantile(scores, level=level)
        lower_offset = float(min(0.0, lo_raw - q_cal))
        upper_offset = float(max(0.0, hi_raw + q_cal))

        val_coverage = float(
            np.mean((val_residuals >= lower_offset) & (val_residuals <= upper_offset))
        )
        test_lo = test_pred + lower_offset
        test_hi = test_pred + upper_offset
        test_coverage = float(np.mean((y_test >= test_lo) & (y_test <= test_hi)))
        mean_width = float(upper_offset - lower_offset)
        method = "split_conformal"
        quantile_models = None

    interval_meta = {
        "level": float(level),
        "lower_offset": float(lower_offset),
        "upper_offset": float(upper_offset),
        "method": method,
        "val_coverage": val_coverage,
        "test_coverage": test_coverage,
        "mean_width": mean_width,
    }
    calibration = {
        "method": method,
        "level": float(level),
        "q_cal": float(q_cal),
        "lower_offset": float(lower_offset),
        "upper_offset": float(upper_offset),
        "val_coverage": val_coverage,
        "test_coverage": test_coverage,
        "coverage": test_coverage,
        "mean_width": mean_width,
        "avg_interval_width": mean_width,
        "n_calibration": int(len(y_val)),
        "n_eval": int(len(y_test)),
        "target_mode": target_mode,
    }
    return interval_meta, calibration, quantile_models


def _fit_and_score(candidates, df, train_df, val_df, test_df, horizon, target_col, kind):
    """Shared body of the temperature/rain trainers (train-only features -> search -> refit)."""
    # Compute 50%-presence feature selection strictly on train_df (zero val/test leakage).
    feature_cols = prepare_features_for_ml(train_df, target_col, horizon)

    fit_train = train_df[train_df[target_col].notna()]
    fit_val = val_df[val_df[target_col].notna()]
    test_frame = test_df[test_df[target_col].notna()].copy()

    X_train = _numeric_matrix(fit_train, feature_cols)
    y_train = fit_train[target_col].to_numpy(dtype=float)
    X_val = _numeric_matrix(fit_val, feature_cols)
    y_val = fit_val[target_col].to_numpy(dtype=float)
    X_test = _numeric_matrix(test_frame, feature_cols)

    use_residual = (
        kind == "temperature"
        and "temperature" in feature_cols
        and "temperature" in fit_train.columns
        and fit_train["temperature"].notna().all()
        and fit_val["temperature"].notna().all()
        and test_frame["temperature"].notna().all()
    )
    target_mode = "residual" if use_residual else "absolute"

    if kind == "temperature":
        train_base = fit_train["temperature"].to_numpy(dtype=float) if use_residual else None
        val_base = fit_val["temperature"].to_numpy(dtype=float) if use_residual else None
        test_base = test_frame["temperature"].to_numpy(dtype=float) if use_residual else None
        y_train_fit = y_train - train_base if use_residual else y_train
        y_val_fit = y_val - val_base if use_residual else y_val

        best = _select_candidate(
            candidates,
            X_train,
            y_train_fit,
            X_val,
            y_val_fit,
            scoring="neg_root_mean_squared_error",
            score_name="RMSE",
            horizon=horizon,
            higher_is_better=False,
        )
        best_name, search = best

        # Fit strictly on train_df to obtain honest out-of-sample val_df residuals
        # for conformal/CQR calibration and convex Ridge MOS blending before
        # refitting the final point model on train+val.
        val_model = _refit_best(search, X_train, y_train_fit)
        val_pred_raw = np.asarray(val_model.predict(X_val), dtype=float)

        X_trainval = pd.concat([X_train, X_val])
        y_trainval = np.concatenate([y_train_fit, y_val_fit])
        model = _refit_best(search, X_trainval, y_trainval)

        params = {
            key.removeprefix("model__"): _json_safe(value)
            for key, value in search.best_params_.items()
        }

        # Convex val_df Ridge + HGB MOS residual blend: prevents tree leaf-boundary
        # clipping on extreme heatwaves/cold snaps while staying <= pure HGB RMSE.
        if best_name == "HistGradientBoostingRegressor" and len(X_val) >= 5:
            blend_cfg = ML_CONFIG.get("ridge_blend") or {}
            ridge_alpha = float(blend_cfg.get("alpha", 10.0))
            min_w = float(blend_cfg.get("min_weight", 0.5))
            max_pure_w = float(blend_cfg.get("max_pure_weight", 0.98))
            ridge_val = _make_plain_pipeline(Ridge(alpha=ridge_alpha)).fit(X_train, y_train_fit)
            val_pred_ridge = np.asarray(ridge_val.predict(X_val), dtype=float)
            w_star = solve_convex_blend_weight(
                val_pred_raw, val_pred_ridge, y_val_fit, min_weight=min_w, max_weight=1.0
            )
            blended_val_raw = w_star * val_pred_raw + (1.0 - w_star) * val_pred_ridge
            hgb_val_rmse = float(np.sqrt(mean_squared_error(y_val_fit, val_pred_raw)))
            blend_val_rmse = float(np.sqrt(mean_squared_error(y_val_fit, blended_val_raw)))
            if w_star <= max_pure_w and blend_val_rmse <= hgb_val_rmse + 1e-12:
                ridge_full = _make_plain_pipeline(Ridge(alpha=ridge_alpha)).fit(
                    X_trainval, y_trainval
                )
                model = ResidualBlendRegressor(primary=model, linear=ridge_full, weight=w_star)
                val_pred_raw = blended_val_raw
                params["ridge_blend_weight"] = round(float(w_star), 4)
                params["ridge_alpha"] = ridge_alpha
                logger.info(
                    "Horizon %sh temperature MOS Ridge blend active: w_hgb=%.3f "
                    "(val RMSE %.4f -> %.4f).",
                    horizon,
                    w_star,
                    hgb_val_rmse,
                    blend_val_rmse,
                )

        val_pred = val_base + val_pred_raw if use_residual else val_pred_raw
        test_pred_raw = np.asarray(model.predict(X_test), dtype=float)
        predictions = test_base + test_pred_raw if use_residual else test_pred_raw
        test_frame["prediction"] = predictions

        baseline_median = float(np.nanmedian(train_base)) if use_residual else None
        return {
            "model": model,
            "val_model": val_model,
            "best_name": best_name,
            "feature_cols": feature_cols,
            "test_frame": test_frame,
            "params": params,
            "target_mode": target_mode,
            "baseline_median": baseline_median,
            "X_train": X_train,
            "y_train_fit": y_train_fit,
            "X_val": X_val,
            "y_val": y_val,
            "val_base": val_base if use_residual else np.zeros(len(X_val), dtype=float),
            "val_pred": val_pred,
            "X_test": X_test,
            "test_base": test_base if use_residual else np.zeros(len(X_test), dtype=float),
            "y_test_fit": (
                test_frame[target_col].to_numpy(dtype=float) - test_base
                if use_residual
                else test_frame[target_col].to_numpy(dtype=float)
            ),
        }

    # Rain classification path
    if len(np.unique(y_val)) < 2:
        rain_scoring = "neg_brier_score"
        rain_score_name = "Brier"
        rain_higher = False
    else:
        rain_scoring = "average_precision"
        rain_score_name = "AUC-PR"
        rain_higher = True

    best = _select_candidate(
        candidates,
        X_train,
        y_train,
        X_val,
        y_val,
        scoring=rain_scoring,
        score_name=rain_score_name,
        horizon=horizon,
        higher_is_better=rain_higher,
    )
    best_name, search = best

    val_model = _refit_best(search, X_train, y_train)
    prob_uncalibrated = _positive_proba(val_model, X_test)

    pos_val = int(np.sum(y_val == 1.0))
    neg_val = int(np.sum(y_val == 0.0))
    min_class_val = min(pos_val, neg_val)

    if len(X_val) >= MIN_RAIN_CAL_VAL_ROWS and min_class_val >= MIN_RAIN_CAL_CLASS_SAMPLES:
        cal_method = "isotonic" if pos_val >= ISOTONIC_MIN_POSITIVES else "sigmoid"
        cal_cv = min(3, min_class_val)
        model = CalibratedClassifierCV(
            FrozenEstimator(val_model),
            method=cal_method,
            cv=cal_cv,
        ).fit(X_val, y_val)
    else:
        cal_method = "uncalibrated"
        model = _refit_best(
            search,
            pd.concat([X_train, X_val]),
            np.concatenate([y_train, y_val]),
        )
        prob_uncalibrated = _positive_proba(model, X_test)

    probability = _positive_proba(model, X_test)
    test_frame["probability"] = probability
    test_frame["prediction"] = (probability >= 0.5).astype(float)

    params = {
        key.removeprefix("model__"): _json_safe(value) for key, value in search.best_params_.items()
    }
    return {
        "model": model,
        "val_model": val_model,
        "best_name": best_name,
        "feature_cols": feature_cols,
        "test_frame": test_frame,
        "params": params,
        "target_mode": "absolute",
        "cal_method": cal_method,
        "prob_uncalibrated": prob_uncalibrated,
        "X_val": X_val,
        "X_test": X_test,
    }


def train_temperature_prediction_model(df, train_df, val_df, test_df, horizon=1):
    started = time.perf_counter()
    target_col = f"target_temp_{horizon}h"

    fitted = _fit_and_score(
        TEMPERATURE_CANDIDATES,
        df,
        train_df,
        val_df,
        test_df,
        horizon,
        target_col,
        "temperature",
    )
    model = fitted["model"]
    best_name = fitted["best_name"]
    feature_cols = fitted["feature_cols"]
    test_scored = fitted["test_frame"]
    params = fitted["params"]
    target_mode = fitted["target_mode"]

    print(f"\n=== BEST MODEL: {best_name} (target_mode={target_mode}) ===")

    y_test = test_scored[target_col].to_numpy(dtype=float)
    predictions = test_scored["prediction"].to_numpy(dtype=float)
    test_rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
    test_mae = float(mean_absolute_error(y_test, predictions))
    test_r2 = float(r2_score(y_test, predictions))

    print("\n=== FINAL TEST SET PERFORMANCE FOR TEMPERATURE MODEL ===")
    print(f"\nTest RMSE: {test_rmse:.4f}")
    print(f"\nTest MAE : {test_mae:.4f}")
    print(f"\nTest R2  : {test_r2:.4f}")

    important_features = _feature_importance(
        model,
        feature_cols,
        fitted["X_test"],
        fitted["y_test_fit"],
        kind="temperature",
    )
    if important_features:
        print("\nTop 15 Important Features:")
        for feature, importance in important_features:
            print(f"  {feature}: {importance:.4f}")

    # --- honest metrics on the temporal test split (all on ``test_scored``) ---
    persistence_rmse = _persistence_rmse(test_scored, target_col)
    climatology_rmse = _climatology_rmse(train_df, test_scored, target_col)
    skill_score, skill_reference = _skill_score(test_rmse, persistence_rmse, "persistence_rmse")

    interval_meta, calibration, quantile_models = _calibrate_temperature_intervals(
        X_train=fitted["X_train"],
        y_train_fit=fitted["y_train_fit"],
        X_val=fitted["X_val"],
        y_val=fitted["y_val"],
        val_base=fitted["val_base"],
        val_pred=fitted["val_pred"],
        X_test=fitted["X_test"],
        y_test=y_test,
        test_base=fitted["test_base"],
        test_pred=predictions,
        target_mode=target_mode,
        level=0.8,
        seed=ML_CONFIG["search"]["seed"],
    )

    diagnostics = build_diagnostics(train_df, test_scored, target_col, "temperature")
    ref_dist = drift.build_reference_distribution(train_df)
    duration = time.perf_counter() - started

    return TrainingResult(
        (
            model,
            best_name,
            important_features,
            {
                # Classification-only metrics. ``None`` on a regression slot: the
                # UI renders the AUC rows for every target, and an absent key is
                # indistinguishable from an old document that predates the field --
                # one shape for both kinds, no value invented.
                "auc_roc": None,
                "auc_pr": None,
                "rmse": test_rmse,
                "mae": test_mae,
                "r2": test_r2,
                "persistence_rmse": persistence_rmse,
                "climatology_rmse": climatology_rmse,
                "skill_score": skill_score,
                "skill_reference": skill_reference,
                "coverage": calibration["test_coverage"],
                "n_test": int(len(test_scored)),
            },
            params,
            interval_meta,
            feature_cols,
            diagnostics,
        ),
        calibration=calibration,
        target_mode=target_mode,
        quantile_models=quantile_models,
        reference_distribution=ref_dist,
        training_duration_seconds=duration,
        baseline_median=fitted.get("baseline_median"),
    )


def train_rain_prediction_model(df, train_df, val_df, test_df, horizon=1):
    started = time.perf_counter()
    target_col = f"target_will_rain_{horizon}h"

    fitted = _fit_and_score(
        RAIN_CANDIDATES,
        df,
        train_df,
        val_df,
        test_df,
        horizon,
        target_col,
        "rain",
    )
    model = fitted["model"]
    best_name = fitted["best_name"]
    feature_cols = fitted["feature_cols"]
    test_scored = fitted["test_frame"]
    params = fitted["params"]

    print(f"\n=== BEST MODEL: {best_name} (calibration={fitted['cal_method']}) ===")

    y_test = test_scored[target_col].to_numpy(dtype=float)
    probability = test_scored["probability"].to_numpy(dtype=float)

    if len(np.unique(y_test)) >= 2:
        test_auc = float(roc_auc_score(y_test, probability))
        test_pr_auc = float(average_precision_score(y_test, probability))
    else:
        logger.warning(
            "Single-class rain test split for %sh horizon (prevalence=%.3f); "
            "auc_roc and auc_pr recorded as None.",
            horizon,
            float(np.mean(y_test)) if len(y_test) else 0.0,
        )
        test_auc = None
        test_pr_auc = None

    test_log_loss = float(
        log_loss(y_test, np.clip(probability, 1e-6, 1.0 - 1e-6), labels=[0.0, 1.0])
    )
    ece, reliability_bins = compute_reliability_curve(y_test, probability, n_bins=10)

    print("\n=== FINAL TEST SET PERFORMANCE FOR RAIN MODEL ===")
    print(f"\nTest AUC-ROC : {'n/a' if test_auc is None else f'{test_auc:.4f}'}")
    print(f"\nTest AUC-PR  : {'n/a' if test_pr_auc is None else f'{test_pr_auc:.4f}'}")
    print(f"\nTest Log-Loss: {test_log_loss:.4f}")
    print(f"\nTest ECE     : {'n/a' if ece is None else f'{ece:.4f}'}")

    print("\nConfusion matrix:")
    print(test_scored.groupby([target_col, "prediction"]).size().to_string())

    important_features = _feature_importance(
        model,
        feature_cols,
        fitted["X_test"],
        y_test,
        kind="rain",
    )

    # --- honest metrics on the temporal test split (all on ``test_scored``) ---
    brier = _brier_score(test_scored, probability, target_col)
    brier_uncal = _brier_score(test_scored, fitted["prob_uncalibrated"], target_col)
    persistence_brier = _persistence_brier(test_scored, "rain", target_col)
    prevalence = _prevalence(test_scored, target_col)
    # A proper score is compared with a proper reference forecast: the base
    # rate. ``persistence_brier`` is reported below but does not set the skill.
    skill_score, skill_reference = _skill_score(
        brier, _climatology_brier(prevalence), "climatology_brier"
    )

    calibration = {
        "method": fitted["cal_method"],
        "ece": ece,
        "log_loss": test_log_loss,
        "brier": brier,
        "brier_uncalibrated": brier_uncal,
        "n_calibration": int(len(fitted["X_val"])),
        "n_eval": int(len(test_scored)),
        "reliability_bins": reliability_bins,
    }

    diagnostics = build_diagnostics(train_df, test_scored, target_col, "rain")
    ref_dist = drift.build_reference_distribution(train_df)
    duration = time.perf_counter() - started

    return TrainingResult(
        (
            model,
            best_name,
            important_features,
            {
                "auc_roc": test_auc,
                "auc_pr": test_pr_auc,
                "brier": brier,
                "log_loss": test_log_loss,
                "ece": ece,
                "persistence_brier": persistence_brier,
                "prevalence": prevalence,
                "skill_score": skill_score,
                "skill_reference": skill_reference,
                "n_test": int(len(test_scored)),
            },
            params,
            None,
            feature_cols,
            diagnostics,
        ),
        calibration=calibration,
        target_mode="absolute",
        quantile_models=None,
        reference_distribution=ref_dist,
        training_duration_seconds=duration,
    )


# ---------------------------------------------------------------------------
# Registry metadata / artifact publication
# ---------------------------------------------------------------------------


def _json_safe(value):
    """Coerce a NumPy scalar to a JSON/BSON-serializable Python primitive.

    ``best_params_`` and ``feature_importances_`` surface NumPy scalars, which
    PyMongo cannot encode into BSON; collapse them to plain int/float/str/list
    so the registry document stays insertable.
    """
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    # NumPy arrays (and any object exposing ``tolist`` that is not str/bytes)
    # become plain lists; NumPy scalars fall through to ``item`` below.
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
        return _json_safe(value.tolist())
    if hasattr(value, "item"):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    return value


def model_name(kind: str, horizon: int, algorithm: str) -> str:
    """Registry name: ``{kind}_prediction_{h}h_{Algorithm}``.

    The timestamp is the separate ``version`` field and, in GridFS, the filename
    suffix (``pipeline.artifacts.artifact_filename``); prefix lookups
    (``model_selection``, ``promote_model.py``, ``/api/models``) rely on the
    name having no trailing identifier.
    """
    return f"{kind}_prediction_{horizon}h_{algorithm}"


def _resolve_git_sha() -> str | None:
    """Return ``GITHUB_SHA`` if set, else local ``git rev-parse HEAD``, else None."""
    env_sha = (os.getenv("GITHUB_SHA") or "").strip()
    if env_sha:
        return env_sha
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if completed.returncode == 0:
            sha = completed.stdout.strip()
            return sha or None
    except Exception:
        pass
    return None


def save_model(
    model,
    model_name,
    model_type,
    target,
    horizon,
    *,
    features,
    version=None,
    metrics=None,
    important_features=None,
    params=None,
    db_name=DB_NAME,
    metadata_collection=REGISTRY_COLLECTION,
    split=None,
    interval=None,
    calibration=None,
    data_snapshot=None,
    diagnostics=None,
    target_mode="absolute",
    quantile_models=None,
    reference_distribution=None,
    training_duration_seconds=None,
    baseline_median=None,
    client=None,
):
    """Publish one fitted sklearn pipeline: GridFS artifact + registry doc.

    The artifact ``_id`` is pre-generated so a retried upload cannot duplicate
    the file, and ``pipeline.artifacts.put_artifact`` removes a partial upload
    before the retry and returns the SHA-256 digest and byte size persisted in
    ``lineage``. All timestamps are timezone-aware UTC.
    """
    owns_client = client is None
    if owns_client:
        client = MongoClient(mongo_uri())

    try:
        db = client[db_name]
        fs = GridFS(db)

        moment = datetime.now(timezone.utc)
        version = version or moment.strftime("%Y%m%d_%H%M%S")
        file_id = ObjectId()
        payload = {
            "format": ARTIFACT_FORMAT,
            "kind": target,
            "horizon": int(horizon),
            "features": list(features),
            "pipeline": model,
            "target_mode": target_mode,
        }
        if target_mode == "residual":
            payload["baseline_feature"] = "temperature"
            if baseline_median is not None and math.isfinite(float(baseline_median)):
                payload["baseline_median"] = float(baseline_median)
        if quantile_models is not None:
            payload["quantile_models"] = quantile_models

        artifact_info = run_with_mongo_retries(
            lambda: artifacts.put_artifact(fs, file_id, model_name, version, payload),
            label="upload model to GridFS",
        )
        print(f"Successfully uploaded model artifact to GridFS with file_id: {file_id}")

        lineage = {
            "artifact_sha256": artifact_info["artifact_sha256"],
            "artifact_bytes": artifact_info["artifact_bytes"],
            "feature_schema_hash": artifacts.feature_schema_hash(features),
            "git_sha": _resolve_git_sha(),
            "target_mode": target_mode,
            "train_window_days": TRAIN_WINDOW_DAYS,
            "seed": ML_CONFIG["search"]["seed"],
            "runtime": {
                "python": platform.python_version(),
                "sklearn": sklearn.__version__,
                "pandas": pd.__version__,
                "numpy": np.__version__,
                "joblib": joblib.__version__,
            },
        }
        if training_duration_seconds is not None:
            lineage["training_duration_seconds"] = round(float(training_duration_seconds), 3)

        metadata = {
            "model_name": model_name,
            "model_type": model_type,
            "gridfs_file_id": file_id,
            "timestamp": moment,
            "version": version,
            "target": target,
            "horizon_hours": horizon,
            "stage": "staging",
            "schema_version": 2,
            "artifact_format": ARTIFACT_FORMAT,
            "lineage": _json_safe(lineage),
        }

        # Additive fields: the trainers already compute these; persist them so the
        # registry answers "which algorithm won, how well, and why".
        if metrics:
            metadata["metrics"] = {k: _json_safe(v) for k, v in metrics.items()}
        if important_features:
            metadata["feature_importance"] = [
                {"name": name, "importance": _json_safe(importance)}
                for name, importance in important_features
            ]
        if params:
            metadata["params"] = {k: _json_safe(v) for k, v in params.items()}
        if split:
            metadata["split"] = _json_safe(split)
        if interval:
            metadata["interval"] = _json_safe(interval)
        if calibration:
            metadata["calibration"] = _json_safe(calibration)
        if data_snapshot:
            metadata["data_snapshot"] = _json_safe(data_snapshot)
        if diagnostics:
            metadata["diagnostics"] = _json_safe(diagnostics)
        if reference_distribution:
            metadata["reference_distribution"] = _json_safe(reference_distribution)
        metadata["commit"] = os.getenv("GITHUB_SHA") or "unknown"

        doc_id = ObjectId()
        metadata["_id"] = doc_id
        run_with_mongo_retries(
            lambda: db[metadata_collection].replace_one({"_id": doc_id}, metadata, upsert=True),
            label="insert model metadata",
        )
    finally:
        if owns_client:
            client.close()


# ---------------------------------------------------------------------------
# MLflow logging helper (optional, lazy, never fatal)
# ---------------------------------------------------------------------------


def _mlflow_tracking_uri():
    """The configured MLflow tracking URI, or ``None`` when MLflow is off.

    MLflow logging is **opt-in**: without an explicit ``MLFLOW_TRACKING_URI``
    there is nothing to log to (the historical default of
    ``http://localhost:5000`` made ``start_run()`` hang or fail a run that had
    already published its model). ``file://`` URIs are honoured too — they are
    simply not a registry (see ``docs/model-lifecycle.md``).
    """
    uri = os.getenv("MLFLOW_TRACKING_URI")
    if uri is None:
        return None
    return uri.strip() or None


def _log_to_mlflow(
    run_name: str,
    model_type: str,
    model_name: str,
    params: dict,
    metrics: dict,
    important_features: list,
    model,
    horizon: int,
):
    """Optionally log a single training run (temp or rain) to MLflow.

    Best-effort side channel, never the system of record: GridFS holds the
    artifact and ``model_registry`` the metadata. Returns ``True`` when a run
    was logged, ``False`` when MLflow is disabled (no ``MLFLOW_TRACKING_URI``),
    not installed, or the log failed — in which case the failure is logged as a
    warning and the training run continues. This function does not raise.
    """
    tracking_uri = _mlflow_tracking_uri()
    if tracking_uri is None:
        # Silent by design (debug only): MLflow being off is the normal case, and
        # this runs once per model (10x per nightly train).
        logger.debug("MLFLOW_TRACKING_URI not set — skipping MLflow log for '%s'.", run_name)
        return False

    # Imported lazily so the module (and training) work without mlflow
    # installed; the CI runner does not install it for the training job.
    try:
        import mlflow
        import mlflow.sklearn

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(f"weather-{model_type}-prediction")

        with mlflow.start_run(run_name=run_name):
            # --- params ---
            mlflow.log_param("model_algorithm", model_name)
            mlflow.log_param("horizon_hours", horizon)
            mlflow.log_param("train_ratio", ML_CONFIG["data_split"]["train"])
            mlflow.log_param("selection", "single train->validation split")
            for k, v in params.items():
                mlflow.log_param(k, v)

            # --- metrics ---
            for k, v in metrics.items():
                if v is not None:
                    mlflow.log_metric(k, v)

            # --- feature importance as JSON artifact ---
            fi_dict = {f: imp for f, imp in important_features}
            with tempfile.TemporaryDirectory() as tmp_dir:
                fi_path = os.path.join(tmp_dir, f"{run_name}_feature_importance.json")
                with open(fi_path, "w") as fh:
                    json.dump(fi_dict, fh, indent=2)
                mlflow.log_artifact(fi_path, artifact_path="feature_importance")

            # --- log the sklearn Pipeline ---
            mlflow.sklearn.log_model(
                model,
                artifact_path="model",
                registered_model_name=f"weather_{model_type}_{horizon}h",
            )
    except Exception as exc:  # optional side channel, never fatal
        logger.warning(
            "MLflow logging failed for '%s' (%s: %s); continuing — the model is already "
            "published to GridFS + model_registry, which are canonical.",
            run_name,
            type(exc).__name__,
            exc,
        )
        return False

    print(f"MLflow run '{run_name}' logged successfully.")
    return True


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _run_with_cpu_budget(budget: int, fn, *args):
    """Execute *fn* with a thread-local CPU budget (restored cleanly on exit)."""
    previous = getattr(_THREAD_STATE, "cpu_budget", None)
    _THREAD_STATE.cpu_budget = budget
    try:
        return fn(*args)
    finally:
        if previous is None:
            if hasattr(_THREAD_STATE, "cpu_budget"):
                delattr(_THREAD_STATE, "cpu_budget")
        else:
            _THREAD_STATE.cpu_budget = previous


def main(client=None):
    run_started = time.perf_counter()
    owns_client = client is None
    if owns_client:
        client = MongoClient(mongo_uri())

    try:
        db = client[DB_NAME]
        df = run_with_mongo_retries(lambda: load_features(db), label="load training features")

        horizons = FEATURES_CONFIG["target_horizons"]
        cpus = max(1, os.cpu_count() or 1)
        branch_budget = max(1, cpus // 2)

        for horizon in horizons:
            h_started = time.perf_counter()
            print(f"\n=== Training models with {horizon}h prediction horizon ===\n")

            label_cols = [f"target_temp_{horizon}h", f"target_will_rain_{horizon}h"]
            horizon_df = df.dropna(subset=label_cols)

            train_df, val_df, test_df, split_meta = temporal_split(horizon_df)
            print(
                f"Train size: {len(train_df)}, "
                f"Validation size: {len(val_df)}, "
                f"Test size: {len(test_df)}"
            )

            # Train temp || rain concurrently with bounded OpenMP/BLAS threads so
            # a 4-vCPU CI runner uses 2+2 threads without oversubscribing.
            if cpus >= 2:
                with (
                    threadpool_limits(limits=branch_budget, user_api="blas"),
                    ThreadPoolExecutor(max_workers=2) as pool,
                ):
                    f_temp = pool.submit(
                        _run_with_cpu_budget,
                        branch_budget,
                        train_temperature_prediction_model,
                        horizon_df,
                        train_df,
                        val_df,
                        test_df,
                        horizon,
                    )
                    f_rain = pool.submit(
                        _run_with_cpu_budget,
                        branch_budget,
                        train_rain_prediction_model,
                        horizon_df,
                        train_df,
                        val_df,
                        test_df,
                        horizon,
                    )
                    temp_result = f_temp.result()
                    rain_result = f_rain.result()
            else:
                temp_result = train_temperature_prediction_model(
                    horizon_df, train_df, val_df, test_df, horizon
                )
                rain_result = train_rain_prediction_model(
                    horizon_df, train_df, val_df, test_df, horizon
                )

            (
                temp_model,
                temp_model_name,
                temp_features,
                temp_metrics,
                temp_params,
                temp_interval,
                temp_feature_cols,
                temp_diagnostics,
            ) = temp_result

            (
                rain_model,
                rain_model_name,
                rain_features,
                rain_metrics,
                rain_params,
                _,
                rain_feature_cols,
                rain_diagnostics,
            ) = rain_result

            temp_data_snapshot = _build_data_snapshot(horizon_df, temp_feature_cols)
            rain_data_snapshot = _build_data_snapshot(horizon_df, rain_feature_cols)

            version = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

            # --- persist to GridFS (used by pipeline/inference.py) ---
            temp_save_kwargs = {
                "model_type": temp_model_name,
                "target": "temperature",
                "horizon": horizon,
                "features": temp_feature_cols,
                "version": version,
                "metrics": temp_metrics,
                "important_features": temp_features,
                "params": temp_params,
                "split": split_meta,
                "interval": temp_interval,
                "calibration": getattr(temp_result, "calibration", None),
                "data_snapshot": temp_data_snapshot,
                "diagnostics": temp_diagnostics,
                "target_mode": getattr(temp_result, "target_mode", "absolute"),
                "quantile_models": getattr(temp_result, "quantile_models", None),
                "reference_distribution": getattr(temp_result, "reference_distribution", None),
                "training_duration_seconds": getattr(
                    temp_result, "training_duration_seconds", None
                ),
                "client": client,
            }
            if getattr(temp_result, "baseline_median", None) is not None:
                temp_save_kwargs["baseline_median"] = temp_result.baseline_median

            save_model(
                temp_model,
                model_name("temp", horizon, temp_model_name),
                **temp_save_kwargs,
            )
            save_model(
                rain_model,
                model_name("rain", horizon, rain_model_name),
                model_type=rain_model_name,
                target="rain",
                horizon=horizon,
                features=rain_feature_cols,
                version=version,
                metrics=rain_metrics,
                important_features=rain_features,
                params=rain_params,
                split=split_meta,
                calibration=getattr(rain_result, "calibration", None),
                data_snapshot=rain_data_snapshot,
                diagnostics=rain_diagnostics,
                target_mode=getattr(rain_result, "target_mode", "absolute"),
                reference_distribution=getattr(rain_result, "reference_distribution", None),
                training_duration_seconds=getattr(rain_result, "training_duration_seconds", None),
                client=client,
            )

            print(
                f"Horizon {horizon}h finished in {time.perf_counter() - h_started:.2f}s "
                f"(peak RSS {_peak_rss_mib():.1f} MiB)",
                flush=True,
            )

            # --- optional MLflow log (only with MLFLOW_TRACKING_URI; never fatal) ---
            _log_to_mlflow(
                run_name=f"temp_{temp_model_name}_{version}",
                model_type="temperature",
                model_name=temp_model_name,
                params=temp_params,
                metrics=temp_metrics,
                important_features=temp_features,
                model=temp_model,
                horizon=horizon,
            )
            _log_to_mlflow(
                run_name=f"rain_{rain_model_name}_{version}",
                model_type="rain",
                model_name=rain_model_name,
                params=rain_params,
                metrics=rain_metrics,
                important_features=rain_features,
                model=rain_model,
                horizon=horizon,
            )

        print(
            f"\nTotal training wall time: {time.perf_counter() - run_started:.2f}s "
            f"| Peak RSS: {_peak_rss_mib():.1f} MiB",
            flush=True,
        )

        # Scoring is pipeline/inference.py's job: it writes the
        # ``source_timestamp`` / ``predicted_temperature`` schema the API reads.

    except Exception as e:
        print(f"Error during ML training: {e}")
        raise
    finally:
        if owns_client:
            client.close()


if __name__ == "__main__":
    main()
