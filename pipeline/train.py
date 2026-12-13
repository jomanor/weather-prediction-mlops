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

import json
import logging
import math
import os
import tempfile
import time
from datetime import datetime

import numpy as np
import pandas as pd
from bson import ObjectId
from gridfs import GridFS
from joblib import parallel_backend
from pymongo import MongoClient
from sklearn.base import clone
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.metrics import (
    average_precision_score,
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

from pipeline import artifacts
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


# ---------------------------------------------------------------------------
# Feature loading + ML frame preparation
# ---------------------------------------------------------------------------


def load_features(db) -> pd.DataFrame:
    """Read ``weather_features`` into one DataFrame, deduplicated per hour.

    A blanket ``dropna()`` here deleted every row: ``weather_features`` is a
    union of two generations of documents, and a column that only one of them
    wrote is null in all the others, so no row is complete across every column.
    Keep what training cannot invent -- the observation -- and let the
    per-horizon loop drop its own label columns, then let the imputer fill gaps
    in individual features. Targets are deliberately NOT dropped here: with
    several horizons, requiring every ``target_*`` column non-null would throw
    away the newest ~24h of observations per city.
    """
    docs = list(db[FEATURES_COLLECTION].find({}, {"_id": 0}))
    frame = pd.DataFrame(docs)
    if frame.empty:
        raise ValueError(f"{FEATURES_COLLECTION} returned no documents; nothing to train on.")
    frame = frame.dropna(subset=["city", "timestamp", "temperature"])

    # An overlapping scheduled run can write the same city+hour twice; that is
    # one observation, so keep a single sample per hour rather than one per time
    # the job happened to run.
    frame = frame.drop_duplicates(subset=["city", "timestamp"], keep="first")
    if frame.empty:
        raise ValueError(
            f"{FEATURES_COLLECTION} has no complete observation rows; nothing to train."
        )

    # Optional read window (``PIPELINE_TRAIN_WINDOW_DAYS``). Anchored to the
    # newest observation in the collection, not to ``now``, so a stale table
    # still trains on its own recent data instead of reading nothing.
    window_days = TRAIN_WINDOW_DAYS
    if window_days:
        ts = pd.to_datetime(frame["timestamp"], utc=True, format="mixed")
        cutoff = ts.max() - pd.Timedelta(days=window_days)
        frame = frame[ts > cutoff]
        if frame.empty:
            raise ValueError(
                f"TRAIN_WINDOW_DAYS={window_days} left no rows in {FEATURES_COLLECTION}."
            )
        print(
            f"Training window: last {window_days} days "
            f"({len(frame)} rows, since {cutoff.isoformat()})"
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


def temporal_split(df: pd.DataFrame):
    """Split *df* chronologically by ``timestamp`` at the cumulative train/val
    ratios from ``ML_CONFIG["data_split"]``.

    The cut is made on the **timestamp value**, not the row index: the ordered
    set of distinct timestamps is collected once and two boundary timestamps
    ``b1``/``b2`` are chosen at the cumulative ratio positions. Rows are then
    partitioned with ``ts < b1`` / ``b1 <= ts < b2`` / ``ts >= b2``, so a given
    timestamp never appears in more than one frame. The recorded boundaries are
    the actual frame extrema, so ``train_end < val_end < test_start`` holds.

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

    ts_sorted = np.sort(pd.unique(df["timestamp"]))
    if len(ts_sorted) < 3:
        return _random_fallback()

    n = len(ts_sorted)
    b1 = ts_sorted[int(n * train_ratio)]
    b2 = ts_sorted[int(n * (train_ratio + val_ratio))]

    train_df = df[df["timestamp"] < b1]
    val_df = df[(df["timestamp"] >= b1) & (df["timestamp"] < b2)]
    test_df = df[df["timestamp"] >= b2]

    return (
        train_df,
        val_df,
        test_df,
        {
            "kind": "temporal",
            "train_end": _iso(train_df["timestamp"].max()),
            "val_end": _iso(val_df["timestamp"].max()),
            "test_start": _iso(b2),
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


# ---------------------------------------------------------------------------
# M4 diagnostics: slices + drift PSI (Contract 3)
# ---------------------------------------------------------------------------

#: Core numeric features the drift PSI covers. These are the physical inputs
#: (the ``save_features_to_mongodb`` dropna subset plus ``specific_humidity``
#: and ``precipitation``); derived lag/rolling/cyclical columns are excluded so
#: the PSI stays interpretable and cheap to compute on the nightly job.
DRIFT_FEATURES = (
    "temperature",
    "humidity",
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
    """Population Stability Index of *test_df* vs *train_df*, per numeric feature.

    Ten equal-width bins are derived from the **train** distribution (the
    reference); the test distribution is the compared one. Empty bins get an
    ``eps`` guard. A feature is null when it is absent from either frame or has
    too few non-null rows (<10). This is a train→test drift **proxy**, not a
    true PSI (true PSI uses an expected/observed split; here we compare two
    populations with the reference binned first), and is documented as such.
    """
    eps = 1e-6
    min_rows = 10
    n_bins = 10

    features = list(features if features is not None else DRIFT_FEATURES)
    result = {}
    for col in features:
        if col not in train_df.columns or col not in test_df.columns:
            result[col] = None
            continue
        train_vals = train_df[col].dropna().to_numpy(dtype=float)
        test_vals = test_df[col].dropna().to_numpy(dtype=float)
        if len(train_vals) < min_rows or len(test_vals) < min_rows:
            result[col] = None
            continue

        lo = float(train_vals.min())
        width = (float(train_vals.max()) - lo) / n_bins
        if width <= 0:
            result[col] = None  # constant feature: no meaningful bins
            continue

        train_counts = np.bincount(
            np.clip(((train_vals - lo) / width).astype(int), 0, n_bins - 1),
            minlength=n_bins,
        ).astype(float)
        test_counts = np.bincount(
            np.clip(((test_vals - lo) / width).astype(int), 0, n_bins - 1),
            minlength=n_bins,
        ).astype(float)

        psi = 0.0
        for i in range(n_bins):
            train_p = max(train_counts[i] / len(train_vals), eps)
            test_p = max(test_counts[i] / len(test_vals), eps)
            psi += (test_p - train_p) * math.log(test_p / train_p)
        result[col] = float(psi)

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


def _grouped_slices(test_scored, group_col, value_fn):
    """``{label: (n, metric dict)}`` for every group present in the frame."""
    index = {}
    for label, group in test_scored.groupby(group_col):
        index[str(label)] = (int(len(group)), value_fn(group))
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
    return {
        "by_city": slice_rows(test_scored, "city", target_col, None),
        "by_hour_of_day": slice_rows(test_scored, "hour", target_col, HOUR_LABELS),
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
)


def _instantiate(estimator_cls, seed: int, jobs: int):
    """Estimator instance whose own ``n_jobs`` uses *jobs* threads.

    Random forests parallelise their trees internally, so their ``n_jobs`` is
    pinned to the per-fit thread budget. ``HistGradientBoosting`` has no
    ``n_jobs`` (its OpenMP pool is internal) and ``ElasticNet`` is negligible;
    both are bounded by :class:`_ThreadPinnedPipeline` instead.
    """
    params = {"random_state": seed}
    if "n_jobs" in estimator_cls().get_params():
        params["n_jobs"] = jobs
    return estimator_cls(**params)


def _final_estimator_has(method: str):
    """``available_if`` predicate mirroring ``Pipeline``'s own method gating."""

    def check(self):
        return hasattr(self._final_estimator, method)

    return check


class _ThreadPinnedPipeline(Pipeline):
    """Pipeline that pins its OpenMP pool around every estimator call.

    ``HistGradientBoosting*`` exposes no ``n_jobs``: its parallelism is an
    OpenMP pool sized by ``threadpoolctl`` / ``OMP_NUM_THREADS`` inside ``fit``.
    The search runs several fits concurrently, so each fit must be bounded
    individually or the product oversubscribes the machine. ``threadpool_limits``
    with ``user_api="openmp"`` is per-thread, so concurrent workers cannot widen
    or restore each other's pool (unlike the process-global BLAS limit, which
    the search sets once around the whole search).
    """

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
    """Imputation replaces Spark's ``handleInvalid="skip"``: a row with a gap in
    one feature is filled with the train median instead of being silently
    dropped, so the scored frame never shrinks behind our back."""
    return _ThreadPinnedPipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", estimator),
        ],
        n_threads=n_threads,
    )


def _search_parallelism(cpu_count: int | None = None) -> tuple[int, int]:
    """``(workers, threads_per_fit)`` for the candidate search.

    Fits run concurrently but every fit is bounded, so ``workers *
    threads_per_fit <= cpu_count`` keeps the machine exactly saturated:
    at most four fits at a time (one per core on a 4-vCPU runner), splitting
    the cores evenly between them. On a single-core host this degrades to the
    old sequential search.
    """
    cpus = max(1, cpu_count if cpu_count is not None else (os.cpu_count() or 1))
    workers = min(4, cpus)
    return workers, max(1, cpus // workers)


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
    """Grid search per candidate: one fit per combination, scored on validation.

    The ranking number is the validation score, so a single ``(train, val)``
    split is passed to ``GridSearchCV`` as its only fold: every combination is
    fitted once on train and scored on validation (the previous version ran two
    CV folds and then re-scored the winner on validation, doubling the fits for
    a signal it ignored). Combinations are fitted concurrently with the joblib
    *threading* backend, each fit pinned to its own OpenMP pool by
    :class:`_ThreadPinnedPipeline`, so ``workers * threads_per_fit`` never
    exceeds the core count. Returns ``(name, search)`` where ``search`` is the
    fitted ``GridSearchCV`` of the winning candidate; its ``best_params_`` are
    refit on train+validation by the caller, and ``search.estimator`` is the
    unfitted pipeline template.
    """
    seed = ML_CONFIG["search"]["seed"]
    workers, threads = _search_parallelism()

    X_fit = pd.concat([X_train, X_val])
    y_fit = np.concatenate([y_train, y_val])
    split = [(np.arange(len(X_train)), np.arange(len(X_train), len(X_fit)))]

    best = None
    best_score = -float("inf") if higher_is_better else float("inf")
    for name, estimator_cls, section in candidates:
        pipeline = _make_pipeline(_instantiate(estimator_cls, seed, threads), n_threads=threads)
        grid = {f"model__{key}": values for key, values in _grid_config(section, horizon).items()}
        # ``refit=False``: the winning candidate is refit once by ``_refit_best``
        # after the comparison, so GridSearchCV must not fit it again per family.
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
        # BLAS thread count is process-global, so it is set once here; each
        # worker narrows its own OpenMP pool inside ``fit``/``predict``.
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

        # ``neg_*`` scorers report the negated loss; display the loss itself.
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
    """Refit the winning candidate's tuned pipeline on train+validation.

    The refit is sequential, so it uses the default (whole-machine) thread
    pool. The thread-pinned search wrapper is stripped first: the persisted
    artifact must be a plain ``Pipeline`` so ``pipeline.inference`` can
    ``joblib.load`` it without importing this training module.
    """
    template = clone(search.estimator)
    if isinstance(template, _ThreadPinnedPipeline):
        template = Pipeline([(name, clone(step)) for name, step in template.steps])
    return template.set_params(**search.best_params_).fit(X_fit, y_fit)


def _positive_proba(model, X) -> np.ndarray:
    """P(rain) from a *fit* ``predict_proba``, tolerating a single-class fit."""
    proba = model.predict_proba(X)
    if proba.shape[1] == 1:
        return np.full(len(X), float(model.classes_[0]))
    return proba[:, 1]


def _feature_importance(fitted: Pipeline, feature_cols, X, y):
    """Top-15 ``(name, value)`` pairs for the fitted model.

    Forests expose ``feature_importances_``; ElasticNet exposes coefficients;
    ``HistGradientBoosting`` exposes neither, so it gets a *sampled* permutation
    importance (one shuffle per feature on ~30 % of the validation rows): a real
    measured importance at a cost of a few hundred predictions, not a fabricated
    number. When the imputer dropped an all-null column the arrays no longer line
    up with ``feature_cols``, so the imputer's support mask carries the names.
    """
    estimator = fitted.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        values = np.abs(np.ravel(estimator.coef_))
    else:
        from sklearn.inspection import permutation_importance

        sampled = permutation_importance(
            fitted,
            X,
            y,
            n_repeats=1,
            random_state=ML_CONFIG["search"]["seed"],
            max_samples=0.3,
            n_jobs=min(4, os.cpu_count() or 1),
        )
        values = np.clip(np.asarray(sampled.importances_mean, dtype=float), 0.0, None)
        pairs = sorted(zip(feature_cols, values), key=lambda item: item[1], reverse=True)[:15]
        return [(name, float(value)) for name, value in pairs]

    # A column with no observed value in the fit frame is dropped by the
    # imputer (its median is NaN), so map the estimator's positions through the
    # imputer's surviving statistics rather than assuming an identity layout.
    statistics = np.asarray(fitted.named_steps["imputer"].statistics_, dtype=float)
    names = (
        [col for col, kept in zip(feature_cols, ~np.isnan(statistics)) if kept]
        if len(statistics) == len(feature_cols)
        else list(feature_cols)
    )
    if len(names) != len(values):
        names = list(feature_cols[: len(values)])
    pairs = sorted(zip(names, values), key=lambda item: item[1], reverse=True)[:15]
    return [(name, float(value)) for name, value in pairs]


def _fit_and_score(candidates, df, train_df, val_df, test_df, horizon, target_col, kind):
    """Shared body of the temperature/rain trainers (search -> refit -> test)."""
    feature_cols = prepare_features_for_ml(df, target_col, horizon)

    fit_train = train_df[train_df[target_col].notna()]
    fit_val = val_df[val_df[target_col].notna()]
    test_frame = test_df[test_df[target_col].notna()].copy()

    X_train = fit_train[feature_cols]
    y_train = fit_train[target_col].to_numpy(dtype=float)
    X_val = fit_val[feature_cols]
    y_val = fit_val[target_col].to_numpy(dtype=float)

    if kind == "temperature":
        best = _select_candidate(
            candidates,
            X_train,
            y_train,
            X_val,
            y_val,
            scoring="neg_root_mean_squared_error",
            score_name="RMSE",
            horizon=horizon,
            higher_is_better=False,
        )
    else:
        best = _select_candidate(
            candidates,
            X_train,
            y_train,
            X_val,
            y_val,
            scoring="average_precision",
            score_name="AUC-PR",
            horizon=horizon,
            higher_is_better=True,
        )

    best_name, search = best
    model = _refit_best(
        search,
        pd.concat([X_train, X_val]),
        np.concatenate([y_train, y_val]),
    )

    predictions = model.predict(test_frame[feature_cols])
    test_frame["prediction"] = predictions
    if kind == "rain":
        test_frame["probability"] = _positive_proba(model, test_frame[feature_cols])

    params = {
        key.removeprefix("model__"): _json_safe(value) for key, value in search.best_params_.items()
    }
    return model, best_name, feature_cols, test_frame, params


def train_temperature_prediction_model(df, train_df, val_df, test_df, horizon=1):
    target_col = f"target_temp_{horizon}h"

    model, best_name, feature_cols, test_scored, params = _fit_and_score(
        TEMPERATURE_CANDIDATES,
        df,
        train_df,
        val_df,
        test_df,
        horizon,
        target_col,
        "temperature",
    )

    print(f"\n=== BEST MODEL: {best_name} ===")

    y_test = test_scored[target_col].to_numpy(dtype=float)
    predictions = test_scored["prediction"].to_numpy(dtype=float)
    test_rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
    test_mae = float(mean_absolute_error(y_test, predictions))
    test_r2 = float(r2_score(y_test, predictions))

    print("\n=== FINAL TEST SET PERFORMANCE FOR TEMPERATURE MODEL ===")
    print(f"\nTest RMSE: {test_rmse:.4f}")
    print(f"\nTest MAE : {test_mae:.4f}")
    print(f"\nTest R²  : {test_r2:.4f}")

    important_features = _feature_importance(model, feature_cols, test_scored[feature_cols], y_test)
    if important_features:
        print("\nTop 15 Important Features:")
        for feature, importance in important_features:
            print(f"  {feature}: {importance:.4f}")

    # --- honest metrics on the temporal test split (all on ``test_scored``) ---
    persistence_rmse = _persistence_rmse(test_scored, target_col)
    climatology_rmse = _climatology_rmse(train_df, test_scored, target_col)
    skill_score, skill_reference = _skill_score(test_rmse, persistence_rmse, "persistence_rmse")

    residuals = pd.Series(y_test - predictions)
    interval = _interval_offsets(residuals, level=0.8)
    interval_meta = {
        "level": interval["level"],
        "lower_offset": interval["lower_offset"],
        "upper_offset": interval["upper_offset"],
    }

    diagnostics = build_diagnostics(train_df, test_scored, target_col, "temperature")

    return (
        model,
        best_name,
        important_features,
        {
            # Classification-only metrics. ``None`` on a regression slot: the
            # UI renders the AUC rows for every target, and an absent key is
            # indistinguishable from an old document that predates the field —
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
            "coverage": interval["coverage"],
            "n_test": int(len(test_scored)),
        },
        params,
        interval_meta,
        feature_cols,
        diagnostics,
    )


def train_rain_prediction_model(df, train_df, val_df, test_df, horizon=1):
    target_col = f"target_will_rain_{horizon}h"

    model, best_name, feature_cols, test_scored, params = _fit_and_score(
        RAIN_CANDIDATES,
        df,
        train_df,
        val_df,
        test_df,
        horizon,
        target_col,
        "rain",
    )

    print(f"\n=== BEST MODEL: {best_name} ===")

    y_test = test_scored[target_col].to_numpy(dtype=float)
    probability = test_scored["probability"].to_numpy(dtype=float)
    test_auc = float(roc_auc_score(y_test, probability))
    test_pr_auc = float(average_precision_score(y_test, probability))

    print("\n=== FINAL TEST SET PERFORMANCE FOR RAIN MODEL ===")
    print(f"\nTest AUC-ROC: {test_auc:.4f}")
    print(f"\nTest AUC-PR: {test_pr_auc:.4f}")

    print("\nConfusion matrix:")
    print(test_scored.groupby([target_col, "prediction"]).size().to_string())

    important_features = _feature_importance(model, feature_cols, test_scored[feature_cols], y_test)

    # --- honest metrics on the temporal test split (all on ``test_scored``) ---
    brier = _brier_score(test_scored, probability, target_col)
    persistence_brier = _persistence_brier(test_scored, "rain", target_col)
    prevalence = _prevalence(test_scored, target_col)
    # A proper score is compared with a proper reference forecast: the base
    # rate. ``persistence_brier`` is reported below but does not set the skill.
    skill_score, skill_reference = _skill_score(
        brier, _climatology_brier(prevalence), "climatology_brier"
    )

    diagnostics = build_diagnostics(train_df, test_scored, target_col, "rain")

    return (
        model,
        best_name,
        important_features,
        {
            "auc_roc": test_auc,
            "auc_pr": test_pr_auc,
            "brier": brier,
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
    data_snapshot=None,
    diagnostics=None,
    client=None,
):
    """Publish one fitted sklearn pipeline: GridFS artifact + registry doc.

    The artifact ``_id`` is pre-generated so a retried upload cannot duplicate
    the file, and ``pipeline.artifacts.put_artifact`` removes a partial upload
    before the retry. The registry document is the metadata authority and keeps
    the Spark-era shape plus ``artifact_format`` so inference can refuse an old
    zipped ``PipelineModel`` it cannot deserialise.
    """
    owns_client = client is None
    if owns_client:
        client = MongoClient(mongo_uri())

    try:
        db = client[db_name]
        fs = GridFS(db)

        moment = datetime.now()
        version = version or moment.strftime("%Y%m%d_%H%M%S")
        file_id = ObjectId()
        payload = {
            "format": ARTIFACT_FORMAT,
            "kind": target,
            "horizon": int(horizon),
            "features": list(features),
            "pipeline": model,
        }
        run_with_mongo_retries(
            lambda: artifacts.put_artifact(fs, file_id, model_name, version, payload),
            label="upload model to GridFS",
        )
        print(f"Successfully uploaded model artifact to GridFS with file_id: {file_id}")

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
        if data_snapshot:
            metadata["data_snapshot"] = _json_safe(data_snapshot)
        if diagnostics:
            metadata["diagnostics"] = _json_safe(diagnostics)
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


def main(client=None):
    owns_client = client is None
    if owns_client:
        client = MongoClient(mongo_uri())

    try:
        db = client[DB_NAME]
        df = run_with_mongo_retries(lambda: load_features(db), label="load training features")

        horizons = FEATURES_CONFIG["target_horizons"]

        for horizon in horizons:
            print(f"\n=== Training models with {horizon}h prediction horizon ===\n")

            # Drop only this horizon's labels: with several horizons a blanket
            # drop would discard the newest rows for every long horizon.
            label_cols = [f"target_temp_{horizon}h", f"target_will_rain_{horizon}h"]
            horizon_df = df.dropna(subset=label_cols)

            # Split per horizon, then share the frames with both trainers.
            train_df, val_df, test_df, split_meta = temporal_split(horizon_df)
            print(
                f"Train size: {len(train_df)}, "
                f"Validation size: {len(val_df)}, "
                f"Test size: {len(test_df)}"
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
            ) = train_temperature_prediction_model(horizon_df, train_df, val_df, test_df, horizon)
            (
                rain_model,
                rain_model_name,
                rain_features,
                rain_metrics,
                rain_params,
                _,
                _,
                rain_diagnostics,
            ) = train_rain_prediction_model(horizon_df, train_df, val_df, test_df, horizon)

            # One snapshot of this horizon's training frame; both models were
            # trained on the same rows and the same feature list.
            data_snapshot = _build_data_snapshot(horizon_df, temp_feature_cols)

            version = datetime.now().strftime("%Y%m%d_%H%M%S")

            # --- persist to GridFS (used by pipeline/inference.py) ---
            save_model(
                temp_model,
                model_name("temp", horizon, temp_model_name),
                model_type=temp_model_name,
                target="temperature",
                horizon=horizon,
                features=temp_feature_cols,
                version=version,
                metrics=temp_metrics,
                important_features=temp_features,
                params=temp_params,
                split=split_meta,
                interval=temp_interval,
                data_snapshot=data_snapshot,
                diagnostics=temp_diagnostics,
                client=client,
            )
            save_model(
                rain_model,
                model_name("rain", horizon, rain_model_name),
                model_type=rain_model_name,
                target="rain",
                horizon=horizon,
                features=temp_feature_cols,
                version=version,
                metrics=rain_metrics,
                important_features=rain_features,
                params=rain_params,
                split=split_meta,
                data_snapshot=data_snapshot,
                diagnostics=rain_diagnostics,
                client=client,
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
