"""Online covariate drift monitoring for serving vs training reference windows.

Computes three complementary distribution-shift statistics on the core physical
serving features (``temperature``, ``pressure_msl``, ``humidity``,
``wind_speed``, ``rain``):

- **Quantile PSI** (Population Stability Index on quantile-derived bin edges,
  with physical rain-intensity bins for zero-inflated precipitation/rain);
- **Two-sample Kolmogorov-Smirnov statistic & p-value** (``scipy.stats.ks_2samp``);
- **1D Wasserstein distance** (Earth Mover's Distance in physical units, e.g.
  degrees Celsius or hPa).

Pure helpers can be imported by ``pipeline.train`` (for offline train-vs-test
quantile PSI and compact training reference summaries) as well as invoked as a
standalone lightweight stage (``python -m pipeline.drift``) that persists a
bounded report into the ``drift_reports`` collection.
"""

from __future__ import annotations

import argparse
import logging
import math
from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from pymongo import MongoClient
from scipy import stats

from pipeline import settings
from pipeline.mongo_retry import run_with_mongo_retries

logger = logging.getLogger(__name__)

#: Core physical serving features monitored for online covariate drift.
CORE_DRIFT_FEATURES: tuple[str, ...] = (
    "temperature",
    "pressure_msl",
    "humidity",
    "wind_speed",
    "rain",
)

#: Zero-inflated precipitation features that use physical intensity cutpoints
#: rather than quantiles (90%+ zero rows would collapse quantile edges to 0.0).
ZERO_INFLATED_FEATURES: frozenset[str] = frozenset({"rain", "precipitation"})

#: Finite inner cutpoints (mm) for zero-inflated rain/precipitation features:
#: bin 0: <= 0.0 (dry), bin 1: (0, 0.1] (trace), bin 2: (0.1, 1.0] (light),
#: bin 3: (1.0, 4.0] (moderate), bin 4: (4.0, 10.0] (heavy), bin 5: > 10.0.
ZERO_INFLATED_INNER_EDGES: tuple[float, ...] = (1e-9, 0.1, 1.0, 4.0, 10.0)

#: Standard PSI interpretation thresholds.
PSI_WARN_THRESHOLD: float = 0.10
PSI_DRIFT_THRESHOLD: float = 0.25

#: Default windows (in days) for online serving vs reference comparison.
DEFAULT_SERVING_WINDOW_DAYS: int = 7
DEFAULT_REFERENCE_WINDOW_DAYS: int = 180

#: Maximum number of historical drift reports kept in ``drift_reports``.
DEFAULT_KEEP_REPORTS: int = 30

#: Minimum non-null finite samples required to compute PSI.
MIN_PSI_SAMPLES: int = 10

#: Minimum non-null finite samples required to compute KS / Wasserstein.
MIN_DIST_SAMPLES: int = 2

#: Default number of quantile bins for continuous features.
DEFAULT_N_BINS: int = 10

#: Floor for empty bin probabilities to keep log(p / q) finite.
PSI_EPS: float = 1e-6


def _finite_array(values) -> np.ndarray:
    """Coerce *values* to a 1D float64 array containing only finite numbers."""
    if values is None:
        return np.empty(0, dtype=float)
    arr = np.asarray(values, dtype=float).ravel()
    if arr.size == 0:
        return arr
    return arr[np.isfinite(arr)]


def _safe_float(value) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def compute_inner_edges(
    reference_values,
    *,
    n_bins: int = DEFAULT_N_BINS,
    feature_name: str | None = None,
) -> list[float] | None:
    """Return strictly increasing finite inner cutpoints derived from *reference_values*.

    With ``k - 1`` inner cutpoints, ``np.searchsorted(inner_edges, x, side="right")``
    maps every real value into ``[0, k - 1]`` without ever storing ``+/-inf`` in
    JSON/BSON. Returns ``None`` when the reference is too small or constant.
    """
    ref = _finite_array(reference_values)
    if ref.size < MIN_PSI_SAMPLES:
        return None
    if float(ref.max()) <= float(ref.min()):
        return None

    if feature_name in ZERO_INFLATED_FEATURES:
        return [float(edge) for edge in ZERO_INFLATED_INNER_EDGES]

    quantiles = np.linspace(0.0, 1.0, max(2, int(n_bins)) + 1)
    raw_edges = np.quantile(ref, quantiles)
    # Use unique interior cutpoints so constant tails / ties do not create
    # zero-width bins while preserving full support across (-inf, +inf).
    unique_edges = np.unique(raw_edges)
    if unique_edges.size < 2:
        return None
    inner = unique_edges[1:-1]
    if inner.size == 0:
        inner = np.array([(float(unique_edges[0]) + float(unique_edges[-1])) / 2.0])
    return [float(edge) for edge in inner]


def _bin_probabilities(values: np.ndarray, inner_edges: Sequence[float]) -> np.ndarray:
    n_bins = len(inner_edges) + 1
    indices = np.searchsorted(np.asarray(inner_edges, dtype=float), values, side="right")
    counts = np.bincount(indices, minlength=n_bins).astype(float)
    return counts / float(values.size)


def psi_from_probabilities(
    reference_probs: Sequence[float],
    current_probs: Sequence[float],
    *,
    eps: float = PSI_EPS,
) -> float:
    """Compute PSI between two aligned discrete bin distributions."""
    psi = 0.0
    for ref_raw, cur_raw in zip(reference_probs, current_probs):
        ref_p = max(float(ref_raw), eps)
        cur_p = max(float(cur_raw), eps)
        psi += (cur_p - ref_p) * math.log(cur_p / ref_p)
    return float(max(0.0, psi))


def compute_quantile_psi(
    reference_values,
    current_values,
    *,
    n_bins: int = DEFAULT_N_BINS,
    eps: float = PSI_EPS,
    feature_name: str | None = None,
    inner_edges: Sequence[float] | None = None,
) -> float | None:
    """Quantile-binned Population Stability Index of *current_values* vs *reference_values*.

    Returns ``None`` when either sample has fewer than ``MIN_PSI_SAMPLES``
    finite observations or when the reference feature is constant.
    """
    ref = _finite_array(reference_values)
    cur = _finite_array(current_values)
    if ref.size < MIN_PSI_SAMPLES or cur.size < MIN_PSI_SAMPLES:
        return None

    edges = (
        list(inner_edges)
        if inner_edges is not None
        else compute_inner_edges(ref, n_bins=n_bins, feature_name=feature_name)
    )
    if not edges:
        return None

    ref_probs = _bin_probabilities(ref, edges)
    cur_probs = _bin_probabilities(cur, edges)
    return psi_from_probabilities(ref_probs, cur_probs, eps=eps)


def compute_ks_statistic(reference_values, current_values) -> tuple[float | None, float | None]:
    """Two-sample Kolmogorov-Smirnov ``(statistic, pvalue)``; ``(None, None)`` if sparse."""
    ref = _finite_array(reference_values)
    cur = _finite_array(current_values)
    if ref.size < MIN_DIST_SAMPLES or cur.size < MIN_DIST_SAMPLES:
        return None, None
    result = stats.ks_2samp(ref, cur)
    return _safe_float(result.statistic), _safe_float(result.pvalue)


def compute_wasserstein_distance(reference_values, current_values) -> float | None:
    """1D Wasserstein (Earth Mover's) distance in physical feature units."""
    ref = _finite_array(reference_values)
    cur = _finite_array(current_values)
    if ref.size < MIN_DIST_SAMPLES or cur.size < MIN_DIST_SAMPLES:
        return None
    return _safe_float(stats.wasserstein_distance(ref, cur))


def drift_status(psi: float | None) -> str:
    """Classify a feature PSI into ``ok`` / ``warn`` / ``drift`` / ``insufficient_data``."""
    if psi is None or not math.isfinite(psi):
        return "insufficient_data"
    if psi >= PSI_DRIFT_THRESHOLD:
        return "drift"
    if psi >= PSI_WARN_THRESHOLD:
        return "warn"
    return "ok"


def build_reference_distribution(
    reference_df: pd.DataFrame,
    features: Iterable[str] = CORE_DRIFT_FEATURES,
    *,
    n_bins: int = DEFAULT_N_BINS,
) -> dict[str, dict]:
    """Build a compact training-reference summary suitable for ``model_registry``.

    Stores only finite inner bin edges, bin probabilities, summary moments and
    decile quantiles (~1 KB total across all core features).
    """
    summary: dict[str, dict] = {}
    for col in features:
        if col not in reference_df.columns:
            continue
        vals = _finite_array(reference_df[col].to_numpy(dtype=float, na_value=np.nan))
        if vals.size < MIN_PSI_SAMPLES:
            continue
        edges = compute_inner_edges(vals, n_bins=n_bins, feature_name=col)
        if not edges:
            continue
        probs = _bin_probabilities(vals, edges)
        p10, p25, p50, p75, p90 = np.quantile(vals, [0.10, 0.25, 0.50, 0.75, 0.90])
        summary[col] = {
            "inner_edges": [float(e) for e in edges],
            "bin_probs": [float(p) for p in probs],
            "n": int(vals.size),
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "quantiles": {
                "p10": float(p10),
                "p25": float(p25),
                "p50": float(p50),
                "p75": float(p75),
                "p90": float(p90),
            },
        }
    return summary


def compute_feature_drift(
    reference_df: pd.DataFrame,
    serving_df: pd.DataFrame,
    *,
    features: Iterable[str] = CORE_DRIFT_FEATURES,
    n_bins: int = DEFAULT_N_BINS,
) -> dict[str, dict]:
    """Compute quantile PSI, KS statistic/p-value, and Wasserstein per feature."""
    results: dict[str, dict] = {}
    for col in features:
        ref_vals = (
            _finite_array(reference_df[col].to_numpy(dtype=float, na_value=np.nan))
            if col in reference_df.columns
            else np.empty(0, dtype=float)
        )
        cur_vals = (
            _finite_array(serving_df[col].to_numpy(dtype=float, na_value=np.nan))
            if col in serving_df.columns
            else np.empty(0, dtype=float)
        )

        psi = compute_quantile_psi(ref_vals, cur_vals, n_bins=n_bins, feature_name=col)
        ks_stat, ks_pvalue = compute_ks_statistic(ref_vals, cur_vals)
        wasserstein = compute_wasserstein_distance(ref_vals, cur_vals)

        results[col] = {
            "psi": psi,
            "ks_stat": ks_stat,
            "ks_pvalue": ks_pvalue,
            "wasserstein": wasserstein,
            "status": drift_status(psi),
            "n_reference": int(ref_vals.size),
            "n_serving": int(cur_vals.size),
            "reference_mean": _safe_float(np.mean(ref_vals)) if ref_vals.size else None,
            "serving_mean": _safe_float(np.mean(cur_vals)) if cur_vals.size else None,
            "reference_std": _safe_float(np.std(ref_vals)) if ref_vals.size else None,
            "serving_std": _safe_float(np.std(cur_vals)) if cur_vals.size else None,
        }
    return results


def compute_drift_from_reference(
    reference_distribution: dict[str, dict],
    serving_df: pd.DataFrame,
    *,
    features: Iterable[str] = CORE_DRIFT_FEATURES,
) -> dict[str, dict]:
    """Compute serving PSI against a precomputed ``model_registry.reference_distribution``."""
    results: dict[str, dict] = {}
    for col in features:
        ref_spec = reference_distribution.get(col)
        cur_vals = (
            _finite_array(serving_df[col].to_numpy(dtype=float, na_value=np.nan))
            if col in serving_df.columns
            else np.empty(0, dtype=float)
        )
        if not ref_spec or cur_vals.size < MIN_PSI_SAMPLES:
            results[col] = {
                "psi": None,
                "ks_stat": None,
                "ks_pvalue": None,
                "wasserstein": None,
                "status": "insufficient_data",
                "n_reference": int(ref_spec.get("n", 0)) if isinstance(ref_spec, dict) else 0,
                "n_serving": int(cur_vals.size),
                "reference_mean": ref_spec.get("mean") if isinstance(ref_spec, dict) else None,
                "serving_mean": _safe_float(np.mean(cur_vals)) if cur_vals.size else None,
                "reference_std": ref_spec.get("std") if isinstance(ref_spec, dict) else None,
                "serving_std": _safe_float(np.std(cur_vals)) if cur_vals.size else None,
            }
            continue

        edges = ref_spec["inner_edges"]
        ref_probs = ref_spec["bin_probs"]
        cur_probs = _bin_probabilities(cur_vals, edges)
        psi = psi_from_probabilities(ref_probs, cur_probs)
        ref_mean = _safe_float(ref_spec.get("mean"))
        cur_mean = _safe_float(np.mean(cur_vals))
        results[col] = {
            "psi": psi,
            "ks_stat": None,
            "ks_pvalue": None,
            "wasserstein": (
                abs(cur_mean - ref_mean) if cur_mean is not None and ref_mean is not None else None
            ),
            "status": drift_status(psi),
            "n_reference": int(ref_spec.get("n", 0)),
            "n_serving": int(cur_vals.size),
            "reference_mean": ref_mean,
            "serving_mean": cur_mean,
            "reference_std": _safe_float(ref_spec.get("std")),
            "serving_std": _safe_float(np.std(cur_vals)),
        }
    return results


def _overall_status(feature_results: dict[str, dict]) -> tuple[str, float | None]:
    psi_values = [
        info["psi"]
        for info in feature_results.values()
        if isinstance(info.get("psi"), (int, float)) and math.isfinite(info["psi"])
    ]
    if not psi_values:
        return "insufficient_data", None
    max_psi = float(max(psi_values))
    return drift_status(max_psi), max_psi


def build_drift_report(
    reference_df: pd.DataFrame,
    serving_df: pd.DataFrame,
    *,
    features: Iterable[str] = CORE_DRIFT_FEATURES,
    serving_window_days: int = DEFAULT_SERVING_WINDOW_DAYS,
    reference_window_days: int = DEFAULT_REFERENCE_WINDOW_DAYS,
    now: datetime | None = None,
    report_id: str | None = None,
    model_versions: dict[str, str] | None = None,
) -> dict:
    """Assemble a BSON-ready ``drift_reports`` document."""
    moment = now or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    else:
        moment = moment.astimezone(timezone.utc)

    feature_list = tuple(features)
    feature_results = compute_feature_drift(reference_df, serving_df, features=feature_list)
    overall, max_psi = _overall_status(feature_results)

    return {
        "_id": report_id or f"drift_{moment.strftime('%Y%m%d_%H%M%S')}",
        "generated_at": moment,
        "serving_window_days": int(serving_window_days),
        "reference_window_days": int(reference_window_days),
        "n_reference": int(len(reference_df)),
        "n_serving": int(len(serving_df)),
        "overall_status": overall,
        "max_psi": max_psi,
        "features": feature_results,
        "drift_psi": {col: info["psi"] for col, info in feature_results.items()},
        "model_versions": dict(model_versions or {}),
    }


def _split_reference_and_serving(
    frame: pd.DataFrame,
    *,
    serving_window_days: int = DEFAULT_SERVING_WINDOW_DAYS,
    reference_window_days: int = DEFAULT_REFERENCE_WINDOW_DAYS,
    now: datetime | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Partition *frame* into training-reference vs recent serving windows."""
    if frame.empty or "timestamp" not in frame.columns:
        return pd.DataFrame(columns=frame.columns), pd.DataFrame(columns=frame.columns)

    stamps = pd.to_datetime(frame["timestamp"], utc=True, format="mixed")
    valid = stamps.notna()
    frame = frame.loc[valid]
    stamps = stamps.loc[valid]
    if frame.empty:
        return frame.copy(), frame.copy()

    anchor = stamps.max()
    if now is not None:
        now_ts = pd.Timestamp(now)
        if now_ts.tzinfo is None:
            now_ts = now_ts.tz_localize("UTC")
        else:
            now_ts = now_ts.tz_convert("UTC")
        anchor = min(anchor, now_ts)

    serving_start = anchor - timedelta(days=int(serving_window_days))
    ref_start = anchor - timedelta(days=int(reference_window_days))

    serving_df = frame[(stamps >= serving_start) & (stamps <= anchor)]
    reference_df = frame[(stamps >= ref_start) & (stamps < serving_start)]
    return reference_df, serving_df


def persist_drift_report(
    db,
    report: dict,
    *,
    keep_reports: int = DEFAULT_KEEP_REPORTS,
) -> str:
    """Upsert *report* into ``drift_reports`` and bound collection size."""
    collection = db[settings.DRIFT_REPORTS_COLLECTION]
    run_with_mongo_retries(
        lambda: collection.replace_one({"_id": report["_id"]}, report, upsert=True),
        label=f"{settings.DRIFT_REPORTS_COLLECTION} upsert",
    )

    if keep_reports and keep_reports > 0:
        try:
            existing = run_with_mongo_retries(
                lambda: list(collection.find({}, {"_id": 1, "generated_at": 1})),
                label=f"{settings.DRIFT_REPORTS_COLLECTION} prune list",
            )
            if len(existing) > keep_reports:
                ordered = sorted(
                    existing,
                    key=lambda doc: (
                        doc.get("generated_at").replace(tzinfo=timezone.utc)
                        if isinstance(doc.get("generated_at"), datetime)
                        and doc["generated_at"].tzinfo is None
                        else (doc.get("generated_at") or datetime.min.replace(tzinfo=timezone.utc))
                    ),
                    reverse=True,
                )
                stale_ids = [doc["_id"] for doc in ordered[keep_reports:]]
                if stale_ids:
                    run_with_mongo_retries(
                        lambda: collection.delete_many({"_id": {"$in": stale_ids}}),
                        label=f"{settings.DRIFT_REPORTS_COLLECTION} prune delete",
                    )
        except Exception as exc:  # noqa: BLE001 - pruning is non-fatal
            logger.warning(
                "Could not prune old %s docs (%s: %s).",
                settings.DRIFT_REPORTS_COLLECTION,
                type(exc).__name__,
                exc,
            )

    return str(report["_id"])


def run_drift_check(
    db,
    *,
    serving_window_days: int = DEFAULT_SERVING_WINDOW_DAYS,
    reference_window_days: int = DEFAULT_REFERENCE_WINDOW_DAYS,
    features: Iterable[str] = CORE_DRIFT_FEATURES,
    now: datetime | None = None,
    dry_run: bool = False,
) -> dict:
    """Read projected ``weather_features``, compute online drift, and persist report."""
    feature_list = tuple(features)
    projection = {"_id": 0, "timestamp": 1, **{col: 1 for col in feature_list}}
    docs = run_with_mongo_retries(
        lambda: list(db[settings.FEATURES_COLLECTION].find({}, projection)),
        label=f"{settings.FEATURES_COLLECTION} drift read",
    )
    frame = pd.DataFrame(docs)
    reference_df, serving_df = _split_reference_and_serving(
        frame,
        serving_window_days=serving_window_days,
        reference_window_days=reference_window_days,
        now=now,
    )
    report = build_drift_report(
        reference_df,
        serving_df,
        features=feature_list,
        serving_window_days=serving_window_days,
        reference_window_days=reference_window_days,
        now=now,
    )
    if not dry_run:
        persist_drift_report(db, report)
        logger.info(
            "Persisted drift report %s (status=%s, max_psi=%s, ref=%d, serving=%d).",
            report["_id"],
            report["overall_status"],
            report["max_psi"],
            report["n_reference"],
            report["n_serving"],
        )
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Compute online serving vs reference covariate drift and store in drift_reports."
        )
    )
    parser.add_argument("--serving-days", type=int, default=DEFAULT_SERVING_WINDOW_DAYS)
    parser.add_argument("--reference-days", type=int, default=DEFAULT_REFERENCE_WINDOW_DAYS)
    parser.add_argument("--dry-run", action="store_true", help="compute without writing to MongoDB")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s -- %(message)s",
    )
    args = parse_args(argv)
    uri = settings.mongo_uri()
    if not uri:
        raise RuntimeError("MONGO_URI (or MONGO_URL) is not set; drift check needs MongoDB.")

    client = MongoClient(uri)
    try:
        report = run_drift_check(
            client[settings.DB_NAME],
            serving_window_days=args.serving_days,
            reference_window_days=args.reference_days,
            dry_run=args.dry_run,
        )
        logger.info(
            "Drift summary: status=%s max_psi=%s", report["overall_status"], report["max_psi"]
        )
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
