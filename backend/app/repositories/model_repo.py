"""MongoDB access for ``model_registry`` and MLOps telemetry collections.

Covers four read-only collections written by ``pipeline/`` and ``scripts/``:
* ``model_registry`` — trained artifacts, metrics, diagnostics, promotion audit.
* ``prediction_errors`` — closed-loop verified production forecast errors.
* ``model_shadow`` — live Champion vs Challenger shadow A/B comparisons.
* ``drift_reports`` — online serving covariate/concept drift snapshots.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import Depends
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.core.coerce import as_utc, sanitize_json_value, to_float, to_int
from app.db.mongo import DEFAULT_QUERY_MAX_TIME_MS, get_db
from app.schemas.models import (
    CityVerification,
    DailyVerificationPoint,
    DriftReportSummary,
    DriftResponse,
    DriftStatus,
    FeatureDrift,
    HorizonVerification,
    ModelCalibration,
    ModelDataSnapshot,
    ModelDiagnostics,
    ModelDriftEntry,
    ModelInfo,
    ModelLineage,
    ModelMetrics,
    ModelPromotion,
    ShadowComparison,
    ShadowResponse,
    ShadowSummary,
    SliceMetric,
    VerificationMetrics,
    VerificationResponse,
)

# e.g. temp_prediction_1h_GradientBoostedTrees / rain_prediction_3h_RandomForest
_NAME_RE = re.compile(r"^(?P<kind>temp|rain)_prediction_(?P<horizon>\d+)h", re.IGNORECASE)

_TARGETS = {"temp": "temperature", "rain": "rain"}

#: Ordering rank for registry listings so production champions are never
#: truncated behind older or noisier staging/superseded runs.
_STAGE_RANK: dict[str, int] = {
    "production": 0,
    "staging": 1,
    "superseded": 2,
}

#: Standard PSI thresholds (matching the frontend drift badge).
PSI_WARN_THRESHOLD = 0.10
PSI_DRIFT_THRESHOLD = 0.25

#: A slim listing drops the three slice arrays and the 100+ feature-name list
#: inside ``data_snapshot`` while keeping ``drift_psi`` and compact model-card
#: fields (``feature_importance``, ``params``, ``lineage``, ``promotion``, ``calibration``).
SLIM_PROJECTION: dict[str, int] = {
    "diagnostics.by_city": 0,
    "diagnostics.by_hour_of_day": 0,
    "diagnostics.by_rain_bucket": 0,
    "data_snapshot.features": 0,
}


def _target_from_name(name: str) -> str | None:
    match = _NAME_RE.match(name)
    return _TARGETS.get(match.group("kind").lower()) if match else None


def _horizon_from_name(name: str) -> int | None:
    match = _NAME_RE.match(name)
    return int(match.group("horizon")) if match else None


def _drift_status(psi: float | None) -> DriftStatus:
    if psi is None:
        return "unknown"
    if psi >= PSI_DRIFT_THRESHOLD:
        return "drift"
    if psi >= PSI_WARN_THRESHOLD:
        return "warn"
    return "ok"


def _worst_drift_status(statuses: list[DriftStatus]) -> DriftStatus:
    order: dict[DriftStatus, int] = {"unknown": 0, "ok": 1, "warn": 2, "drift": 3}
    if not statuses:
        return "unknown"
    return max(statuses, key=order.__getitem__)


def _slice_metrics(raw: Any) -> list[SliceMetric]:
    """Map a registry list of slice dicts; a malformed entry is dropped."""
    if not isinstance(raw, list):
        return []
    slices: list[SliceMetric] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        label = item.get("label")
        if not isinstance(label, str):
            continue
        slices.append(
            SliceMetric(
                label=label,
                n=to_int(item.get("n")) or 0,
                rmse=to_float(item.get("rmse")),
                mae=to_float(item.get("mae")),
                bias=to_float(item.get("bias")),
                brier=to_float(item.get("brier")),
            )
        )
    return slices


def _diagnostics_from_doc(raw: Any) -> ModelDiagnostics | None:
    """Map the additive Batch 4 ``diagnostics`` block; legacy docs -> None."""
    if not isinstance(raw, dict):
        return None
    drift = raw.get("drift_psi")
    return ModelDiagnostics(
        by_city=_slice_metrics(raw.get("by_city")),
        by_hour_of_day=_slice_metrics(raw.get("by_hour_of_day")),
        by_rain_bucket=_slice_metrics(raw.get("by_rain_bucket")),
        drift_psi=(
            {str(key): to_float(value) for key, value in drift.items()}
            if isinstance(drift, dict)
            else {}
        ),
    )


def max_drift_psi(diagnostics: ModelDiagnostics | None) -> float | None:
    """Largest non-null PSI across features; ``None`` when the registry has none."""
    if diagnostics is None:
        return None
    values = [value for value in diagnostics.drift_psi.values() if value is not None]
    return max(values) if values else None


def _feature_importance_from_doc(raw: Any) -> dict[str, float] | None:
    """Normalize ``feature_importance`` from list-of-dicts or mapping into ``dict[str, float]``."""
    mapped: dict[str, float] = {}
    if isinstance(raw, dict):
        for key, value in raw.items():
            parsed = to_float(value)
            if isinstance(key, str) and key and parsed is not None:
                mapped[key] = parsed
    elif isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            name = item.get("name") or item.get("feature")
            parsed = to_float(item.get("importance"))
            if isinstance(name, str) and name and parsed is not None:
                mapped[name] = parsed
    return mapped or None


def _data_snapshot_from_doc(raw: Any, *, slim: bool) -> ModelDataSnapshot | None:
    if not isinstance(raw, dict):
        return None
    snapshot = sanitize_json_value(raw)
    if not isinstance(snapshot, dict):
        return None
    normalized: dict[str, Any] = dict(snapshot)
    if "from_ts" not in normalized and isinstance(normalized.get("from"), str):
        normalized["from_ts"] = normalized["from"]
    if "to_ts" not in normalized and isinstance(normalized.get("to"), str):
        normalized["to_ts"] = normalized["to"]
    raw_cities = normalized.get("cities")
    if isinstance(raw_cities, int) and not isinstance(raw_cities, bool):
        normalized["city_count"] = raw_cities
        normalized.pop("cities", None)
    elif isinstance(raw_cities, list):
        city_list = [str(item) for item in raw_cities if isinstance(item, str)]
        normalized["cities"] = city_list
        normalized.setdefault("city_count", len(city_list))
    else:
        normalized.pop("cities", None)
    features = normalized.get("features")
    if isinstance(features, list):
        normalized.setdefault("feature_count", len(features))
        if slim:
            normalized.pop("features", None)
        else:
            normalized["features"] = [str(item) for item in features if isinstance(item, str)]
    else:
        normalized.pop("features", None)
    normalized["rows"] = to_int(normalized.get("rows"))
    normalized["feature_count"] = to_int(normalized.get("feature_count"))
    normalized["city_count"] = to_int(normalized.get("city_count"))
    return ModelDataSnapshot.model_validate(normalized)


def _promotion_from_doc(doc: dict[str, Any]) -> ModelPromotion | None:
    raw_nested = doc.get("promotion")
    nested: dict[str, Any] = raw_nested if isinstance(raw_nested, dict) else {}
    promoted_at = as_utc(nested.get("promoted_at") or doc.get("promoted_at"))
    promoted_by_raw = nested.get("promoted_by") or doc.get("promoted_by")
    promoted_by = promoted_by_raw if isinstance(promoted_by_raw, str) and promoted_by_raw else None
    superseded_at = as_utc(nested.get("superseded_at") or doc.get("superseded_at"))
    superseded_via_raw = nested.get("superseded_via") or doc.get("superseded_via")
    superseded_via = (
        superseded_via_raw if isinstance(superseded_via_raw, str) and superseded_via_raw else None
    )
    reason_raw = nested.get("reason") or doc.get("promotion_reason")
    reason = reason_raw if isinstance(reason_raw, str) and reason_raw else None
    if all(
        item is None for item in (promoted_at, promoted_by, superseded_at, superseded_via, reason)
    ):
        return None
    return ModelPromotion(
        promoted_at=promoted_at,
        promoted_by=promoted_by,
        superseded_at=superseded_at,
        superseded_via=superseded_via,
        reason=reason,
    )


def _lineage_from_doc(raw: Any) -> ModelLineage | None:
    cleaned = _sanitized_dict(raw)
    if cleaned is None:
        return None
    return ModelLineage.model_validate(cleaned)


def _calibration_from_doc(raw: Any) -> ModelCalibration | None:
    cleaned = _sanitized_dict(raw)
    if cleaned is None:
        return None
    return ModelCalibration.model_validate(cleaned)


def _sanitized_dict(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    cleaned = sanitize_json_value(raw)
    return cleaned if isinstance(cleaned, dict) else None


def model_from_doc(doc: dict[str, Any], *, slim: bool = False) -> ModelInfo | None:
    """``model_registry`` document -> ModelInfo.

    ``slim`` maps the drift maximum and compact model-card fields while leaving
    the bulky per-slice diagnostics arrays out of the response.
    """
    name = doc.get("model_name") or doc.get("name")
    if not name:
        return None

    raw_metrics = doc.get("metrics")
    metrics = None
    if isinstance(raw_metrics, dict):
        metrics = ModelMetrics(
            rmse=to_float(raw_metrics.get("rmse")),
            mae=to_float(raw_metrics.get("mae")),
            r2=to_float(raw_metrics.get("r2")),
            persistence_rmse=to_float(raw_metrics.get("persistence_rmse")),
            climatology_rmse=to_float(raw_metrics.get("climatology_rmse")),
            skill_score=to_float(raw_metrics.get("skill_score")),
            skill_reference=(
                raw_metrics["skill_reference"]
                if isinstance(raw_metrics.get("skill_reference"), str)
                else None
            ),
            brier=to_float(raw_metrics.get("brier")),
            persistence_brier=to_float(raw_metrics.get("persistence_brier")),
            prevalence=to_float(raw_metrics.get("prevalence")),
            coverage=to_float(raw_metrics.get("coverage")),
            auc_roc=to_float(raw_metrics.get("auc_roc")),
            auc_pr=to_float(raw_metrics.get("auc_pr")),
            n_test=to_int(raw_metrics.get("n_test")),
        )

    commit = doc.get("commit")
    model_type = doc.get("model_type")
    artifact_format = doc.get("artifact_format")
    diagnostics = _diagnostics_from_doc(doc.get("diagnostics"))
    return ModelInfo(
        name=name,
        version=doc.get("version"),
        target=doc.get("target") or _target_from_name(name),
        horizon_hours=to_int(doc.get("horizon_hours")) or _horizon_from_name(name),
        created_at=as_utc(doc.get("timestamp")),
        metrics=metrics,
        stage=doc.get("stage") or doc.get("current_stage"),
        split=_sanitized_dict(doc.get("split")),
        interval=_sanitized_dict(doc.get("interval")),
        commit=commit if isinstance(commit, str) else None,
        diagnostics=None if slim else diagnostics,
        drift_psi_max=max_drift_psi(diagnostics),
        model_type=model_type if isinstance(model_type, str) and model_type else None,
        artifact_format=(
            artifact_format if isinstance(artifact_format, str) and artifact_format else None
        ),
        feature_importance=_feature_importance_from_doc(doc.get("feature_importance")),
        params=_sanitized_dict(doc.get("params")),
        data_snapshot=_data_snapshot_from_doc(doc.get("data_snapshot"), slim=slim),
        lineage=_lineage_from_doc(doc.get("lineage")),
        promotion=_promotion_from_doc(doc),
        calibration=_calibration_from_doc(doc.get("calibration")),
    )


def _model_sort_key(model: ModelInfo) -> tuple[int, float, str]:
    rank = _STAGE_RANK.get(model.stage or "", 3)
    ts_key = -model.created_at.timestamp() if model.created_at is not None else float("inf")
    return (rank, ts_key, model.name)


def _doc_identity(doc: dict[str, Any]) -> Any:
    if "_id" in doc and doc["_id"] is not None:
        return ("_id", doc["_id"])
    return (
        "meta",
        doc.get("model_name") or doc.get("name"),
        doc.get("version"),
        doc.get("timestamp"),
        doc.get("stage") or doc.get("current_stage"),
    )


# ---------------------------------------------------------------------------
# Verification accumulator helpers
# ---------------------------------------------------------------------------


@dataclass
class _VerificationAcc:
    n: int = 0
    sum_abs_err: float = 0.0
    sum_sq_err: float = 0.0
    sum_err: float = 0.0
    paired_n: int = 0
    sum_abs_err_paired: float = 0.0
    sum_abs_pers_err: float = 0.0
    interval_n: int = 0
    covered_n: int = 0
    width_n: int = 0
    sum_width: float = 0.0
    interval_level: float | None = None
    rain_n: int = 0
    sum_brier: float = 0.0
    latest_target_at: datetime | None = None

    def merge_group(self, group: dict[str, Any]) -> None:
        self.n += to_int(group.get("n")) or 0
        self.sum_abs_err += to_float(group.get("sum_abs_err")) or 0.0
        self.sum_sq_err += to_float(group.get("sum_sq_err")) or 0.0
        self.sum_err += to_float(group.get("sum_err")) or 0.0
        self.paired_n += to_int(group.get("paired_n")) or 0
        self.sum_abs_err_paired += to_float(group.get("sum_abs_err_paired")) or 0.0
        self.sum_abs_pers_err += to_float(group.get("sum_abs_pers_err")) or 0.0
        self.interval_n += to_int(group.get("interval_n")) or 0
        self.covered_n += to_int(group.get("covered_n")) or 0
        self.width_n += to_int(group.get("width_n")) or 0
        self.sum_width += to_float(group.get("sum_width")) or 0.0
        level = to_float(group.get("interval_level"))
        if level is not None and self.interval_level is None:
            self.interval_level = level
        self.rain_n += to_int(group.get("rain_n")) or 0
        self.sum_brier += to_float(group.get("sum_brier")) or 0.0
        ts = as_utc(group.get("latest_target_at"))
        if ts is not None and (self.latest_target_at is None or ts > self.latest_target_at):
            self.latest_target_at = ts

    def to_metrics(self) -> VerificationMetrics:
        mae = round(self.sum_abs_err / self.n, 3) if self.n else None
        rmse = round(math.sqrt(self.sum_sq_err / self.n), 3) if self.n else None
        bias = round(self.sum_err / self.n, 3) if self.n else None
        persistence_mae: float | None = None
        skill_score: float | None = None
        if self.paired_n:
            persistence_mae_raw = self.sum_abs_pers_err / self.paired_n
            model_paired_raw = self.sum_abs_err_paired / self.paired_n
            persistence_mae = round(persistence_mae_raw, 3)
            if persistence_mae_raw > 0:
                skill_score = round(1.0 - (model_paired_raw / persistence_mae_raw), 4)
        coverage = round(self.covered_n / self.interval_n, 4) if self.interval_n else None
        mean_width = round(self.sum_width / self.width_n, 3) if self.width_n else None
        rain_brier = round(self.sum_brier / self.rain_n, 4) if self.rain_n else None
        return VerificationMetrics(
            n_samples=self.n,
            mae=mae,
            rmse=rmse,
            bias=bias,
            persistence_mae=persistence_mae,
            skill_score=skill_score,
            interval_n=self.interval_n,
            interval_coverage=coverage,
            interval_level=self.interval_level,
            mean_interval_width=mean_width,
            rain_n=self.rain_n,
            rain_brier=rain_brier,
        )


def _shadow_from_doc(doc: dict[str, Any]) -> ShadowComparison | None:
    target = doc.get("target")
    horizon = to_int(doc.get("horizon_hours"))
    if not isinstance(target, str) or not target or horizon is None:
        return None
    return ShadowComparison(
        target=target,
        horizon_hours=horizon,
        production_model_name=(
            doc["production_model_name"]
            if isinstance(doc.get("production_model_name"), str)
            else None
        ),
        production_model_version=(
            doc["production_model_version"]
            if isinstance(doc.get("production_model_version"), str)
            else None
        ),
        shadow_model_name=(
            doc["shadow_model_name"] if isinstance(doc.get("shadow_model_name"), str) else None
        ),
        shadow_model_version=(
            doc["shadow_model_version"]
            if isinstance(doc.get("shadow_model_version"), str)
            else None
        ),
        n_samples=to_int(doc.get("n_samples")) or 0,
        temp_abs_delta_mean=to_float(doc.get("temp_abs_delta_mean")),
        temp_abs_delta_max=to_float(doc.get("temp_abs_delta_max")),
        rain_prob_delta_mean=to_float(doc.get("rain_prob_delta_mean")),
        rain_disagreement_rate=to_float(doc.get("rain_disagreement_rate")),
        last_source_timestamp=as_utc(doc.get("last_source_timestamp")),
        updated_at=as_utc(doc.get("updated_at")),
    )


def _parse_drift_report_features(raw: Any) -> list[FeatureDrift]:
    features: list[FeatureDrift] = []
    items: list[tuple[str, dict[str, Any]]] = []
    if isinstance(raw, dict):
        for key, value in raw.items():
            if isinstance(key, str) and isinstance(value, dict):
                items.append((key, value))
            elif isinstance(key, str):
                psi_val = to_float(value)
                if psi_val is not None:
                    items.append((key, {"psi": psi_val}))
    elif isinstance(raw, list):
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            name = entry.get("feature") or entry.get("name")
            if isinstance(name, str) and name:
                items.append((name, entry))

    for name, entry in items:
        psi = to_float(entry.get("psi"))
        ks_stat = to_float(entry.get("ks_stat"))
        ks_pvalue = to_float(entry.get("ks_pvalue"))
        wasserstein = to_float(entry.get("wasserstein"))
        raw_status = entry.get("status")
        status: DriftStatus = (
            raw_status if raw_status in ("ok", "warn", "drift", "unknown") else _drift_status(psi)
        )
        features.append(
            FeatureDrift(
                feature=name,
                psi=psi,
                ks_stat=ks_stat,
                ks_pvalue=ks_pvalue,
                wasserstein=wasserstein,
                status=status,
                source="live_report",
            )
        )
    return features


class ModelRepository:
    def __init__(self, db: AsyncIOMotorDatabase) -> None:
        self._db = db

    @property
    def _collection(self):
        return self._db["model_registry"]

    @property
    def _errors(self):
        return self._db["prediction_errors"]

    @property
    def _shadow(self):
        return self._db["model_shadow"]

    @property
    def _drift(self):
        return self._db["drift_reports"]

    async def list_models(
        self,
        limit: int = 100,
        *,
        slim: bool = False,
        stage: str | None = None,
    ) -> list[ModelInfo]:
        """List registry models prioritizing ``production -> staging -> superseded`` and recency.

        Never truncates active ``production`` champions behind historical runs
        when the collection grows past ``limit`` documents.
        """
        projection = SLIM_PROJECTION if slim else None
        sort_spec: list[tuple[str, int]] = [("timestamp", -1), ("model_name", 1)]

        if stage is not None:
            cursor = (
                self._collection.find({"stage": stage}, projection).sort(sort_spec).limit(limit)
            )
            docs = [doc async for doc in cursor]
        else:
            # Query 1: guarantee every active production champion is included first.
            prod_cursor = (
                self._collection.find({"stage": "production"}, projection)
                .sort(sort_spec)
                .limit(limit)
            )
            prod_docs = [doc async for doc in prod_cursor]
            docs = list(prod_docs)
            if len(docs) < limit:
                # Query 2: newest runs across all stages (bounded metadata collection).
                recent_cursor = (
                    self._collection.find({}, projection)
                    .sort(sort_spec)
                    .limit(limit + len(prod_docs))
                )
                seen = {_doc_identity(doc) for doc in docs}
                async for doc in recent_cursor:
                    identity = _doc_identity(doc)
                    if identity in seen:
                        continue
                    seen.add(identity)
                    docs.append(doc)

        models = [
            model for model in (model_from_doc(doc, slim=slim) for doc in docs) if model is not None
        ]
        models.sort(key=_model_sort_key)
        return models[:limit]

    async def verification_summary(
        self,
        *,
        days: int = 30,
        horizon: int | None = None,
        city: str | None = None,
        now: datetime | None = None,
    ) -> VerificationResponse:
        """Aggregate closed-loop realized forecast errors from ``prediction_errors``."""
        moment = now or datetime.now(timezone.utc)
        start = moment - timedelta(days=days)
        match_filter: dict[str, Any] = {"target_timestamp": {"$gte": start, "$lte": moment}}
        if horizon is not None:
            match_filter["horizon_hours"] = horizon
        if city is not None:
            match_filter["city"] = city

        has_error = {"$ne": ["$error", None]}
        has_paired = {"$and": [has_error, {"$ne": ["$persistence_error", None]}]}
        has_interval = {"$ne": ["$covered", None]}
        has_width = {"$and": [{"$ne": ["$lower", None]}, {"$ne": ["$upper", None]}]}
        has_brier = {"$ne": ["$brier_error", None]}

        pipeline: list[dict[str, Any]] = [
            {"$match": match_filter},
            {
                "$group": {
                    "_id": {
                        "city": "$city",
                        "horizon_hours": "$horizon_hours",
                        "date": {
                            "$dateToString": {"format": "%Y-%m-%d", "date": "$target_timestamp"}
                        },
                    },
                    "n": {"$sum": {"$cond": [has_error, 1, 0]}},
                    "sum_abs_err": {"$sum": {"$cond": [has_error, {"$abs": "$error"}, 0.0]}},
                    "sum_sq_err": {
                        "$sum": {"$cond": [has_error, {"$multiply": ["$error", "$error"]}, 0.0]}
                    },
                    "sum_err": {"$sum": {"$cond": [has_error, "$error", 0.0]}},
                    "paired_n": {"$sum": {"$cond": [has_paired, 1, 0]}},
                    "sum_abs_err_paired": {
                        "$sum": {"$cond": [has_paired, {"$abs": "$error"}, 0.0]}
                    },
                    "sum_abs_pers_err": {
                        "$sum": {"$cond": [has_paired, {"$abs": "$persistence_error"}, 0.0]}
                    },
                    "interval_n": {"$sum": {"$cond": [has_interval, 1, 0]}},
                    "covered_n": {"$sum": {"$cond": [{"$eq": ["$covered", True]}, 1, 0]}},
                    "width_n": {"$sum": {"$cond": [has_width, 1, 0]}},
                    "sum_width": {
                        "$sum": {"$cond": [has_width, {"$subtract": ["$upper", "$lower"]}, 0.0]}
                    },
                    "interval_level": {"$max": "$interval_level"},
                    "rain_n": {"$sum": {"$cond": [has_brier, 1, 0]}},
                    "sum_brier": {"$sum": {"$cond": [has_brier, "$brier_error", 0.0]}},
                    "latest_target_at": {"$max": "$target_timestamp"},
                }
            },
        ]

        overall = _VerificationAcc()
        by_horizon_acc: dict[int, _VerificationAcc] = {}
        by_city_acc: dict[str, _VerificationAcc] = {}
        by_date_acc: dict[str, _VerificationAcc] = {}

        async for group in self._errors.aggregate(
            pipeline, allowDiskUse=True, maxTimeMS=DEFAULT_QUERY_MAX_TIME_MS
        ):
            key = group.get("_id") or {}
            if not isinstance(key, dict):
                continue
            overall.merge_group(group)

            h_val = to_int(key.get("horizon_hours"))
            if h_val is not None:
                by_horizon_acc.setdefault(h_val, _VerificationAcc()).merge_group(group)

            city_val = key.get("city")
            if isinstance(city_val, str) and city_val:
                by_city_acc.setdefault(city_val, _VerificationAcc()).merge_group(group)

            date_val = key.get("date")
            if isinstance(date_val, str) and date_val:
                by_date_acc.setdefault(date_val, _VerificationAcc()).merge_group(group)

        by_horizon = [
            HorizonVerification(
                horizon_hours=h_val,
                latest_target_at=acc.latest_target_at,
                **acc.to_metrics().model_dump(),
            )
            for h_val, acc in sorted(by_horizon_acc.items())
        ]
        by_city = [
            CityVerification(
                city=city_val,
                latest_target_at=acc.latest_target_at,
                **acc.to_metrics().model_dump(),
            )
            for city_val, acc in sorted(by_city_acc.items())
        ]
        recent_trend = []
        for date_val, acc in sorted(by_date_acc.items()):
            day_metrics = acc.to_metrics()
            recent_trend.append(
                DailyVerificationPoint(
                    date=date_val,
                    n_samples=day_metrics.n_samples,
                    mae=day_metrics.mae,
                    rmse=day_metrics.rmse,
                    bias=day_metrics.bias,
                    interval_coverage=day_metrics.interval_coverage,
                )
            )

        return VerificationResponse(
            generated_at=moment,
            days=days,
            horizon_hours=horizon,
            city=city,
            overall=overall.to_metrics(),
            by_horizon=by_horizon,
            by_city=by_city,
            recent_trend=recent_trend,
        )

    async def shadow_comparisons(
        self,
        *,
        limit: int = 50,
        now: datetime | None = None,
    ) -> ShadowResponse:
        """Read latest Champion vs Challenger shadow comparison records from ``model_shadow``."""
        moment = now or datetime.now(timezone.utc)
        cursor = (
            self._shadow.find({})
            .sort([("updated_at", -1), ("target", 1), ("horizon_hours", 1)])
            .limit(limit)
        )
        docs = [doc async for doc in cursor]
        comparisons = [item for item in (_shadow_from_doc(doc) for doc in docs) if item is not None]

        temp_means = [
            c.temp_abs_delta_mean
            for c in comparisons
            if c.target == "temperature" and c.temp_abs_delta_mean is not None
        ]
        temp_maxes = [
            c.temp_abs_delta_max
            for c in comparisons
            if c.target == "temperature" and c.temp_abs_delta_max is not None
        ]
        rain_means = [
            c.rain_prob_delta_mean
            for c in comparisons
            if c.target == "rain" and c.rain_prob_delta_mean is not None
        ]
        rain_disagreements = [
            c.rain_disagreement_rate
            for c in comparisons
            if c.target == "rain" and c.rain_disagreement_rate is not None
        ]

        summary = ShadowSummary(
            total_pairs=len(comparisons),
            total_samples=sum(c.n_samples for c in comparisons),
            temperature_pairs=sum(1 for c in comparisons if c.target == "temperature"),
            rain_pairs=sum(1 for c in comparisons if c.target == "rain"),
            mean_temp_abs_delta=(
                round(sum(temp_means) / len(temp_means), 4) if temp_means else None
            ),
            max_temp_abs_delta=round(max(temp_maxes), 4) if temp_maxes else None,
            mean_rain_prob_delta=(
                round(sum(rain_means) / len(rain_means), 4) if rain_means else None
            ),
            mean_rain_disagreement_rate=(
                round(sum(rain_disagreements) / len(rain_disagreements), 4)
                if rain_disagreements
                else None
            ),
        )
        return ShadowResponse(
            generated_at=moment,
            count=len(comparisons),
            summary=summary,
            comparisons=comparisons,
        )

    async def drift_summary(self, *, now: datetime | None = None) -> DriftResponse:
        """Read latest ``drift_reports`` doc plus per-feature PSI from active production models."""
        moment = now or datetime.now(timezone.utc)

        # 1. Latest live drift report if present in ``drift_reports``.
        live_report: DriftReportSummary | None = None
        live_cursor = self._drift.find({}).sort([("generated_at", -1), ("timestamp", -1)]).limit(1)
        live_docs = [doc async for doc in live_cursor]
        if live_docs:
            doc = live_docs[0]
            report_features = _parse_drift_report_features(doc.get("features"))
            report_features.sort(
                key=lambda item: (-(item.psi if item.psi is not None else -1.0), item.feature)
            )
            raw_status = doc.get("status") or doc.get("overall_status")
            report_status: DriftStatus = (
                raw_status
                if raw_status in ("ok", "warn", "drift", "unknown")
                else _worst_drift_status([f.status for f in report_features])
            )
            live_report = DriftReportSummary(
                generated_at=as_utc(doc.get("generated_at") or doc.get("timestamp")),
                window_days=to_int(doc.get("window_days") or doc.get("serving_window_days")),
                status=report_status,
                features=report_features,
            )

        # 2. Active production models' ``diagnostics.drift_psi`` so UI always has rich telemetry.
        prod_models = await self.list_models(limit=50, slim=False, stage="production")
        production_entries: list[ModelDriftEntry] = []
        registry_feature_psi: dict[str, float | None] = {}

        for model in prod_models:
            drift_map = model.diagnostics.drift_psi if model.diagnostics is not None else {}
            entry_max = model.drift_psi_max
            production_entries.append(
                ModelDriftEntry(
                    model_name=model.name,
                    version=model.version,
                    target=model.target,
                    horizon_hours=model.horizon_hours,
                    drift_psi_max=entry_max,
                    status=_drift_status(entry_max),
                    drift_psi=dict(drift_map),
                )
            )
            for feature, psi in drift_map.items():
                current = registry_feature_psi.get(feature)
                if psi is not None and (current is None or psi > current):
                    registry_feature_psi[feature] = psi
                elif feature not in registry_feature_psi:
                    registry_feature_psi[feature] = None

        # 3. Unified feature table: live report first, supplemented by registry PSI.
        merged_by_feature: dict[str, FeatureDrift] = {}
        if live_report is not None:
            for item in live_report.features:
                merged_by_feature[item.feature] = item
        for feature, psi in registry_feature_psi.items():
            if feature not in merged_by_feature:
                merged_by_feature[feature] = FeatureDrift(
                    feature=feature,
                    psi=psi,
                    status=_drift_status(psi),
                    source="production_registry",
                )
        features = sorted(
            merged_by_feature.values(),
            key=lambda item: (-(item.psi if item.psi is not None else -1.0), item.feature),
        )

        psi_values = [item.psi for item in features if item.psi is not None]
        max_psi = round(max(psi_values), 4) if psi_values else None
        statuses = [item.status for item in features]
        if live_report is not None:
            statuses.append(live_report.status)
        overall_status = _worst_drift_status(statuses)

        return DriftResponse(
            generated_at=moment,
            status=overall_status,
            max_psi=max_psi,
            has_live_report=live_report is not None,
            live_report=live_report,
            features=features,
            production_models=production_entries,
        )


def get_model_repo(db: AsyncIOMotorDatabase = Depends(get_db)) -> ModelRepository:
    return ModelRepository(db)
