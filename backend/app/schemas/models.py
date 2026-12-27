"""Model registry and MLOps telemetry schemas (``GET /api/v1/models*``)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class SliceMetric(BaseModel):
    """Error metric for one diagnostic slice (Batch 4, Contract 3).

    Temperature slices fill ``rmse``/``mae``/``bias``; rain slices fill
    ``brier``. A slice with no rows is emitted with ``n: 0`` and nulls.
    """

    label: str
    n: int = 0
    rmse: float | None = None
    mae: float | None = None
    bias: float | None = None
    brier: float | None = None


class ModelDiagnostics(BaseModel):
    """Temporal-test-split slice diagnostics + train->test drift PSI (Batch 4).

    Additive: ``model_registry`` documents written before Batch 4 have no
    ``diagnostics`` key, and the mapping keeps them ``None`` rather than
    inventing empty slices.
    """

    by_city: list[SliceMetric] = Field(default_factory=list)
    by_hour_of_day: list[SliceMetric] = Field(default_factory=list)
    by_rain_bucket: list[SliceMetric] = Field(default_factory=list)
    #: Per numeric feature: PSI of the test distribution vs the train one.
    #: ``None`` when the feature has too few rows; documented as a drift proxy.
    drift_psi: dict[str, float | None] = Field(default_factory=dict)


class ModelMetrics(BaseModel):
    rmse: float | None = None
    mae: float | None = None
    r2: float | None = None
    # Honest-metrics block (Batch 3, Contract 3). ``None`` when the registry
    # document predates the temporal split / baseline work — never invented.
    persistence_rmse: float | None = None
    climatology_rmse: float | None = None
    skill_score: float | None = None
    #: Denominator ``skill_score`` was computed against (``persistence_rmse`` /
    #: ``climatology_brier``). ``None`` on registry rows written before the
    #: field existed: the UI must not assume a reference for those.
    skill_reference: str | None = None
    brier: float | None = None
    persistence_brier: float | None = None
    prevalence: float | None = None
    coverage: float | None = None
    #: Rain-only discrimination metrics. ``None`` for regression slots (the
    #: trainer writes no AUC there) and for registry rows written before the
    #: trainer persisted them — never invented.
    auc_roc: float | None = None
    auc_pr: float | None = None
    #: Held-out test sample count when recorded by the trainer.
    n_test: int | None = None


class ModelPromotion(BaseModel):
    """Promotion/supersession audit metadata written by ``scripts/promote_model.py``."""

    promoted_at: datetime | None = None
    promoted_by: str | None = None
    superseded_at: datetime | None = None
    superseded_via: str | None = None
    reason: str | None = None


class ModelDataSnapshot(BaseModel):
    """Training frame snapshot metadata."""

    rows: int | None = None
    from_ts: str | None = None
    to_ts: str | None = None
    cities: list[str] | None = None
    city_count: int | None = None
    feature_count: int | None = None
    features: list[str] | None = None

    model_config = ConfigDict(extra="allow")


class ModelLineage(BaseModel):
    """Artifact integrity and reproducibility lineage metadata."""

    git_sha: str | None = None
    commit: str | None = None
    feature_schema_hash: str | None = None
    artifact_sha256: str | None = None
    artifact_bytes: int | None = None
    training_duration_seconds: float | None = None
    train_window_days: int | None = None
    seed: int | None = None
    runtime: dict[str, Any] | None = None

    model_config = ConfigDict(extra="allow")


class ModelCalibration(BaseModel):
    """Out-of-sample conformal interval or probability calibration diagnostics."""

    method: str | None = None
    level: float | None = None
    coverage: float | None = None
    avg_width: float | None = None
    mean_width: float | None = None
    ece: float | None = None
    reliability_bins: list[dict[str, Any]] | None = None

    model_config = ConfigDict(extra="allow")


class ModelInfo(BaseModel):
    name: str
    version: str | None = None
    target: str | None = None
    horizon_hours: int | None = None
    created_at: datetime | None = None
    metrics: ModelMetrics | None = None
    stage: str | None = None
    split: dict[str, Any] | None = None
    interval: dict[str, Any] | None = None
    commit: str | None = None
    diagnostics: ModelDiagnostics | None = None
    #: Largest non-null ``drift_psi`` across features — the only diagnostic the
    #: registry table renders. Present on every response; with ``?slim=1`` it
    #: *replaces* the slice block so a list-only consumer never pays for slices
    #: it does not draw.
    drift_psi_max: float | None = None
    #: Additive MLOps model-card fields (null on legacy docs, never fabricated).
    model_type: str | None = None
    artifact_format: str | None = None
    feature_importance: dict[str, float] | None = None
    params: dict[str, Any] | None = None
    data_snapshot: ModelDataSnapshot | None = None
    lineage: ModelLineage | None = None
    promotion: ModelPromotion | None = None
    calibration: ModelCalibration | None = None

    model_config = ConfigDict(
        protected_namespaces=(),
        json_schema_extra={
            "example": {
                "name": "temp_prediction_1h_GradientBoostedTrees",
                "version": "20260923_020000",
                "target": "temperature",
                "horizon_hours": 1,
                "created_at": "2026-09-23T02:00:00Z",
                "metrics": {"rmse": 1.44, "mae": 1.12, "r2": 0.91, "n_test": 11680},
                "stage": "production",
                "model_type": "HistGradientBoostingRegressor",
                "artifact_format": "joblib-v1",
                "split": {
                    "kind": "temporal",
                    "train_end": "2026-09-16T00:00:00Z",
                    "val_end": "2026-09-19T00:00:00Z",
                    "test_start": "2026-09-19T00:00:00Z",
                },
                "interval": {"level": 0.8, "lower_offset": -1.9, "upper_offset": 2.1},
                "commit": 'GITHUB_SHA or "unknown"',
            }
        },
    )


class ModelsResponse(BaseModel):
    count: int
    models: list[ModelInfo]


# ---------------------------------------------------------------------------
# Closed-loop production verification (``prediction_errors``)
# ---------------------------------------------------------------------------


class VerificationMetrics(BaseModel):
    n_samples: int = 0
    mae: float | None = None
    rmse: float | None = None
    bias: float | None = None
    persistence_mae: float | None = None
    skill_score: float | None = None
    interval_n: int = 0
    interval_coverage: float | None = None
    interval_level: float | None = None
    mean_interval_width: float | None = None
    rain_n: int = 0
    rain_brier: float | None = None


class HorizonVerification(VerificationMetrics):
    horizon_hours: int
    latest_target_at: datetime | None = None


class CityVerification(VerificationMetrics):
    city: str
    latest_target_at: datetime | None = None


class DailyVerificationPoint(BaseModel):
    date: str
    n_samples: int = 0
    mae: float | None = None
    rmse: float | None = None
    bias: float | None = None
    interval_coverage: float | None = None


class VerificationResponse(BaseModel):
    generated_at: datetime
    days: int
    horizon_hours: int | None = None
    city: str | None = None
    overall: VerificationMetrics
    by_horizon: list[HorizonVerification] = Field(default_factory=list)
    by_city: list[CityVerification] = Field(default_factory=list)
    recent_trend: list[DailyVerificationPoint] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Champion vs Challenger Shadow A/B (``model_shadow``)
# ---------------------------------------------------------------------------


class ShadowComparison(BaseModel):
    target: str
    horizon_hours: int
    production_model_name: str | None = None
    production_model_version: str | None = None
    shadow_model_name: str | None = None
    shadow_model_version: str | None = None
    n_samples: int = 0
    temp_abs_delta_mean: float | None = None
    temp_abs_delta_max: float | None = None
    rain_prob_delta_mean: float | None = None
    rain_disagreement_rate: float | None = None
    last_source_timestamp: datetime | None = None
    updated_at: datetime | None = None

    model_config = ConfigDict(protected_namespaces=())


class ShadowSummary(BaseModel):
    total_pairs: int = 0
    total_samples: int = 0
    temperature_pairs: int = 0
    rain_pairs: int = 0
    mean_temp_abs_delta: float | None = None
    max_temp_abs_delta: float | None = None
    mean_rain_prob_delta: float | None = None
    mean_rain_disagreement_rate: float | None = None


class ShadowResponse(BaseModel):
    generated_at: datetime
    count: int
    summary: ShadowSummary
    comparisons: list[ShadowComparison] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Feature Drift Telemetry (``drift_reports`` + active production models)
# ---------------------------------------------------------------------------

DriftStatus = Literal["ok", "warn", "drift", "unknown"]


class FeatureDrift(BaseModel):
    feature: str
    psi: float | None = None
    ks_stat: float | None = None
    ks_pvalue: float | None = None
    wasserstein: float | None = None
    status: DriftStatus = "unknown"
    source: Literal["live_report", "production_registry"] = "production_registry"


class ModelDriftEntry(BaseModel):
    model_name: str
    version: str | None = None
    target: str | None = None
    horizon_hours: int | None = None
    drift_psi_max: float | None = None
    status: DriftStatus = "unknown"
    drift_psi: dict[str, float | None] = Field(default_factory=dict)

    model_config = ConfigDict(protected_namespaces=())


class DriftReportSummary(BaseModel):
    generated_at: datetime | None = None
    window_days: int | None = None
    status: DriftStatus = "unknown"
    features: list[FeatureDrift] = Field(default_factory=list)


class DriftResponse(BaseModel):
    generated_at: datetime
    status: DriftStatus = "unknown"
    max_psi: float | None = None
    has_live_report: bool = False
    live_report: DriftReportSummary | None = None
    features: list[FeatureDrift] = Field(default_factory=list)
    production_models: list[ModelDriftEntry] = Field(default_factory=list)
