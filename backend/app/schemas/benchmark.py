"""Benchmark schemas: model vs AEMET vs observed (``docs/api-contract.md``)."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict


class Metrics(BaseModel):
    mae: float | None = None
    rmse: float | None = None
    bias: float | None = None
    n: int = 0

    model_config = ConfigDict(protected_namespaces=())


class RainBenchmarkMetrics(BaseModel):
    """Probabilistic & binary rain verification metrics over aligned valid times."""

    n_samples: int = 0
    rain_events: int = 0
    prevalence: float | None = None
    model_brier: float | None = None
    climatology_brier: float | None = None
    persistence_brier: float | None = None
    brier_skill: float | None = None
    hit_rate: float | None = None
    recall: float | None = None
    false_alarm_rate: float | None = None
    mean_predicted_prob: float | None = None
    auc_roc: float | None = None

    model_config = ConfigDict(protected_namespaces=())


class SeriesPoint(BaseModel):
    timestamp: datetime
    observed: float | None = None
    model: float | None = None
    aemet: float | None = None
    residual_model: float | None = None
    residual_aemet: float | None = None
    observed_rain_mm: float | None = None
    observed_will_rain: bool | None = None
    model_rain_prob: float | None = None

    model_config = ConfigDict(protected_namespaces=())


class AemetStatus(BaseModel):
    available: bool
    error: str | None = None
    issued_at: datetime | None = None


class MetricsPair(BaseModel):
    model: Metrics
    aemet: Metrics

    model_config = ConfigDict(protected_namespaces=())


class BenchmarkResponse(BaseModel):
    city: str
    hours: int
    generated_at: datetime
    aemet: AemetStatus
    series: list[SeriesPoint]
    metrics: MetricsPair
    rain: RainBenchmarkMetrics | None = None


class CityBenchmark(BaseModel):
    city: str
    n: int
    model: Metrics
    aemet: Metrics
    rain: RainBenchmarkMetrics | None = None

    model_config = ConfigDict(protected_namespaces=())


class BenchmarkSummary(BaseModel):
    generated_at: datetime
    aemet_configured: bool
    cities: list[CityBenchmark]
    rain: RainBenchmarkMetrics | None = None
