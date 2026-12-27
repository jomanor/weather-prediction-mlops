"""Typed OpenAPI schemas for ``GET /metrics``."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class RequestTotals(BaseModel):
    total: int
    by_status_class: dict[str, int] = Field(default_factory=dict)
    errors_5xx: int
    cache_hits: int
    cache_misses: int
    cache_hit_rate: float | None = None


class RouteMetric(BaseModel):
    method: str
    route: str
    count: int
    error_count: int
    cache_hit_rate: float | None = None
    p50_ms: float | None = None
    p95_ms: float | None = None
    p99_ms: float | None = None
    max_ms: float


class SloStatus(BaseModel):
    latency_p95_ms_target: int
    p95_ms: float | None = None
    met: bool


class DatabaseIndexStatus(BaseModel):
    ok: bool | None = None
    error: str | None = None


class DatabaseStatus(BaseModel):
    indexes: DatabaseIndexStatus


class CachePoolMetrics(BaseModel):
    entries: int
    max_entries: int
    hits: int
    misses: int
    evictions: int


class CacheMetrics(BaseModel):
    core: CachePoolMetrics
    proxy: CachePoolMetrics
    total_hits: int
    total_misses: int
    hit_rate: float | None = None


class UpstreamCircuitStatus(BaseModel):
    state: Literal["closed", "open", "half_open"]
    consecutive_failures: int
    retry_after_seconds: float


class MetricsResponse(BaseModel):
    started_at: str
    uptime_seconds: float
    requests: RequestTotals
    routes: list[RouteMetric]
    slo: SloStatus
    database: DatabaseStatus
    cache: CacheMetrics
    upstreams: dict[str, UpstreamCircuitStatus] = Field(default_factory=dict)
