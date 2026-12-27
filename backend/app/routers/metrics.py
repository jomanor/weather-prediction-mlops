"""``GET /metrics``: process-local request counters, cache stats, upstreams, and SLO.

Serves canonical JSON by default (for operators, watchdog, and the ``/sistema``
control room) and Prometheus text exposition (``text/plain; version=0.0.4``)
when ``Accept: text/plain`` or ``?format=prometheus`` is requested.
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Query, Request, Response
from fastapi.responses import JSONResponse

from app.core.cache import TTLCache
from app.core.metrics import RequestMetrics
from app.schemas.metrics import MetricsResponse

router = APIRouter(tags=["metrics"])

PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


def _wants_prometheus(request: Request, fmt: str | None) -> bool:
    if fmt == "prometheus":
        return True
    if fmt == "json":
        return False
    accept = request.headers.get("accept", "").lower()
    return "text/plain" in accept or "application/openmetrics-text" in accept


def _cache_snapshot(request: Request) -> dict[str, Any]:
    core_cache: TTLCache = request.app.state.ttl_cache
    proxy_cache: TTLCache = request.app.state.proxy_cache
    core = core_cache.stats()
    proxy = proxy_cache.stats()
    total_hits = core["hits"] + proxy["hits"]
    total_misses = core["misses"] + proxy["misses"]
    total = total_hits + total_misses
    return {
        "core": core,
        "proxy": proxy,
        "total_hits": total_hits,
        "total_misses": total_misses,
        "hit_rate": round(total_hits / total, 4) if total else None,
    }


def _upstream_snapshot(request: Request) -> dict[str, dict[str, Any]]:
    upstreams: dict[str, dict[str, Any]] = {}
    for attr, label in (
        ("aemet", "aemet"),
        ("air_traffic", "opensky"),
        ("spain_live", "open_meteo"),
    ):
        service = getattr(request.app.state, attr, None)
        status_fn = getattr(service, "circuit_status", None)
        if callable(status_fn):
            upstreams[label] = status_fn()
    return upstreams


@router.get(
    "/metrics",
    response_model=MetricsResponse,
    responses={
        200: {
            "content": {
                "application/json": {},
                "text/plain": {"schema": {"type": "string"}},
            }
        }
    },
)
async def metrics(
    request: Request,
    format: Literal["json", "prometheus"] | None = Query(
        default=None,
        description="Response format override (defaults to Accept header negotiation).",
    ),
) -> Response:
    """Totals, per-route percentiles, cache stats, upstreams, and the p95 SLO verdict."""
    recorder: RequestMetrics = request.app.state.metrics
    status = request.app.state.index_status
    cache_stats = _cache_snapshot(request)
    upstream_stats = _upstream_snapshot(request)

    if _wants_prometheus(request, format):
        body = recorder.render_prometheus(
            index_status=status,
            cache_stats=cache_stats,
            upstream_stats=upstream_stats,
        )
        return Response(
            content=body,
            media_type=PROMETHEUS_CONTENT_TYPE,
            headers={"Cache-Control": "no-store"},
        )

    payload = recorder.snapshot()
    payload["database"] = {
        "indexes": {
            "ok": status["ok"] if status is not None else None,
            "error": status["error"] if status is not None else None,
        }
    }
    payload["cache"] = cache_stats
    payload["upstreams"] = upstream_stats
    return JSONResponse(content=payload, headers={"Cache-Control": "no-store"})
