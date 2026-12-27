"""Model registry and MLOps telemetry endpoints: ``/api/v1/models*``."""

from typing import Literal

from fastapi import APIRouter, Depends, Query, Request, Response

from app.core.cache import TTLCache, cached_json, get_cache, get_proxy_cache
from app.repositories.model_repo import ModelRepository, get_model_repo
from app.routers.cities import MAX_NAME_LENGTH
from app.schemas.models import (
    DriftResponse,
    ModelsResponse,
    ShadowResponse,
    VerificationResponse,
)

router = APIRouter(prefix="/models", tags=["models"])

MODELS_TTL_SECONDS = 300


@router.get("", response_model=ModelsResponse)
async def list_models(
    request: Request,
    slim: bool = Query(
        False,
        description="Omit the per-slice diagnostics block; keep its maximum drift PSI.",
    ),
    stage: Literal["production", "staging", "superseded"] | None = Query(
        default=None,
        description="Optional lifecycle stage filter (production, staging, superseded).",
    ),
    repo: ModelRepository = Depends(get_model_repo),
    cache: TTLCache = Depends(get_cache),
) -> Response:
    """Registry listing prioritized ``production -> staging -> superseded``."""

    async def load() -> ModelsResponse:
        models = await repo.list_models(slim=slim, stage=stage)
        return ModelsResponse(count=len(models), models=models)

    key = f"models:list:{'slim' if slim else 'full'}:{stage or 'all'}"
    return await cached_json(
        request,
        cache,
        key,
        MODELS_TTL_SECONDS,
        load,
        stale_while_revalidate=True,
    )


@router.get("/verification", response_model=VerificationResponse)
async def models_verification(
    request: Request,
    days: int = Query(default=30, ge=1, le=365, description="Lookback window in days (1-365)"),
    horizon: int | None = Query(
        default=None, ge=1, le=48, description="Optional forecast horizon filter (hours)"
    ),
    city: str | None = Query(
        default=None,
        min_length=1,
        max_length=MAX_NAME_LENGTH,
        description="Optional station name filter",
    ),
    repo: ModelRepository = Depends(get_model_repo),
    proxy_cache: TTLCache = Depends(get_proxy_cache),
) -> Response:
    """Closed-loop production forecast verification from ``prediction_errors``."""
    key = f"models:verification:{days}:{horizon if horizon is not None else 'all'}:{city or 'all'}"
    return await cached_json(
        request,
        proxy_cache,
        key,
        MODELS_TTL_SECONDS,
        lambda: repo.verification_summary(days=days, horizon=horizon, city=city),
        stale_while_revalidate=True,
    )


@router.get("/shadow", response_model=ShadowResponse)
async def models_shadow(
    request: Request,
    limit: int = Query(
        default=50, ge=1, le=200, description="Maximum shadow comparison records (1-200)"
    ),
    repo: ModelRepository = Depends(get_model_repo),
    cache: TTLCache = Depends(get_proxy_cache),
) -> Response:
    """Live Champion vs Challenger shadow A/B comparisons from ``model_shadow``."""
    return await cached_json(
        request,
        cache,
        f"models:shadow:{limit}",
        MODELS_TTL_SECONDS,
        lambda: repo.shadow_comparisons(limit=limit),
        stale_while_revalidate=True,
    )


@router.get("/drift", response_model=DriftResponse)
async def models_drift(
    request: Request,
    repo: ModelRepository = Depends(get_model_repo),
    cache: TTLCache = Depends(get_cache),
) -> Response:
    """Feature drift telemetry combining ``drift_reports`` and active production PSI."""
    return await cached_json(
        request,
        cache,
        "models:drift",
        MODELS_TTL_SECONDS,
        lambda: repo.drift_summary(),
        stale_while_revalidate=True,
    )
