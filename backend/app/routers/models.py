"""Model registry endpoint: ``/api/models``."""

from fastapi import APIRouter, Depends, Query, Request, Response

from app.core.cache import TTLCache, cached_value, get_cache
from app.core.http_cache import conditional_json
from app.repositories.model_repo import ModelRepository, get_model_repo
from app.schemas.models import ModelsResponse

router = APIRouter(prefix="/models", tags=["models"])

MODELS_TTL_SECONDS = 300


@router.get("", response_model=ModelsResponse)
async def list_models(
    request: Request,
    slim: bool = Query(
        False,
        description="Omit the per-slice diagnostics block; keep its maximum drift PSI.",
    ),
    repo: ModelRepository = Depends(get_model_repo),
    cache: TTLCache = Depends(get_cache),
) -> Response:
    """Registry listing; ``?slim=1`` is the list view's payload.

    ``slim`` drops the slice arrays (84 % of the full listing at 75 artefacts)
    and keeps ``drift_psi_max``, which is every fact the registry table draws.
    The two shapes are cached under separate keys so a slim request can never
    serve a document that lost its slices to a caller that asked for them.
    """

    async def load() -> ModelsResponse:
        models = await repo.list_models(slim=slim)
        return ModelsResponse(count=len(models), models=models)

    key = "models:list:slim" if slim else "models:list"
    payload = await cached_value(request, cache, key, MODELS_TTL_SECONDS, load)
    return conditional_json(request, payload, max_age=MODELS_TTL_SECONDS)
