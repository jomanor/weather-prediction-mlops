"""Station registry (``/api/v1/cities``) and geocoding proxy (``/api/v1/geo/search``).

The two registry writes are rate-limited and Bearer-gated (see
:func:`require_city_writes_token`): the registry is the source of truth for
ingestion, so deleting a station silently stops its ingestion and degrades the
quality meter. Reads stay public.
"""

import secrets

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request, Response

from app.core.cache import TTLCache, cached_json, get_cache, get_proxy_cache
from app.core.config import Settings
from app.core.errors import APIError
from app.core.rate_limit import rate_limit_city_writes, rate_limit_geo_search
from app.repositories.city_repo import AmbiguousCityError, CityRepository, get_city_repo
from app.schemas.city import COUNTRY_PATTERN, City, GeoSearchResponse
from app.services.geo import GeocodingError, GeocodingService, get_geo_service

router = APIRouter(tags=["cities"])

#: Cached ``GET /cities`` payload. Named once because the writes below must
#: invalidate exactly this key.
CITIES_CACHE_KEY = "cities:list"

MAX_NAME_LENGTH = 100
CITIES_TTL_SECONDS = 60
GEO_TTL_SECONDS = 300

WRITES_DISABLED_MESSAGE = "City writes are disabled"
UNAUTHORIZED_MESSAGE = "Missing or invalid city writes token"
#: Sent on every 401 so a browser client knows the expected scheme.
BEARER_CHALLENGE = {"WWW-Authenticate": "Bearer"}


def _presented_token(authorization: str | None) -> str | None:
    """The credentials of an ``Authorization: Bearer <token>`` header, or ``None``."""
    if not authorization:
        return None
    scheme, _, credentials = authorization.partition(" ")
    if scheme.lower() != "bearer":
        return None
    credentials = credentials.strip()
    return credentials or None


def require_city_writes_token(request: Request) -> None:
    """Gate a registry write on the configured shared secret.

    Unset token => 503 (writes disabled, reads untouched); set => an
    ``Authorization: Bearer <token>`` header must match it. The comparison is
    constant time and neither the configured nor the submitted token is ever
    echoed in the body or written to a log (the access line carries no headers).
    """
    settings: Settings = request.app.state.settings
    token = settings.city_writes_token
    if token is None:
        raise APIError(503, "city_writes_disabled", WRITES_DISABLED_MESSAGE)

    presented = _presented_token(request.headers.get("authorization"))
    if presented is None or not secrets.compare_digest(
        presented.encode("utf-8"), token.encode("utf-8")
    ):
        raise APIError(401, "unauthorized", UNAUTHORIZED_MESSAGE, headers=BEARER_CHALLENGE)


@router.get("/cities", response_model=list[City])
async def list_cities(
    request: Request,
    repo: CityRepository = Depends(get_city_repo),
    cache: TTLCache = Depends(get_cache),
) -> Response:
    return await cached_json(
        request,
        cache,
        CITIES_CACHE_KEY,
        CITIES_TTL_SECONDS,
        repo.list,
        stale_while_revalidate=True,
    )


@router.post(
    "/cities",
    response_model=City,
    status_code=201,
    dependencies=[Depends(rate_limit_city_writes), Depends(require_city_writes_token)],
)
async def create_city(
    city: City,
    repo: CityRepository = Depends(get_city_repo),
    cache: TTLCache = Depends(get_cache),
) -> City:
    name = city.name.strip()
    if not name or len(name) > MAX_NAME_LENGTH:
        raise HTTPException(
            status_code=400, detail=f"name must be 1 to {MAX_NAME_LENGTH} characters"
        )
    if not -90.0 <= city.latitude <= 90.0:
        raise HTTPException(status_code=400, detail="latitude must be between -90 and 90")
    if not -180.0 <= city.longitude <= 180.0:
        raise HTTPException(status_code=400, detail="longitude must be between -180 and 180")

    if await repo.get(name, city.country) is not None:
        raise HTTPException(
            status_code=409, detail=f"City '{name}' already exists in {city.country}"
        )

    created = await repo.upsert(
        City(
            name=name,
            country=city.country,
            latitude=city.latitude,
            longitude=city.longitude,
        )
    )
    # Only after the write landed: a 400/401/409/503 must leave the cached list
    # (and its in-flight load) alone, or it would be dropped for nothing.
    cache.delete(CITIES_CACHE_KEY)
    return created


@router.delete(
    "/cities/{name}",
    status_code=204,
    dependencies=[Depends(rate_limit_city_writes), Depends(require_city_writes_token)],
)
async def delete_city(
    name: str = Path(..., min_length=1, max_length=MAX_NAME_LENGTH, description="City name"),
    country: str | None = Query(
        default=None,
        max_length=16,
        description="ISO 3166-1 alpha-2 code; required when the name is shared",
    ),
    repo: CityRepository = Depends(get_city_repo),
    cache: TTLCache = Depends(get_cache),
) -> None:
    if country is not None and not COUNTRY_PATTERN.fullmatch(country.strip().upper()):
        raise HTTPException(
            status_code=400, detail="country must be a two-letter ISO 3166-1 alpha-2 code"
        )
    try:
        deleted = await repo.delete(name, country)
    except AmbiguousCityError:
        raise HTTPException(
            status_code=409,
            detail=f"City '{name}' exists in multiple countries; pass ?country=XX",
        ) from None
    if not deleted:
        raise HTTPException(status_code=404, detail=f"City '{name}' not found")
    # Invalidate after the delete, never before: a 404 leaves the list untouched.
    cache.delete(CITIES_CACHE_KEY)


@router.get(
    "/geo/search",
    response_model=GeoSearchResponse,
    dependencies=[Depends(rate_limit_geo_search)],
)
async def geo_search(
    request: Request,
    q: str | None = Query(
        default=None, max_length=MAX_NAME_LENGTH, description="Place name to geocode"
    ),
    service: GeocodingService = Depends(get_geo_service),
    cache: TTLCache = Depends(get_proxy_cache),
) -> Response:
    query = q or ""

    async def load() -> GeoSearchResponse:
        try:
            results = await service.search(query)
        except GeocodingError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return GeoSearchResponse(results=results)

    return await cached_json(
        request,
        cache,
        f"geo:{query.strip().lower()}",
        GEO_TTL_SECONDS,
        load,
        stale_while_revalidate=True,
    )
