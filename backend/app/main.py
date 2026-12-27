"""FastAPI application factory.

Run with: ``uvicorn app.main:app --host 0.0.0.0 --port 8000``
"""

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.openapi.utils import get_openapi

from app.core.cache import TTLCache
from app.core.config import Settings, get_settings
from app.core.errors import register_error_handlers
from app.core.http_cache import GZIP_COMPRESS_LEVEL, GZIP_MINIMUM_SIZE, HeadToGet
from app.core.logging import RequestContextMiddleware, configure_logging
from app.core.metrics import RequestMetrics
from app.core.rate_limit import TokenBucketLimiter
from app.core.security import SecurityHeadersMiddleware, UnhandledExceptionMiddleware
from app.db.mongo import create_client, ensure_indexes, ping
from app.repositories.city_repo import seed_default_cities
from app.routers import (
    analytics,
    benchmark,
    cities,
    health,
    metrics,
    models,
    predictions,
    weather,
)
from app.routers.analytics import ANALYTICS_MAX_CONCURRENCY
from app.routers.map import router as map_router
from app.schemas.common import ErrorEnvelope
from app.services.aemet import AemetService
from app.services.air_traffic import AirTrafficService
from app.services.geo import GeocodingService
from app.services.spain_live import SpainLiveService

logger = logging.getLogger(__name__)
_DEFAULT_ENSURE_INDEXES = ensure_indexes

#: Canonical mount. Batch 5 R6 froze ``/api/v1`` as the versioned surface every
#: client should use from now on.
API_V1_PREFIX = "/api/v1"
#: Legacy alias, served by the same route objects. Emits RFC 8594 Deprecation
#: and successor Link headers until external monitors finish migrating.
API_LEGACY_PREFIX = "/api"

#: Bound on awaiting the background index/seed task during shutdown. A slow
#: ``create_index`` on a free-tier Atlas cluster must not hold the process open
#: forever; on timeout the task is cancelled and shutdown continues.
PREPARE_SHUTDOWN_TIMEOUT_SECONDS = 10.0

#: Explicit CORS allowlists: the API uses Bearer auth (no cookies), so
#: ``allow_credentials=False`` and methods/headers are enumerated explicitly.
CORS_ALLOW_METHODS: list[str] = ["GET", "HEAD", "POST", "DELETE", "OPTIONS"]
CORS_ALLOW_HEADERS: list[str] = [
    "Authorization",
    "Content-Type",
    "If-None-Match",
    "X-Request-Id",
    "Cache-Control",
]
CORS_EXPOSE_HEADERS: list[str] = [
    "ETag",
    "Cache-Control",
    "X-Data-Age-Seconds",
    "X-Request-Id",
    "X-RateLimit-Remaining",
    "Retry-After",
]


async def _prepare_database(db, state) -> None:
    """Ensure indexes and seed the registry, once per process, off the request path.

    Runs as a background task so a cold request never waits for it. Failures are
    logged with a full traceback (loudly) but do not kill an already-serving
    instance: index creation is retried on the next cold start. An index failure
    is *recorded* on ``state.index_status`` anyway, because a serving-but-scanning
    instance is an ops problem and is otherwise invisible (``GET /metrics``
    reports it). It deliberately does **not** touch ``/health/ready``: that is
    Render's health check, and a missing index must not make the platform
    restart a process that can still answer requests correctly.
    """
    try:
        if ensure_indexes is _DEFAULT_ENSURE_INDEXES:
            await ensure_indexes(db, settings=getattr(state, "settings", None))
        else:
            await ensure_indexes(db)
    except Exception:  # noqa: BLE001 - logged loudly, service keeps serving
        logger.exception("ensure_indexes failed; continuing without guaranteed indexes")
        # Public /metrics surface: never expose raw driver exception details.
        state.index_status = {"ok": False, "error": "index initialization failed"}
    else:
        state.index_status = {"ok": True, "error": None}
    await seed_default_cities(db)


def _api_routes() -> APIRouter:
    """Every application route, unversioned.

    One aggregate router mounted twice, so the two prefixes can never drift
    apart; the handlers themselves know nothing about the prefix.
    """
    api = APIRouter()
    api.include_router(health.router)
    api.include_router(cities.router)
    api.include_router(weather.router)
    api.include_router(map_router)
    api.include_router(predictions.router)
    api.include_router(benchmark.router)
    api.include_router(models.router)
    api.include_router(analytics.router)
    api.include_router(metrics.router)
    return api


def _install_error_envelope_openapi(app: FastAPI) -> None:
    """Replace FastAPI's built-in 422 ``HTTPValidationError`` with ``ErrorEnvelope``."""

    def custom_openapi() -> dict[str, Any]:
        if app.openapi_schema:
            return app.openapi_schema
        schema = get_openapi(
            title=app.title,
            version=app.version,
            description=app.description,
            routes=app.routes,
        )
        components = schema.setdefault("components", {}).setdefault("schemas", {})
        envelope_schema = ErrorEnvelope.model_json_schema(
            ref_template="#/components/schemas/{model}"
        )
        defs = envelope_schema.pop("$defs", {})
        for def_name, def_body in defs.items():
            components[def_name] = def_body
        components["ErrorEnvelope"] = envelope_schema

        for path_item in schema.get("paths", {}).values():
            if not isinstance(path_item, dict):
                continue
            for operation in path_item.values():
                if not isinstance(operation, dict):
                    continue
                responses = operation.get("responses")
                if not isinstance(responses, dict):
                    continue
                resp_422 = responses.get("422")
                if not isinstance(resp_422, dict):
                    continue
                app_json = resp_422.get("content", {}).get("application/json", {})
                if app_json.get("schema", {}).get("$ref") == (
                    "#/components/schemas/HTTPValidationError"
                ):
                    app_json["schema"] = {"$ref": "#/components/schemas/ErrorEnvelope"}

        components.pop("HTTPValidationError", None)
        components.pop("ValidationError", None)
        app.openapi_schema = schema
        return schema

    app.openapi = custom_openapi  # type: ignore[method-assign]


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_format)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        client = create_client(settings)
        try:
            await ping(client)
        except Exception:
            logger.exception("MongoDB is not reachable; refusing to start")
            client.close()
            raise

        db = client[settings.mongo_db]
        app.state.mongo_client = client
        app.state.db = db
        app.state.aemet = AemetService(settings)
        app.state.geo = GeocodingService(settings)
        app.state.air_traffic = AirTrafficService(settings)
        app.state.spain_live = SpainLiveService(settings)
        # One background task per process; awaited on shutdown so it is never
        # orphaned. ``ping`` above already guaranteed Mongo is reachable, so the
        # first request is served without waiting for indexes/seeding.
        app.state.prepare_database_task = (
            asyncio.create_task(_prepare_database(db, app.state))
            if settings.ensure_indexes_on_start
            else None
        )
        logger.info(
            "Started %s v%s (db=%s, aemet_configured=%s)",
            settings.service_name,
            settings.app_version,
            settings.mongo_db,
            app.state.aemet.configured,
        )
        try:
            yield
        finally:
            task = app.state.prepare_database_task
            if task is not None:
                # Bounded wait: ``asyncio.wait`` returns ``done`` empty on timeout
                # and leaves the task running, instead of blocking shutdown.
                done, _ = await asyncio.wait({task}, timeout=PREPARE_SHUTDOWN_TIMEOUT_SECONDS)
                if task in done:
                    if not task.cancelled():
                        error = task.exception()
                        if error is not None:
                            logger.exception(
                                "Background database preparation failed", exc_info=error
                            )
                else:
                    logger.warning(
                        "Background database preparation did not finish within %.0fs; cancelling",
                        PREPARE_SHUTDOWN_TIMEOUT_SECONDS,
                    )
                    task.cancel()
            await app.state.aemet.aclose()
            await app.state.geo.aclose()
            await app.state.air_traffic.aclose()
            await app.state.spain_live.aclose()
            client.close()
            logger.info("MongoDB client closed")

    app = FastAPI(
        title="MLOps Weather API",
        version=settings.app_version,
        description="Observations, model predictions, MLOps telemetry, and an AEMET benchmark.",
        lifespan=lifespan,
    )

    # Partitioned in-process caches per app instance: core bounded routes keep
    # their own pool so external proxy traffic (/geo/search, /map/aircraft)
    # cannot evict weather/model entries.
    app.state.ttl_cache = TTLCache(max_entries=settings.cache_max_entries)
    app.state.proxy_cache = TTLCache(max_entries=settings.proxy_cache_max_entries)
    # Per-app compute semaphore for heavy analytics queries (never module-global).
    app.state.analytics_semaphore = asyncio.Semaphore(ANALYTICS_MAX_CONCURRENCY)
    # Per-app token-bucket rate limiter for writes and external proxies.
    app.state.rate_limiter = TokenBucketLimiter()
    # The routes read the app's settings rather than the env-cached
    # ``get_settings()``, so a test or an embedding can override them.
    app.state.settings = settings
    # Request counters for ``GET /metrics``: per app, so an embedding (or a test)
    # never sees another instance's traffic.
    app.state.metrics = RequestMetrics(
        mount_prefixes=(API_V1_PREFIX, API_LEGACY_PREFIX),
    )
    #: ``{"ok": bool, "error": str | None}`` once the background index task has
    #: run, ``None`` while it is unknown.
    app.state.index_status = None

    # Middleware order (added first -> innermost, added last -> outermost):
    #   RequestContextMiddleware (outermost: request_id, Deprecation, access log, metrics)
    #     -> SecurityHeadersMiddleware (nosniff, DENY, Referrer-Policy, Permissions-Policy)
    #       -> CORSMiddleware (applies to 2xx, 4xx, AND inner-caught 500s!)
    #         -> UnhandledExceptionMiddleware (turns unhandled exceptions into 500 envelopes)
    #           -> HeadToGet (routes HEAD as GET and drops body)
    #             -> GZipMiddleware (compresses >=500 B inline at level 5; inside HeadToGet
    #                so HEAD and GET emit identical Content-Length, Content-Encoding, and Vary)
    app.add_middleware(
        GZipMiddleware,
        minimum_size=GZIP_MINIMUM_SIZE,
        compresslevel=GZIP_COMPRESS_LEVEL,
    )
    app.add_middleware(HeadToGet)
    app.add_middleware(UnhandledExceptionMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=False,
        allow_methods=CORS_ALLOW_METHODS,
        allow_headers=CORS_ALLOW_HEADERS,
        expose_headers=CORS_EXPOSE_HEADERS,
        max_age=3600,
    )
    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(
        RequestContextMiddleware,
        metrics=app.state.metrics,
        route_prefixes=(API_V1_PREFIX, API_LEGACY_PREFIX),
    )

    register_error_handlers(app)

    api = _api_routes()
    app.include_router(api, prefix=API_V1_PREFIX)
    # Legacy alias, marked deprecated in OpenAPI and carrying RFC 8594 headers.
    app.include_router(api, prefix=API_LEGACY_PREFIX, deprecated=True)

    _install_error_envelope_openapi(app)
    return app


app = create_app()
