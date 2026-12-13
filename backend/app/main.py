"""FastAPI application factory.

Run with: ``uvicorn app.main:app --host 0.0.0.0 --port 8000``
"""

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.cache import TTLCache
from app.core.config import Settings, get_settings
from app.core.errors import register_error_handlers
from app.core.http_cache import HeadToGet
from app.core.logging import RequestContextMiddleware, configure_logging
from app.core.metrics import RequestMetrics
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
from app.routers.map import router as map_router
from app.services.aemet import AemetService
from app.services.air_traffic import AirTrafficService
from app.services.geo import GeocodingService

logger = logging.getLogger(__name__)

#: Canonical mount. Batch 5 R6 froze ``/api/v1`` as the versioned surface every
#: client should use from now on.
API_V1_PREFIX = "/api/v1"
#: Legacy alias, served by the same route objects. It stays until a later batch
#: removes it; Render's ``healthCheckPath`` is ``/api/health`` and the Netlify
#: edge proxy plus today's frontend both consume ``/api/*``, so dropping it is a
#: coordinated change, not a deploy detail.
API_LEGACY_PREFIX = "/api"

#: Bound on awaiting the background index/seed task during shutdown. A slow
#: ``create_index`` on a free-tier Atlas cluster must not hold the process open
#: forever; on timeout the task is cancelled and shutdown continues.
PREPARE_SHUTDOWN_TIMEOUT_SECONDS = 10.0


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
        await ensure_indexes(db)
    except Exception as exc:  # noqa: BLE001 - logged loudly, service keeps serving
        logger.exception("ensure_indexes failed; continuing without guaranteed indexes")
        # Bounded: the payload is public, so no full driver traceback in it.
        state.index_status = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:500]}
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


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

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
                    error = task.exception()
                    if error is not None:
                        logger.exception("Background database preparation failed", exc_info=error)
                else:
                    logger.warning(
                        "Background database preparation did not finish within %.0fs; cancelling",
                        PREPARE_SHUTDOWN_TIMEOUT_SECONDS,
                    )
                    task.cancel()
            await app.state.aemet.aclose()
            await app.state.geo.aclose()
            await app.state.air_traffic.aclose()
            client.close()
            logger.info("MongoDB client closed")

    app = FastAPI(
        title="MLOps Weather API",
        version=settings.app_version,
        description="Observations, model predictions, and an AEMET benchmark.",
        lifespan=lifespan,
    )

    # Single process => one in-memory cache; created per app so tests and any
    # future multi-app embedding never share state across instances.
    app.state.ttl_cache = TTLCache()
    # The routes read the app's settings rather than the env-cached
    # ``get_settings()``, so a test or an embedding can override them.
    app.state.settings = settings
    # Request counters for ``GET /metrics``: per app, so an embedding (or a test)
    # never sees another instance's traffic. The mount prefixes are passed in
    # because both mounts share the same route objects, so the route template
    # alone cannot say which one served the request.
    app.state.metrics = RequestMetrics(
        mount_prefixes=(API_V1_PREFIX, API_LEGACY_PREFIX),
    )
    #: ``{"ok": bool, "error": str | None}`` once the background index task has
    #: run, ``None`` while it is unknown (not started yet, or disabled with
    #: ``ENSURE_INDEXES_ON_START=false``). ``/metrics`` reports it as
    #: ``database.indexes``; a failure is not a readiness failure.
    app.state.index_status = None

    # Order matters: middleware added last is outermost. RequestContext must wrap
    # CORS so that preflights are logged too and so the id/access line covers
    # every response. X-Request-Id is in ``expose_headers`` for the same reason
    # ETag is: the frontend is cross-origin and must be able to read it.
    # Innermost: HEAD is routed as GET so ``curl -I`` and a cache probing the
    # validator see the same headers a GET returns. Added before the others
    # because the middleware added last is outermost, and the access log should
    # keep naming the real method.
    app.add_middleware(HeadToGet)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        # The frontend is cross-origin (Netlify -> Render); without this JS
        # cannot read the ETag or show the X-Data-Age-Seconds freshness badge.
        expose_headers=["ETag", "Cache-Control", "X-Data-Age-Seconds", "X-Request-Id"],
    )
    app.add_middleware(
        RequestContextMiddleware,
        metrics=app.state.metrics,
        route_prefixes=(API_V1_PREFIX, API_LEGACY_PREFIX),
    )

    register_error_handlers(app)

    api = _api_routes()
    app.include_router(api, prefix=API_V1_PREFIX)
    # Legacy alias, marked deprecated in the OpenAPI schema. Same route objects;
    # ``/api/health`` keeps answering 200 because Render's health check depends
    # on it.
    app.include_router(api, prefix=API_LEGACY_PREFIX, deprecated=True)

    return app


app = create_app()
