"""MongoDB client lifecycle, index management and the ``get_db`` dependency.

The client lives on ``app.state`` and is created/closed by the FastAPI
lifespan; nothing here runs at import time.
"""

import logging
from collections.abc import AsyncIterator

from fastapi import Request
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorCollection, AsyncIOMotorDatabase

from app.core.config import Settings

logger = logging.getLogger(__name__)

#: Default per-query server-side timeout (ms) for aggregations and heavy reads.
DEFAULT_QUERY_MAX_TIME_MS = 10_000

# collection -> list of index specs
INDEXES: dict[str, list[list[tuple[str, int]]]] = {
    "weather_data": [[("city", 1), ("timestamp", -1)]],
    "raw_weather": [[("city", 1), ("timestamp", -1)]],
    "weather_features": [[("city", 1), ("timestamp", -1)]],
    "weather_predictions": [
        [("city", 1), ("source_timestamp", -1)],
        [("city", 1), ("prediction_timestamp", -1)],
        [("city", 1), ("horizon_hours", 1), ("prediction_timestamp", -1)],
        [("city", 1), ("horizon_hours", 1), ("source_timestamp", -1)],
        [("horizon_hours", 1), ("city", 1), ("prediction_timestamp", -1)],
    ],
    "model_registry": [
        [("model_name", 1), ("timestamp", -1)],
        [("stage", 1), ("timestamp", -1)],
    ],
    "model_shadow": [
        [("target", 1), ("horizon_hours", 1), ("updated_at", -1)],
        [("updated_at", -1)],
    ],
    "prediction_errors": [
        [("horizon_hours", 1), ("target_timestamp", -1)],
        [("city", 1), ("horizon_hours", 1), ("target_timestamp", -1)],
    ],
    "drift_reports": [[("generated_at", -1)]],
}

# collection -> list of index specs that must also be unique
UNIQUE_INDEXES: dict[str, list[list[tuple[str, int]]]] = {
    "cities": [[("name_key", 1), ("country", 1)]],
}

#: Indexes a newer key replaced. ``ensure_indexes`` drops them when present so an
#: existing deployment stops enforcing the old uniqueness rule even before the
#: country migration has run (the compound index treats a missing country as
#: null and so still rejects duplicate names until the backfill lands), and
#: reclaims redundant single-key indexes already covered by a TTL index.
OBSOLETE_INDEXES: dict[str, list[str]] = {
    "cities": ["name_key_1"],
    "prediction_errors": ["target_timestamp_-1"],
}

# collection -> list of (field, expireAfterSeconds) TTL specs. The field must be
# a BSON date; TTL deletes are irreversible, so these windows ARE the retention
# policy. Tuned for the 54-city Atlas M0 (512 MiB) steady-state budget (~345-362 MiB):
#   * ``raw_weather``: 30d (4x max 7d history/benchmark query window)
#   * ``weather_features``: 180d (full 6-month seasonal ML training history)
#   * ``weather_predictions``: 14d (2x max 7d benchmark window)
#   * ``prediction_errors``: 30d (matches max 30d /models/verification lookback)
#   * ``weather_data``: 30d (legacy retired snapshot collection)
# ``ensure_indexes`` reconciles live TTL windows in place via ``collMod`` and
# accepts env-configured overrides through :func:`ttl_indexes_for`.
TTL_INDEXES: dict[str, list[tuple[str, int]]] = {
    "raw_weather": [("timestamp", 30 * 86400)],
    "weather_features": [("timestamp", 180 * 86400)],
    "weather_predictions": [("prediction_timestamp", 14 * 86400)],
    "prediction_errors": [("target_timestamp", 30 * 86400)],
    "weather_data": [("timestamp", 30 * 86400)],
}


def ttl_indexes_for(settings: Settings | None = None) -> dict[str, list[tuple[str, int]]]:
    """Return effective TTL index specs, applying ``Settings`` env overrides when given."""
    if settings is None:
        return TTL_INDEXES
    return {
        "raw_weather": [("timestamp", settings.ttl_raw_weather_days * 86400)],
        "weather_features": [("timestamp", settings.ttl_weather_features_days * 86400)],
        "weather_predictions": [
            ("prediction_timestamp", settings.ttl_weather_predictions_days * 86400)
        ],
        "prediction_errors": [("target_timestamp", settings.ttl_prediction_errors_days * 86400)],
        "weather_data": [("timestamp", settings.ttl_weather_data_days * 86400)],
    }


def create_client(settings: Settings) -> AsyncIOMotorClient:
    """Create the Motor client with bounded pool and socket/connect timeouts.

    ``tz_aware`` guarantees UTC-aware datetimes on every read.
    """
    return AsyncIOMotorClient(
        settings.mongo_uri,
        serverSelectionTimeoutMS=settings.mongo_timeout_ms,
        connectTimeoutMS=settings.mongo_timeout_ms,
        socketTimeoutMS=settings.mongo_socket_timeout_ms,
        maxPoolSize=settings.mongo_max_pool_size,
        maxIdleTimeMS=60_000,
        retryReads=True,
        tz_aware=True,
    )


async def ping(client: AsyncIOMotorClient) -> None:
    await client.admin.command("ping")


async def ensure_indexes(db: AsyncIOMotorDatabase, settings: Settings | None = None) -> None:
    # ``create_index`` creates the collection on first use, so a collection that
    # does not exist yet is not an error here.
    ttl_specs_by_collection = ttl_indexes_for(settings)
    for collection, index_specs in INDEXES.items():
        for spec in index_specs:
            await db[collection].create_index(spec)
    for collection, names in OBSOLETE_INDEXES.items():
        existing = await db[collection].index_information()
        for name in names:
            if name in existing:
                await db[collection].drop_index(name)
    for collection, unique_specs in UNIQUE_INDEXES.items():
        for spec in unique_specs:
            await db[collection].create_index(spec, unique=True)
    for collection, ttl_specs in ttl_specs_by_collection.items():
        for field, expire_after_seconds in ttl_specs:
            await _ensure_ttl(db[collection], field, expire_after_seconds)
    logger.info(
        "MongoDB indexes ensured for %s",
        ", ".join(sorted(set(INDEXES) | set(UNIQUE_INDEXES) | set(ttl_specs_by_collection))),
    )


async def _ensure_ttl(
    collection: AsyncIOMotorCollection, field: str, expire_after_seconds: int
) -> None:
    """Create the TTL index, or move an existing one to the new window.

    ``create_index`` with a different ``expireAfterSeconds`` is not an upsert: on
    an index that already exists Mongo raises ``IndexOptionsConflict`` (code 85)
    and keeps the old window, so a changed retention policy would only log an
    error on every boot. ``collMod`` edits the live index in place, without
    dropping it (a drop would re-admit rows the old window had already expired).
    """
    name = f"{field}_1"
    index = await collection.index_information()
    existing = index.get(name)
    if existing is None:
        await collection.create_index([(field, 1)], expireAfterSeconds=expire_after_seconds)
        return
    if existing.get("expireAfterSeconds") != expire_after_seconds:
        await collection.database.command(
            {
                "collMod": collection.name,
                "index": {"name": name, "expireAfterSeconds": expire_after_seconds},
            }
        )
        logger.info(
            "Retention for %s.%s moved to %s days",
            collection.name,
            field,
            expire_after_seconds // 86400,
        )


def get_client(request: Request) -> AsyncIOMotorClient:
    return request.app.state.mongo_client


async def get_db(request: Request) -> AsyncIterator[AsyncIOMotorDatabase]:
    """Yield the request-scoped database handle from ``app.state``."""
    yield request.app.state.db
