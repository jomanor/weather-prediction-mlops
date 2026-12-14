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

# collection -> list of index specs
INDEXES: dict[str, list[list[tuple[str, int]]]] = {
    "weather_data": [[("city", 1), ("timestamp", -1)]],
    "raw_weather": [[("city", 1), ("timestamp", -1)]],
    "weather_features": [[("city", 1), ("timestamp", -1)]],
    "weather_predictions": [
        [("city", 1), ("source_timestamp", -1)],
        [("city", 1), ("prediction_timestamp", -1)],
        [("city", 1), ("horizon_hours", 1), ("prediction_timestamp", -1)],
    ],
    "model_registry": [[("model_name", 1), ("timestamp", -1)]],
}

# collection -> list of index specs that must also be unique
UNIQUE_INDEXES: dict[str, list[list[tuple[str, int]]]] = {
    "cities": [[("name_key", 1), ("country", 1)]],
}

#: Indexes a newer key replaced. ``ensure_indexes`` drops them when present so an
#: existing deployment stops enforcing the old uniqueness rule even before the
#: country migration has run (the compound index treats a missing country as
#: null and so still rejects duplicate names until the backfill lands).
OBSOLETE_INDEXES: dict[str, list[str]] = {"cities": ["name_key_1"]}

# collection -> list of (field, expireAfterSeconds) TTL specs. The field must be
# a BSON date; TTL deletes are irreversible, so these windows ARE the retention
# policy. ``weather_features`` is the training input and deliberately has none.
# ``timestamp`` is a BSON date for ``raw_weather`` (ingest/backfill) and
# ``weather_data`` (legacy current-conditions snapshot, no live writer since the
# ingest path replaced it); ``prediction_timestamp`` is written by the inference stage.
#: Cutting these windows deletes history irreversibly and forces a retrain, so a
#: shorter value needs the owner's approval plus the `retention-check` evidence;
#: `ensure_indexes` reconciles the live TTL with this table via `collMod`, which
#: is what makes a *future* cut actually apply (a plain `create_index` on an
#: existing TTL raises IndexOptionsConflict and silently keeps the old window).
TTL_INDEXES: dict[str, list[tuple[str, int]]] = {
    "raw_weather": [("timestamp", 180 * 86400)],
    "weather_predictions": [("prediction_timestamp", 90 * 86400)],
    "weather_data": [("timestamp", 30 * 86400)],
}


def create_client(settings: Settings) -> AsyncIOMotorClient:
    """Create the Motor client. ``tz_aware`` guarantees UTC-aware datetimes."""
    return AsyncIOMotorClient(
        settings.mongo_uri,
        serverSelectionTimeoutMS=settings.mongo_timeout_ms,
        tz_aware=True,
    )


async def ping(client: AsyncIOMotorClient) -> None:
    await client.admin.command("ping")


async def ensure_indexes(db: AsyncIOMotorDatabase) -> None:
    # ``create_index`` creates the collection on first use, so a collection that
    # does not exist yet is not an error here.
    for collection, specs in INDEXES.items():
        for spec in specs:
            await db[collection].create_index(spec)
    for collection, names in OBSOLETE_INDEXES.items():
        existing = await db[collection].index_information()
        for name in names:
            if name in existing:
                await db[collection].drop_index(name)
    for collection, specs in UNIQUE_INDEXES.items():
        for spec in specs:
            await db[collection].create_index(spec, unique=True)
    for collection, specs in TTL_INDEXES.items():
        for field, expire_after_seconds in specs:
            await _ensure_ttl(db[collection], field, expire_after_seconds)
    logger.info(
        "MongoDB indexes ensured for %s",
        ", ".join(sorted(set(INDEXES) | set(UNIQUE_INDEXES) | set(TTL_INDEXES))),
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
