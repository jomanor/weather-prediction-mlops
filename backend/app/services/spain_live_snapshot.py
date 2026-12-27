"""Refresh the durable 120-city Spain live weather snapshot in MongoDB.

Run from GitHub Actions (or an operator shell) so a Render egress IP that is
rate-limited by Open-Meteo still serves the full 120-city mesh from the last
successful snapshot instead of falling back to the 14 persisted stations.
"""

from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timezone

from pymongo import MongoClient

from app.core.config import Settings
from app.services.spain_live import SpainLiveService

SNAPSHOT_COLLECTION = "spain_live_snapshot"
SNAPSHOT_ID = "latest"


async def refresh_snapshot(settings: Settings) -> int:
    """Fetch all 120 cities from Open-Meteo and upsert the latest snapshot."""
    service = SpainLiveService(settings)
    try:
        collection = await service.collect()
    finally:
        await service.aclose()

    client = MongoClient(settings.mongo_uri, serverSelectionTimeoutMS=15000)
    try:
        db = client[settings.mongo_db]
        db[SNAPSHOT_COLLECTION].replace_one(
            {"_id": SNAPSHOT_ID},
            {
                "_id": SNAPSHOT_ID,
                "stored_at": datetime.now(timezone.utc),
                "fetched_at": collection.fetched_at,
                "count": collection.count,
                "payload": collection.model_dump(mode="json"),
            },
            upsert=True,
        )
    finally:
        client.close()
    return collection.count


def main() -> int:
    try:
        count = asyncio.run(refresh_snapshot(Settings()))
    except Exception as exc:  # noqa: BLE001 - CLI reports the upstream failure cleanly
        print(f"Spain live snapshot refresh failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"Spain live snapshot refreshed: {count} cities")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
