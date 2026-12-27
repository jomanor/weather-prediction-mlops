"""Sync local MongoDB collections to MongoDB Atlas (M0 free tier).

Usage:
  1. Set the Atlas SRV string as ``MONGO_URI`` (or ``ATLAS_MONGO_URI``) in ``.env``
     or the environment.
  2. Set ``LOCAL_MONGO_URI`` (or ``MONGO_USERNAME`` + ``MONGO_PASSWORD``) for the
     local MongoDB source, and optionally ``MONGO_DB`` (default ``weather_db``).
  3. Run: ``python scripts/sync_to_atlas.py`` (or ``make sync-atlas``).
     Pass ``--dry-run`` to inspect document counts without writing to Atlas.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from urllib.parse import quote_plus, urlsplit

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from dotenv import load_dotenv  # noqa: E402
from pymongo import MongoClient, ReplaceOne  # noqa: E402

from pipeline.mongo_retry import run_with_mongo_retries  # noqa: E402

#: Single repo-root env file loaded only by ``main()``, never at import time.
ENV_FILE = Path(".env")
DEFAULT_DB = "weather_db"
DEFAULT_LOCAL_HOST = "localhost:27017"
#: Safe per-batch document cap so large collections (e.g. weather_features)
#: stay well below MongoDB's wire-protocol message size limit on Atlas M0.
BATCH_SIZE = 500
COLLECTIONS: tuple[str, ...] = (
    "raw_weather",
    "weather_features",
    "weather_predictions",
)
_LOCAL_HOSTS = frozenset({"", "localhost", "127.0.0.1", "::1"})


def resolve_db_name(uri: str | None = None) -> str:
    """Resolve the database name: ``MONGO_DB`` env var, else URI path, else default."""
    env_db = (os.getenv("MONGO_DB") or "").strip()
    if env_db:
        return env_db
    if uri:
        path_db = urlsplit(uri).path.strip("/")
        if path_db:
            return path_db
    return DEFAULT_DB


def local_mongo_url() -> str:
    """Build the local MongoDB source URI from the environment.

    ``LOCAL_MONGO_URI`` wins; otherwise assembles the docker-compose localhost
    URI from ``MONGO_USERNAME`` (default ``admin``), required ``MONGO_PASSWORD``,
    and ``MONGO_DB`` (default ``weather_db``).
    """
    explicit = (os.getenv("LOCAL_MONGO_URI") or "").strip()
    if explicit:
        return explicit

    password = os.getenv("MONGO_PASSWORD")
    if not password:
        raise ValueError(
            "MONGO_PASSWORD environment variable is required when LOCAL_MONGO_URI is not set."
        )
    user = os.getenv("MONGO_USERNAME") or "admin"
    db_name = resolve_db_name()
    # Percent-encode user/password/db because passwords often contain &, @, or :.
    return (
        f"mongodb://{quote_plus(user)}:{quote_plus(password)}"
        f"@{DEFAULT_LOCAL_HOST}/{quote_plus(db_name)}?authSource=admin"
    )


def atlas_target() -> str | None:
    """Return the configured Atlas URI, checking explicit overrides before ``MONGO_URI``."""
    for key in ("ATLAS_MONGO_URI", "ATLAS_MONGO_URL", "MONGO_URI", "MONGO_URL"):
        value = (os.getenv(key) or "").strip()
        if value:
            return value
    return None


def is_atlas_uri(uri: str | None) -> bool:
    """True only when *uri* targets a non-local MongoDB Atlas cluster."""
    if not uri or not isinstance(uri, str):
        return False
    parts = urlsplit(uri.strip())
    host = (parts.hostname or "").lower()
    if host in _LOCAL_HOSTS:
        return False
    return parts.scheme == "mongodb+srv" or host.endswith(".mongodb.net")


def _flush_batch(
    atlas_coll, operations: list[ReplaceOne], collection_name: str
) -> tuple[int, int, int]:
    result = run_with_mongo_retries(
        lambda: atlas_coll.bulk_write(operations, ordered=False),
        label=f"atlas sync {collection_name}",
    )
    matched = getattr(result, "matched_count", 0) or 0
    modified = getattr(result, "modified_count", 0) or 0
    upserted_ids = getattr(result, "upserted_ids", None)
    upserted = (
        len(upserted_ids)
        if upserted_ids is not None
        else (getattr(result, "upserted_count", 0) or 0)
    )
    return matched, modified, upserted


def sync_collection_to_atlas(
    local_db,
    atlas_db,
    collection_name: str,
    *,
    batch_size: int = BATCH_SIZE,
    dry_run: bool = False,
) -> dict[str, int]:
    """Stream *collection_name* from *local_db* to *atlas_db* in chunked upserts."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    local_coll = local_db[collection_name]
    atlas_coll = atlas_db[collection_name]

    count = local_coll.count_documents({})
    stats = {"scanned": 0, "batches": 0, "matched": 0, "modified": 0, "upserted": 0}
    if count == 0:
        print(f"No documents in local collection '{collection_name}'. Skipping.")
        return stats

    if dry_run:
        planned_batches = (count + batch_size - 1) // batch_size
        print(
            f"[DRY RUN] Would sync {count} document(s) from '{collection_name}' "
            f"in {planned_batches} batch(es) of up to {batch_size}."
        )
        stats["scanned"] = count
        return stats

    print(
        f"Syncing {count} document(s) from local '{collection_name}' to MongoDB Atlas "
        f"(batch_size={batch_size})..."
    )

    batch: list[ReplaceOne] = []
    for doc in local_coll.find():
        doc_id = doc.get("_id")
        if doc_id is None:
            continue
        stats["scanned"] += 1
        batch.append(ReplaceOne({"_id": doc_id}, doc, upsert=True))
        if len(batch) >= batch_size:
            matched, modified, upserted = _flush_batch(atlas_coll, batch, collection_name)
            stats["batches"] += 1
            stats["matched"] += matched
            stats["modified"] += modified
            stats["upserted"] += upserted
            batch = []

    if batch:
        matched, modified, upserted = _flush_batch(atlas_coll, batch, collection_name)
        stats["batches"] += 1
        stats["matched"] += matched
        stats["modified"] += modified
        stats["upserted"] += upserted

    print(
        f"Atlas sync for '{collection_name}': "
        f"scanned={stats['scanned']}, batches={stats['batches']}, "
        f"matched={stats['matched']}, upserted={stats['upserted']}"
    )
    return stats


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {number}")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sync local MongoDB collections to MongoDB Atlas.")
    parser.add_argument(
        "--batch-size",
        type=_positive_int,
        default=BATCH_SIZE,
        help=f"Documents per bulk_write batch (default: {BATCH_SIZE}).",
    )
    parser.add_argument(
        "--collections",
        default=",".join(COLLECTIONS),
        help=f"Comma-separated collections to sync (default: {','.join(COLLECTIONS)}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Count local documents and print planned batches without writing to Atlas.",
    )
    return parser


def _parse_collections(raw: str) -> list[str]:
    names = [name.strip() for name in raw.split(",") if name.strip()]
    if not names:
        raise ValueError("--collections must name at least one collection.")
    return list(dict.fromkeys(names))


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    load_dotenv(ENV_FILE)

    atlas_url = atlas_target()
    if not is_atlas_uri(atlas_url):
        print("----------------------------------------------------------------------")
        print("ATTENTION: MongoDB Atlas connection string required.")
        print("Set the Atlas SRV string as MONGO_URI in .env (or ATLAS_MONGO_URI):")
        print("  MONGO_URI=mongodb+srv://<user>:<password>@<cluster>.mongodb.net/weather_db")
        print("Then re-run: python scripts/sync_to_atlas.py (or `make sync-atlas`)")
        print("----------------------------------------------------------------------")
        return 1

    try:
        local_url = local_mongo_url()
        collections = _parse_collections(args.collections)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    local_db_name = resolve_db_name(local_url)
    atlas_db_name = resolve_db_name(atlas_url)

    print(f"Connecting to Local MongoDB (db={local_db_name})...")
    local_client = MongoClient(local_url)
    atlas_client = None
    try:
        local_db = local_client[local_db_name]
        print(f"Connecting to MongoDB Atlas (db={atlas_db_name})...")
        atlas_client = MongoClient(atlas_url)
        atlas_db = atlas_client[atlas_db_name]

        for coll in collections:
            sync_collection_to_atlas(
                local_db,
                atlas_db,
                coll,
                batch_size=args.batch_size,
                dry_run=args.dry_run,
            )
    finally:
        local_client.close()
        if atlas_client is not None:
            atlas_client.close()

    print("MongoDB Atlas sync complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
