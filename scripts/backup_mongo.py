"""Back up the Mongo collections that matter, and restore them into a scratch DB.

PLAT-04. The production database is a 512 MB Atlas free tier whose bulk is
``weather_features`` (262 MiB, rebuildable from ``raw_weather``). The
collections whose loss is unrecoverable -- ``cities``, ``model_registry`` (which
model is served and the GridFS ids behind it), ``model_shadow``, GridFS
``fs.files`` and ``fs.chunks`` (the model artifact binaries themselves),
``weather_predictions`` and ``prediction_errors`` -- are small. This script
dumps those collections, records ``weather_features`` as metadata (document
count and indexes) without touching its documents, and writes a manifest with
the per-collection document count and sha256 so a truncated or edited dump
cannot be restored silently.

The dump is Extended JSON (one document per line), so ``ObjectId``, ``datetime``,
``Binary`` GridFS chunks and every other BSON type round-trip exactly. Backing
up only reads from Mongo; restoring writes to a **separate** database and
refuses to run when ``--target-db`` names the source database or a MongoDB
system database.

Usage::

    MONGO_URI="mongodb://127.0.0.1:27018" python scripts/backup_mongo.py \
        --out /tmp/weather-backup --yes

    MONGO_URI="mongodb://127.0.0.1:27018" python scripts/backup_mongo.py \
        --restore /tmp/weather-backup --target-db weather_db_restore_drill --yes

The source database is the path component of ``MONGO_URI`` when present, else
``MONGO_DB`` (default ``weather_db``). Credentials and the host are redacted in
the manifest; the raw URI is never written to disk.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from bson import json_util
from pymongo import MongoClient

DEFAULT_DB = "weather_db"
#: Collections whose loss cannot be rebuilt (including GridFS model binaries
#: so restored ``model_registry`` entries keep intact ``gridfs_file_id`` targets).
DATA_COLLECTIONS = (
    "cities",
    "model_registry",
    "model_shadow",
    "fs.files",
    "fs.chunks",
    "weather_predictions",
    "prediction_errors",
)
#: Derived, 262 MiB in production: metadata only, never the documents.
METADATA_ONLY = ("weather_features",)
SUPPORTED_COLLECTIONS = DATA_COLLECTIONS + METADATA_ONLY
MANIFEST = "manifest.json"
FORMAT = "weather-prediction-mlops/mongo-jsonl-v1"
#: Never a restore target, even with --yes.
SYSTEM_DATABASES = frozenset({"admin", "config", "local"})
#: Restore batch limits: cap both doc count and serialized byte volume so
#: 255 KiB GridFS ``fs.chunks`` documents never exceed MongoDB's 48 MiB limit.
RESTORE_BATCH_DOCS = 1000
RESTORE_BATCH_MAX_BYTES = 8 * 1024 * 1024


class BackupError(RuntimeError):
    """A dump is invalid or a restore was refused."""


def source_db_name(mongo_uri: str) -> str:
    """Database encoded in the URI path, else ``MONGO_DB``, else ``weather_db``."""
    path = urlsplit(mongo_uri).path
    name = path.strip("/")
    if name:
        return name
    return os.getenv("MONGO_DB", DEFAULT_DB)


def redact_uri(mongo_uri: str) -> str:
    """Scheme + database path only: credentials, host and options are dropped."""
    parts = urlsplit(mongo_uri)
    if not parts.scheme:
        return "***"
    path = parts.path if parts.path.startswith("/") else ""
    return f"{parts.scheme}://***{path}"


def _write_manifest(out_dir: Path, manifest: dict) -> Path:
    path = out_dir / MANIFEST
    tmp = path.with_name(MANIFEST + ".tmp")
    tmp.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)
    return path


def _collection_metadata(db, name: str) -> dict:
    """Document count and index names for a metadata-only collection."""
    collection = db[name]
    if name not in db.list_collection_names():
        return {"metadata_only": True, "documents": 0, "indexes": []}
    return {
        "metadata_only": True,
        "documents": collection.estimated_document_count(),
        "indexes": sorted(collection.index_information()),
    }


def _dump_collection(collection, out_path: Path) -> dict:
    """Stream *collection* to one Extended-JSON document per line."""
    tmp = out_path.with_name(out_path.name + ".tmp")
    digest = hashlib.sha256()
    documents = 0
    with tmp.open("wb") as handle:
        for doc in collection.find({}):
            line = (json_util.dumps(doc, separators=(",", ":")) + "\n").encode("utf-8")
            handle.write(line)
            digest.update(line)
            documents += 1
    os.replace(tmp, out_path)
    return {
        "file": out_path.name,
        "documents": documents,
        "bytes": out_path.stat().st_size,
        "sha256": digest.hexdigest(),
    }


def backup(mongo_uri: str, out_dir: str | Path, collections) -> dict:
    """Dump *collections* to *out_dir* and return the manifest that was written.

    Read-only against Mongo: the only pymongo call is ``find({})``.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    db_name = source_db_name(mongo_uri)

    client = MongoClient(mongo_uri, tz_aware=True)
    try:
        db = client[db_name]
        entries: dict[str, dict] = {}
        for name in collections:
            if name in METADATA_ONLY:
                entries[name] = _collection_metadata(db, name)
                print(f"{name}: metadata only, {entries[name]['documents']} doc(s)")
                continue
            entry = _dump_collection(db[name], out / f"{name}.jsonl")
            entries[name] = entry
            print(f"{name}: {entry['documents']} doc(s), sha256 {entry['sha256']}")
    finally:
        client.close()

    manifest = {
        "format": FORMAT,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": {"database": db_name, "uri": redact_uri(mongo_uri)},
        "collections": entries,
    }
    path = _write_manifest(out, manifest)
    print(f"manifest: {path}")
    return manifest


def load_manifest(dump_dir: str | Path) -> dict:
    """Read and shape-check ``manifest.json`` (no data files touched)."""
    path = Path(dump_dir) / MANIFEST
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise BackupError(f"no {MANIFEST} in {dump_dir}") from exc
    except json.JSONDecodeError as exc:
        raise BackupError(f"{path} is not valid JSON: {exc}") from exc

    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
        raise BackupError(f"{path}: unsupported dump format, expected {FORMAT!r}")
    if not isinstance(manifest.get("collections"), dict):
        raise BackupError(f"{path}: missing a 'collections' object")
    return manifest


def _hash_and_count(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    lines = 0
    with path.open("rb") as handle:
        for line in handle:
            digest.update(line)
            lines += 1
    return digest.hexdigest(), lines


def _verify_entries(dump_dir: Path, manifest: dict) -> None:
    root = dump_dir.resolve()
    for name, entry in manifest["collections"].items():
        if not isinstance(entry, dict):
            raise BackupError(f"{name}: manifest entry is not an object")
        if entry.get("metadata_only"):
            continue

        filename = entry.get("file")
        expected_sha = entry.get("sha256")
        expected_count = entry.get("documents")
        if not isinstance(filename, str) or not filename:
            raise BackupError(f"{name}: manifest entry has no file")
        if not isinstance(expected_count, int) or expected_count < 0:
            raise BackupError(f"{name}: manifest entry has no valid document count")
        if not isinstance(expected_sha, str) or len(expected_sha) != 64:
            raise BackupError(f"{name}: manifest entry has no sha256")

        path = (dump_dir / filename).resolve()
        if path.parent != root:
            raise BackupError(f"{name}: dump file {filename!r} escapes {root}")
        if not path.is_file():
            raise BackupError(f"{name}: dump file {path} is missing")

        actual_sha, actual_count = _hash_and_count(path)
        if actual_sha != expected_sha:
            raise BackupError(
                f"{name}: sha256 mismatch for {path.name} "
                f"(manifest {expected_sha}, file {actual_sha})"
            )
        if actual_count != expected_count:
            raise BackupError(
                f"{name}: document count mismatch for {path.name} "
                f"(manifest {expected_count}, file {actual_count})"
            )


def verify_backup(dump_dir: str | Path) -> dict:
    """Validate the manifest, every file's sha256 and its line count."""
    out = Path(dump_dir)
    manifest = load_manifest(out)
    _verify_entries(out, manifest)
    return manifest


def _refuse_unsafe_target(manifest: dict, mongo_uri: str, target_db: str) -> None:
    source_dbs = {source_db_name(mongo_uri)}
    manifest_db = manifest.get("source", {}).get("database")
    if isinstance(manifest_db, str) and manifest_db:
        source_dbs.add(manifest_db)
    if target_db in SYSTEM_DATABASES:
        raise BackupError(f"refusing to restore into system database {target_db!r}")
    if target_db in source_dbs:
        raise BackupError(
            f"refusing to restore into the source database {target_db!r}; "
            "pass a separate --target-db"
        )


def _ensure_gridfs_indexes(target_db, restored_collections: set[str]) -> None:
    """Create standard GridFS indexes when GridFS collections were restored."""
    if "fs.chunks" in restored_collections:
        target_db["fs.chunks"].create_index([("files_id", 1), ("n", 1)], unique=True)
    if "fs.files" in restored_collections:
        target_db["fs.files"].create_index([("filename", 1), ("uploadDate", 1)])


def _load_collection(target_db, name: str, path: Path) -> int:
    if name in target_db.list_collection_names():
        target_db.drop_collection(name)
    collection = target_db[name]
    inserted = 0
    batch: list[dict] = []
    batch_bytes = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            line_bytes = len(line.encode("utf-8"))
            if batch and (
                len(batch) >= RESTORE_BATCH_DOCS
                or batch_bytes + line_bytes > RESTORE_BATCH_MAX_BYTES
            ):
                collection.insert_many(batch, ordered=True)
                inserted += len(batch)
                batch = []
                batch_bytes = 0
            batch.append(json_util.loads(line))
            batch_bytes += line_bytes
    if batch:
        collection.insert_many(batch, ordered=True)
        inserted += len(batch)
    if inserted == 0:
        target_db.create_collection(name)
    return inserted


def restore_backup(dump_dir: str | Path, mongo_uri: str, target_db: str) -> dict[str, int]:
    """Load a verified dump into *target_db* (never the source database).

    A collection that already exists in *target_db* is dropped first, so a
    re-run reproduces the dump exactly instead of appending duplicates.
    """
    target_db = (target_db or "").strip()
    if not target_db:
        raise BackupError("--target-db must not be empty")

    manifest = load_manifest(dump_dir)
    _refuse_unsafe_target(manifest, mongo_uri, target_db)
    _verify_entries(Path(dump_dir), manifest)

    loaded: dict[str, int] = {}
    client = MongoClient(mongo_uri, tz_aware=True)
    try:
        db = client[target_db]
        for name, entry in manifest["collections"].items():
            if entry.get("metadata_only"):
                continue
            loaded[name] = _load_collection(db, name, Path(dump_dir) / entry["file"])
            print(f"{name}: restored {loaded[name]} doc(s) into {target_db}")
        _ensure_gridfs_indexes(db, set(loaded))
    finally:
        client.close()
    return loaded


def _parse_collections(raw: str) -> list[str]:
    names = [name.strip() for name in raw.split(",") if name.strip()]
    if not names:
        raise BackupError("--collections must name at least one collection")
    unknown = sorted(set(names) - set(SUPPORTED_COLLECTIONS))
    if unknown:
        raise BackupError(
            f"unsupported collection(s): {', '.join(unknown)}; "
            f"choose from {', '.join(SUPPORTED_COLLECTIONS)}"
        )
    return list(dict.fromkeys(names))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", help="directory to write the dump into")
    action.add_argument("--restore", metavar="DIR", help="dump directory to load")
    parser.add_argument(
        "--collections",
        default=",".join(SUPPORTED_COLLECTIONS),
        help="comma separated collections to dump (default: all supported collections)",
    )
    parser.add_argument(
        "--target-db",
        help="database to restore into; must differ from the source database",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="confirm the operation; without it nothing is written",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.yes:
        print("refusing to run without --yes (backup writes files, restore writes a DB)")
        return 2

    mongo_uri = os.getenv("MONGO_URI") or os.getenv("MONGO_URL")
    if not mongo_uri:
        print("MONGO_URI environment variable is not set.", file=sys.stderr)
        return 2

    try:
        if args.out:
            if args.target_db:
                print("--target-db is only valid with --restore", file=sys.stderr)
                return 2
            collections = _parse_collections(args.collections)
            backup(mongo_uri, args.out, collections)
            return 0

        if not args.target_db:
            print("--restore requires --target-db NAME", file=sys.stderr)
            return 2
        loaded = restore_backup(args.restore, mongo_uri, args.target_db)
        total = sum(loaded.values())
        print(f"restored {total} doc(s) into database {args.target_db}")
        return 0
    except BackupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
