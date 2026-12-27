"""Prune old model artifacts from Atlas.

``pipeline.train.save_model`` pushes a joblib payload to GridFS on every run and
inserts a matching ``model_registry`` document. Nothing ever removes them, so a
daily retrain adds roughly 1-2 MB per day against the 512 MB MongoDB Atlas free
tier.

Retention is **stage-aware**:
- Every artifact referenced by a registry document whose stage is
  ``production`` is kept unconditionally (never pruned).
- ``superseded`` artifacts (rollback history) are bounded to the newest
  ``KEEP_SUPERSEDED`` (default ``2``) per ``(target, horizon)`` slot, ordered by
  ``superseded_at``/``timestamp``/``uploadDate`` so rollback depth stays intact
  without letting GridFS grow unbounded on Atlas M0.
- The ``KEEP`` bound (default ``2``) keeps the newest staging/unstaged artifacts
  per algorithm family.

GridFS files and their registry documents are deleted together, and only for
artifacts actually deleted.

It also ages out ``model_shadow`` A/B documents: orphaned pairs referencing a
pruned registry id are removed immediately, and pairs untouched for
``KEEP_SHADOW_DAYS`` are removed.

Run it after training, or standalone:

    MONGO_URI="mongodb+srv://..." python scripts/prune_models.py
"""

from __future__ import annotations

import os
import re
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import gridfs  # noqa: E402
from pymongo import MongoClient  # noqa: E402

from pipeline.mongo_retry import run_with_mongo_retries  # noqa: E402

# GridFS filenames look like
# "temp_prediction_1h_GradientBoosting_20260924_024501.joblib".
# Group by everything except the trailing timestamp.
MODEL_FILENAME = re.compile(
    r"^(?P<family>(?P<kind>temp|rain)_prediction_(?P<horizon>\d+)h_.+)_\d{8}_\d{6}\.(?:joblib|zip)$"
)
FILENAME_FILTER = {"$regex": "^(temp|rain)_prediction_"}

KEEP = int(os.getenv("KEEP_MODELS", "2"))
#: Maximum superseded (rollback) artifacts kept per ``(target, horizon)`` slot.
KEEP_SUPERSEDED = int(os.getenv("KEEP_SUPERSEDED", "2"))
DB_NAME = "weather_db"
REGISTRY = "model_registry"
SHADOW = "model_shadow"
#: Registry stages that always survive a prune unconditionally.
PROTECTED_STAGES = frozenset({"production"})
#: Shadow A/B docs are refreshed on every inference run while both models live;
#: a pair untouched for this long belongs to a pruned family.
KEEP_SHADOW_DAYS = int(os.getenv("KEEP_SHADOW_DAYS", "30"))
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def _as_utc(value: object) -> datetime:
    if not isinstance(value, datetime):
        return _EPOCH
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def prune_shadow_docs(db, keep_days: int = KEEP_SHADOW_DAYS, now: datetime | None = None) -> int:
    """Delete ``model_shadow`` docs not refreshed in *keep_days*. Returns the count."""
    now = now or datetime.now(timezone.utc)
    cutoff = now - timedelta(days=keep_days)
    result = run_with_mongo_retries(
        lambda: db[SHADOW].delete_many({"updated_at": {"$lt": cutoff}}),
        label="prune stale shadow docs",
    )
    return getattr(result, "deleted_count", 0)


def _registry_by_file(db) -> dict[str, dict]:
    """``gridfs_file_id`` (as text) -> registry doc for every registry entry."""
    by_file: dict[str, dict] = {}
    for doc in db[REGISTRY].find({}):
        file_id = doc.get("gridfs_file_id")
        if file_id is None:
            continue
        by_file[str(file_id)] = doc
    return by_file


def _stage_by_file(db) -> dict[str, str]:
    """``gridfs_file_id`` (as text) -> registry ``stage`` for every registry doc."""
    return {
        file_id: doc["stage"]
        for file_id, doc in _registry_by_file(db).items()
        if doc.get("stage") is not None
    }


def _slot_key(file_doc: dict, reg_doc: dict | None) -> str:
    """Canonical ``(target, horizon)`` slot key for superseded retention."""
    if reg_doc and reg_doc.get("target") and reg_doc.get("horizon_hours") is not None:
        return f"{reg_doc['target']}:{reg_doc['horizon_hours']}h"
    match = MODEL_FILENAME.match(str(file_doc.get("filename", "")))
    if match:
        target = "temperature" if match.group("kind") == "temp" else "rain"
        return f"{target}:{match.group('horizon')}h"
    return str(file_doc.get("filename", "unknown"))


def _superseded_sort_key(file_doc: dict, reg_doc: dict | None) -> tuple[datetime, datetime]:
    """Match ``promote_model._ROLLBACK_SORT``: newest supersede first, then newest run."""
    reg = reg_doc or {}
    return (
        _as_utc(reg.get("superseded_at") or reg.get("timestamp") or file_doc.get("uploadDate")),
        _as_utc(reg.get("timestamp") or file_doc.get("uploadDate")),
    )


def prune_orphan_shadow_docs(db) -> int:
    """Delete shadow docs whose ``(production, shadow)`` pair lost a model.

    ``model_shadow._id`` is ``"{production_id}_{shadow_id}"`` (see
    ``inference.shadow_doc_id``).  A pair that references a registry id that no
    longer exists is unusable, no matter how recently it was refreshed.
    """
    live_ids = {str(doc["_id"]) for doc in db[REGISTRY].find({})}
    removed = 0
    for doc in list(db[SHADOW].find({})):
        parts = str(doc.get("_id", "")).split("_")
        if len(parts) < 2:
            continue
        if all(part in live_ids for part in parts):
            continue
        doc_id = doc["_id"]
        result = run_with_mongo_retries(
            lambda doc_id=doc_id: db[SHADOW].delete_many({"_id": doc_id}),
            label=f"prune orphan shadow {doc_id}",
        )
        removed += getattr(result, "deleted_count", 0)
    return removed


def _split_family(
    db,
    docs: list[dict],
    keep: int,
    *,
    kept_superseded_ids: set[str] | None = None,
    stages: dict[str, str] | None = None,
) -> tuple[list[dict], list[dict]]:
    """``(survivors, doomed)`` for one algorithm family.

    Production artifacts always survive; superseded artifacts survive when their
    id is in *kept_superseded_ids* (the newest ``KEEP_SUPERSEDED`` per slot);
    the ``keep`` newest remaining staging/unstaged artifacts survive too.
    """
    stages = _stage_by_file(db) if stages is None else stages
    ordered = sorted(docs, key=lambda d: _as_utc(d.get("uploadDate")), reverse=True)
    protected: list[dict] = []
    doomed_superseded: list[dict] = []
    others: list[dict] = []
    for doc in ordered:
        doc_key = str(doc["_id"])
        stage = stages.get(doc_key)
        if stage in PROTECTED_STAGES:
            protected.append(doc)
        elif stage == "superseded":
            if kept_superseded_ids is None or doc_key in kept_superseded_ids:
                protected.append(doc)
            else:
                doomed_superseded.append(doc)
        else:
            others.append(doc)
    return protected + others[:keep], doomed_superseded + others[keep:]


def _kept_superseded_ids(
    files: list[dict], registry_by_file: dict[str, dict], keep_superseded: int
) -> set[str]:
    """Select the newest *keep_superseded* superseded file ids per ``(target, horizon)`` slot."""
    if keep_superseded <= 0:
        return set()
    by_slot: dict[str, list[tuple[dict, dict | None]]] = defaultdict(list)
    for file_doc in files:
        reg_doc = registry_by_file.get(str(file_doc["_id"]))
        if (reg_doc or {}).get("stage") != "superseded":
            continue
        by_slot[_slot_key(file_doc, reg_doc)].append((file_doc, reg_doc))

    kept: set[str] = set()
    for items in by_slot.values():
        ordered = sorted(
            items,
            key=lambda pair: _superseded_sort_key(pair[0], pair[1]),
            reverse=True,
        )
        for file_doc, _reg in ordered[:keep_superseded]:
            kept.add(str(file_doc["_id"]))
    return kept


def prune_collections(
    db,
    fs,
    keep: int = KEEP,
    keep_superseded: int = KEEP_SUPERSEDED,
    now: datetime | None = None,
) -> int:
    """Stage-aware prune over *db*, deleting GridFS files with *fs*.

    Separated from :func:`prune` so unit tests can drive it with the in-memory
    registry fake and a fake GridFS (no Mongo, no network).
    """
    matched_files: list[dict] = []
    families: dict[str, list[dict]] = defaultdict(list)
    for doc in db["fs.files"].find({"filename": FILENAME_FILTER}):
        match = MODEL_FILENAME.match(doc["filename"])
        if match:
            matched_files.append(doc)
            families[match.group("family")].append(doc)

    registry_by_file = _registry_by_file(db)
    stages = {
        file_id: doc["stage"]
        for file_id, doc in registry_by_file.items()
        if doc.get("stage") is not None
    }
    kept_superseded = _kept_superseded_ids(matched_files, registry_by_file, keep_superseded)

    removed = 0
    for family, docs in sorted(families.items()):
        survivors, doomed = _split_family(
            db,
            docs,
            keep,
            kept_superseded_ids=kept_superseded,
            stages=stages,
        )
        for doc in doomed:
            file_id = doc["_id"]
            try:
                run_with_mongo_retries(
                    lambda file_id=file_id: fs.delete(file_id),
                    label=f"gridfs delete {doc['filename']}",
                )
            except Exception as exc:  # noqa: BLE001 - a stuck file must not fail the run
                print(f"warn: could not delete {doc['filename']}: {exc}")
                continue
            # Only the registry docs of artifacts actually deleted.
            run_with_mongo_retries(
                lambda file_id=file_id: db[REGISTRY].delete_many({"gridfs_file_id": file_id}),
                label=f"registry delete {doc['filename']}",
            )
            removed += 1
        print(f"{family}: kept {len(survivors)}/{len(docs)}")

    orphan_shadow = prune_orphan_shadow_docs(db)
    stale_shadow = prune_shadow_docs(db, now=now)
    print(f"{SHADOW}: removed {orphan_shadow} orphaned and {stale_shadow} stale A/B doc(s)")

    return removed


def prune(mongo_uri: str, keep: int = KEEP, keep_superseded: int = KEEP_SUPERSEDED) -> int:
    """Delete artifacts beyond production + *keep_superseded* per slot + *keep* staging."""
    client = MongoClient(mongo_uri)
    try:
        db = client[os.getenv("MONGO_DB") or DB_NAME]
        fs = gridfs.GridFS(db)
        return prune_collections(db, fs, keep=keep, keep_superseded=keep_superseded)
    finally:
        client.close()


def main() -> int:
    mongo_uri = os.getenv("MONGO_URI") or os.getenv("MONGO_URL")
    if not mongo_uri:
        print("MONGO_URI environment variable is not set.", file=sys.stderr)
        return 1

    removed = prune(mongo_uri)
    print(
        f"pruned {removed} model artifact(s), keeping production, "
        f"newest {KEEP_SUPERSEDED} superseded per slot, and newest {KEEP} staging per family"
    )
    # GitHub Actions workflow command: surfaces the count as a run notice while
    # remaining ordinary stdout everywhere else (local runs, docker compose).
    print(f"::notice::prune ran: {removed} deleted")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
