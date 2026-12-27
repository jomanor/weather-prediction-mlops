"""Idempotent 54-city Spanish station registry sync for MongoDB ``cities``.

Upserts the authoritative 54-station Spanish catalog from
``scripts/spain_cities.py`` (all 50 provincial capitals + Ceuta + Melilla +
legacy El Ejido & Paterna) using ``$setOnInsert`` keyed on
``(name_key, country)`` so existing documents and operator-added custom stations
are never wiped or overwritten.

Before writing, runs an Atlas M0 (512 MiB) pre-flight check using logical
``dbStats.dataSize + dbStats.indexSize`` and ``weather_features`` average
document size, warning operators whenever the cluster is near quota or still
holds uncompacted wide feature documents.

Dry-run by default (or pass ``--dry-run`` explicitly); pass ``--apply`` to write.

Usage::

    MONGO_URI="mongodb+srv://..." python scripts/sync_cities.py --dry-run
    MONGO_URI="mongodb+srv://..." python scripts/sync_cities.py --apply
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass, field
from typing import Any

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
for _path in (REPO_ROOT, SCRIPTS_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from pymongo import MongoClient, UpdateOne  # noqa: E402
from pymongo.errors import BulkWriteError, PyMongoError  # noqa: E402
from spain_cities import SPAIN_CITIES, SpainCity  # noqa: E402

from pipeline.mongo_retry import run_with_mongo_retries  # noqa: E402

MB = 1024 * 1024
ATLAS_M0_CAP_MB = 512
ATLAS_M0_CAP_BYTES = ATLAS_M0_CAP_MB * MB
#: Warn operators when Atlas M0 logical usage (dataSize + indexSize) reaches 70%.
PREFLIGHT_WARN_RATIO = 0.70
#: Refuse unforced ``--apply`` when logical usage is >= 85% and new cities would be added.
PREFLIGHT_BLOCK_RATIO = 0.85
#: Compacted ``weather_features`` documents are ~493 B; >1,000 B indicates wide legacy docs.
UNCOMPACTED_FEATURES_AVG_BYTES = 1000

DEFAULT_DB = "weather_db"
CITIES_COLLECTION = "cities"
FEATURES_COLLECTION = "weather_features"
UNIQUE_INDEX_NAME = "name_key_1_country_1"
DUPLICATE_KEY_ERROR = 11000


@dataclass
class PreflightReport:
    """Atlas M0 logical storage health check prior to expanding the station registry."""

    available: bool = False
    data_bytes: int = 0
    index_bytes: int = 0
    features_avg_bytes: float | None = None
    features_count: int = 0
    warnings: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def total_bytes(self) -> int:
        return self.data_bytes + self.index_bytes

    @property
    def total_mb(self) -> float:
        return self.total_bytes / MB

    @property
    def usage_ratio(self) -> float:
        return self.total_bytes / ATLAS_M0_CAP_BYTES if ATLAS_M0_CAP_BYTES else 0.0

    @property
    def near_limit(self) -> bool:
        return self.available and self.usage_ratio >= PREFLIGHT_WARN_RATIO

    @property
    def over_block_threshold(self) -> bool:
        return self.available and self.usage_ratio >= PREFLIGHT_BLOCK_RATIO


@dataclass
class SyncPlan:
    """Dry-run / execution report for syncing ``SPAIN_CITIES`` into ``cities``."""

    catalog_total: int
    existing_total: int = 0
    already_present: list[str] = field(default_factory=list)
    legacy_matched: list[str] = field(default_factory=list)
    to_insert: list[SpainCity] = field(default_factory=list)
    extra_preserved: list[str] = field(default_factory=list)
    inserted: int = 0
    skipped: int = 0
    index_present: bool = False
    preflight: PreflightReport = field(default_factory=PreflightReport)


def _normalise_name_key(doc: dict[str, Any]) -> str:
    key = doc.get("name_key")
    if isinstance(key, str) and key.strip():
        return key.strip().casefold()
    name = doc.get("name")
    if isinstance(name, str) and name.strip():
        return name.strip().casefold()
    return ""


def _normalise_country(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip().upper()
    return cleaned or None


def check_atlas_m0_preflight(
    db,
    *,
    warn_ratio: float = PREFLIGHT_WARN_RATIO,
    uncompacted_threshold: int = UNCOMPACTED_FEATURES_AVG_BYTES,
) -> PreflightReport:
    """Inspect logical Atlas M0 storage (``dataSize + indexSize``) before expansion.

    Never raises: if ``dbStats`` / ``collStats`` are unavailable (e.g. restricted
    role or lightweight mock), returns ``available=False`` with a note so dry-run
    and unit tests remain ergonomic.
    """
    report = PreflightReport()
    try:
        stats = run_with_mongo_retries(
            lambda: db.command("dbStats"),
            label="Atlas M0 preflight dbStats",
        )
    except Exception as exc:  # noqa: BLE001
        report.error = f"dbStats unavailable ({exc.__class__.__name__}: {exc})"
        return report

    if not isinstance(stats, dict) or ("dataSize" not in stats and "indexSize" not in stats):
        report.error = "dbStats did not return dataSize/indexSize"
        return report

    report.available = True
    report.data_bytes = int(stats.get("dataSize") or 0)
    report.index_bytes = int(stats.get("indexSize") or 0)

    try:
        coll_stats = db.command("collStats", FEATURES_COLLECTION)
        if isinstance(coll_stats, dict):
            count = int(coll_stats.get("count") or 0)
            avg_obj = coll_stats.get("avgObjSize")
            report.features_count = count
            if avg_obj is not None and count > 0:
                report.features_avg_bytes = float(avg_obj)
    except Exception:  # noqa: BLE001 - optional secondary check
        pass

    if report.usage_ratio >= warn_ratio:
        report.warnings.append(
            f"Atlas M0 logical usage is {report.total_mb:.1f} MiB / {ATLAS_M0_CAP_MB} MiB "
            f"({report.usage_ratio * 100:.1f}% >= {warn_ratio * 100:.0f}% threshold). "
            "Compact weather_features (`python -m pipeline.features --full`) and apply tuned "
            "TTLs (raw_weather=30d, weather_predictions=14d, prediction_errors=30d) BEFORE "
            "backfilling 54 stations to avoid Atlas M0 error 8000 write blocks."
        )

    if report.features_avg_bytes is not None and report.features_avg_bytes > uncompacted_threshold:
        report.warnings.append(
            f"{FEATURES_COLLECTION} avgObjSize is {report.features_avg_bytes:.0f} B "
            f"across {report.features_count} docs (expected <= {uncompacted_threshold} B "
            "after compaction). Run `python -m pipeline.features --full` before backfilling."
        )

    return report


def _has_compound_unique_index(collection) -> bool:
    try:
        indexes = collection.index_information()
    except Exception:  # noqa: BLE001
        return False
    for name, info in indexes.items():
        if name == "_id_":
            continue
        keys = [(field, direction) for field, direction in info.get("key", [])]
        if keys == [("name_key", 1), ("country", 1)] and info.get("unique"):
            return True
    return False


def plan_sync(
    db,
    *,
    catalog: tuple[SpainCity, ...] = SPAIN_CITIES,
    run_preflight: bool = True,
) -> SyncPlan:
    """Inspect ``db['cities']`` and compute the exact non-destructive upsert plan."""
    collection = db[CITIES_COLLECTION]
    plan = SyncPlan(catalog_total=len(catalog))
    if run_preflight:
        plan.preflight = check_atlas_m0_preflight(db)

    plan.index_present = _has_compound_unique_index(collection)

    existing_docs = run_with_mongo_retries(
        lambda: list(collection.find({}, {"name": 1, "name_key": 1, "country": 1})),
        label="load existing cities for sync",
    )
    plan.existing_total = len(existing_docs)

    existing_keys: set[tuple[str, str]] = set()
    legacy_keys: set[str] = set()
    catalog_keys = {(city.name_key, city.country) for city in catalog}
    catalog_name_keys = {city.name_key for city in catalog}

    for doc in existing_docs:
        key = _normalise_name_key(doc)
        country = _normalise_country(doc.get("country"))
        if not key:
            continue
        if country is None:
            legacy_keys.add(key)
            if key not in catalog_name_keys:
                plan.extra_preserved.append(str(doc.get("name") or key))
        else:
            existing_keys.add((key, country))
            if (key, country) not in catalog_keys:
                plan.extra_preserved.append(str(doc.get("name") or key))

    for city in catalog:
        identity = (city.name_key, city.country)
        if identity in existing_keys:
            plan.already_present.append(city.name)
        elif city.name_key in legacy_keys:
            # Pre-country-migration document exists for this station; skip insert
            # rather than duplicating it.
            plan.legacy_matched.append(city.name)
        else:
            plan.to_insert.append(city)

    plan.extra_preserved.sort()
    return plan


def _execute_upserts(collection, ops: list[UpdateOne]) -> int:
    """Run ``bulk_write`` on real MongoDB, falling back to ``update_one`` on mongomock/fakes."""
    if hasattr(collection, "bulk_write"):
        try:
            result = run_with_mongo_retries(
                lambda: collection.bulk_write(ops, ordered=False),
                label="sync 54-city catalog",
            )
            return int(getattr(result, "upserted_count", 0))
        except BulkWriteError as bwe:
            details = bwe.details or {}
            write_errors = details.get("writeErrors") or []
            codes = [err.get("code") for err in write_errors]
            if write_errors and all(code == DUPLICATE_KEY_ERROR for code in codes):
                return int(details.get("nUpserted", 0))
            raise RuntimeError(
                f"cities sync bulk_write failed with non-duplicate error(s): {bwe}"
            ) from bwe
        except TypeError as exc:
            # mongomock + pymongo >= 4.11 passes unsupported ``sort=`` into
            # BulkOperationBuilder.add_update; fall back to single upserts only
            # for that signature mismatch.
            if "sort" not in str(exc):
                raise

    upserted = 0
    for op in ops:
        res = run_with_mongo_retries(
            lambda o=op: collection.update_one(o._filter, o._doc, upsert=bool(o._upsert)),
            label="sync city upsert",
        )
        if getattr(res, "upserted_id", None) is not None:
            upserted += 1
    return upserted


def apply_sync(db, plan: SyncPlan) -> SyncPlan:
    """Execute *plan* using idempotent ``$setOnInsert`` upserts (never wipes existing docs)."""
    collection = db[CITIES_COLLECTION]
    if not plan.index_present:
        try:
            run_with_mongo_retries(
                lambda: collection.create_index(
                    [("name_key", 1), ("country", 1)],
                    unique=True,
                    name=UNIQUE_INDEX_NAME,
                ),
                label="ensure cities unique index",
            )
            plan.index_present = True
        except PyMongoError as exc:
            print(
                f"[WARN] Could not create unique index {UNIQUE_INDEX_NAME}: {exc}",
                file=sys.stderr,
            )

    if not plan.to_insert:
        plan.inserted = 0
        plan.skipped = len(plan.already_present) + len(plan.legacy_matched)
        return plan

    ops = [
        UpdateOne(
            {"name_key": city.name_key, "country": city.country},
            {"$setOnInsert": city.to_mongo_document()},
            upsert=True,
        )
        for city in plan.to_insert
    ]

    upserted = _execute_upserts(collection, ops)
    plan.inserted = upserted
    plan.skipped = len(plan.already_present) + len(plan.legacy_matched) + (len(ops) - upserted)
    return plan


def sync_cities(
    db,
    *,
    apply: bool = False,
    force: bool = False,
    catalog: tuple[SpainCity, ...] = SPAIN_CITIES,
) -> tuple[SyncPlan, bool]:
    """Plan and optionally apply the 54-city sync.

    Returns ``(plan, blocked)``. When ``apply=True``, ``blocked=True`` indicates
    that Atlas M0 logical usage exceeded ``PREFLIGHT_BLOCK_RATIO`` with new
    cities pending and ``force=False``; nothing was written in that case.
    """
    plan = plan_sync(db, catalog=catalog, run_preflight=True)
    if not apply:
        return plan, False
    if plan.to_insert and plan.preflight.over_block_threshold and not force:
        return plan, True
    return apply_sync(db, plan), False


def _print_preflight(preflight: PreflightReport) -> None:
    if preflight.available:
        print(
            f"Atlas M0 preflight : {preflight.total_mb:.1f} MiB / {ATLAS_M0_CAP_MB} MiB "
            f"({preflight.usage_ratio * 100:.1f}% — "
            f"data {preflight.data_bytes / MB:.1f} MiB + "
            f"index {preflight.index_bytes / MB:.1f} MiB)"
        )
        if preflight.features_avg_bytes is not None:
            print(
                f"weather_features   : {preflight.features_count} docs, "
                f"avgObjSize={preflight.features_avg_bytes:.0f} B"
            )
    elif preflight.error:
        print(f"Atlas M0 preflight : skipped ({preflight.error})")

    for warning in preflight.warnings:
        print(f"[WARN] {warning}", file=sys.stderr)


def _print_plan(plan: SyncPlan, *, apply: bool) -> None:
    _print_preflight(plan.preflight)
    print(f"Catalog stations   : {plan.catalog_total}")
    print(f"Existing in Mongo  : {plan.existing_total}")
    print(f"Already present    : {len(plan.already_present)}")
    if plan.legacy_matched:
        print(f"Legacy matched     : {len(plan.legacy_matched)} (skipped; run migrate_cities)")
    print(f"Pending insert     : {len(plan.to_insert)}")
    if plan.extra_preserved:
        print(
            f"Custom preserved   : {len(plan.extra_preserved)} "
            f"({', '.join(plan.extra_preserved)})"
        )
    print(f"Unique index       : {'present' if plan.index_present else 'missing'}")
    if apply:
        print(f"Inserted           : {plan.inserted}")
        print(f"Skipped            : {plan.skipped}")
    else:
        if plan.to_insert:
            preview = ", ".join(city.name for city in plan.to_insert[:10])
            suffix = f" (+{len(plan.to_insert) - 10} more)" if len(plan.to_insert) > 10 else ""
            print(f"Would insert       : {preview}{suffix}")
        print("[DRY RUN] Nothing written; pass --apply to sync the 54-city catalog.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Idempotently sync the 54-city Spanish station catalog into MongoDB cities."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect existing registry and Atlas M0 headroom without writing (default)",
    )
    mode.add_argument(
        "--apply",
        action="store_true",
        help="Upsert missing stations via $setOnInsert without touching existing docs",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Proceed with --apply even when Atlas M0 preflight exceeds "
            f"{int(PREFLIGHT_BLOCK_RATIO * 100)}% quota"
        ),
    )
    default_mongo = os.getenv("MONGO_URI") or os.getenv("MONGO_URL") or ""
    parser.add_argument(
        "--mongo-url",
        default=default_mongo,
        help="MongoDB connection string (default: MONGO_URI / MONGO_URL env var)",
    )
    parser.add_argument(
        "--db",
        default=os.getenv("MONGO_DB") or DEFAULT_DB,
        help=f"MongoDB database name (default: {DEFAULT_DB})",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    apply = bool(args.apply)

    if not args.mongo_url:
        if apply:
            print("MONGO_URI environment variable is not set.", file=sys.stderr)
            return 1
        # Offline dry-run summary: validate catalog without requiring MongoDB.
        offline_plan = SyncPlan(catalog_total=len(SPAIN_CITIES), to_insert=list(SPAIN_CITIES))
        offline_plan.preflight.error = "MONGO_URI not set (offline dry-run)"
        _print_plan(offline_plan, apply=False)
        return 0

    client = MongoClient(args.mongo_url, serverSelectionTimeoutMS=15000)
    try:
        db = client[args.db]
        plan, blocked = sync_cities(db, apply=apply, force=bool(args.force))
        if blocked:
            _print_preflight(plan.preflight)
            print(
                f"[ERROR] Refusing to insert {len(plan.to_insert)} new station(s): "
                f"Atlas M0 usage is {plan.preflight.total_mb:.1f} MiB / {ATLAS_M0_CAP_MB} MiB "
                f"({plan.preflight.usage_ratio * 100:.1f}% >= "
                f"{PREFLIGHT_BLOCK_RATIO * 100:.0f}%). Compact weather_features and apply "
                "tuned TTLs first, or re-run with --force.",
                file=sys.stderr,
            )
            return 1
        _print_plan(plan, apply=apply)
        return 0
    finally:
        if hasattr(client, "close"):
            client.close()


if __name__ == "__main__":
    raise SystemExit(main())
