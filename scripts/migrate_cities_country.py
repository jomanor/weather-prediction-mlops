"""Backfill ``cities.country`` and replace the ``name_key`` unique index.

The registry identity moved from ``name_key`` to ``(name_key, country)`` so two
same-named cities in different countries can coexist. This migration adds the
missing country to every existing document from a *known* lookup (the seed
stations in ``app/core/cities.py``), then replaces the old single-field unique
index with the compound one. It never invents a country: a document whose name
is not in the lookup makes the whole run refuse and lists it, so an operator can
fix the registry instead of the migration guessing.

Dry-run by default; pass ``--apply`` to write. Safe to re-run: documents that
already carry a valid country are skipped, and an existing compound index is
left alone.

    MONGO_URI="mongodb+srv://..." python scripts/migrate_cities_country.py
    MONGO_URI="mongodb+srv://..." python scripts/migrate_cities_country.py --apply
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pymongo import MongoClient

BACKEND_ROOT = Path(__file__).resolve().parents[1] / "backend"
# The seed tuple is pure stdlib data; importing it keeps the lookup single-sourced.
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.cities import DEFAULT_CITIES  # noqa: E402  (path set above)

#: Overridable so a drill can run against a throwaway database.
DB_NAME = os.getenv("MONGO_DB", "weather_db")
COLLECTION = "cities"
INDEX_NAME = "name_key_1_country_1"
LEGACY_INDEX_NAME = "name_key_1"
BATCH_SIZE = 500
COUNTRY_PATTERN = re.compile(r"^[A-Z]{2}$")

#: ``name_key`` -> country for every station the product knows today. All 14 are
#: Spanish; the registry holds no US station since 2026-11-11, so no ``US`` entry
#: is guessed here. A Pasadena document still in an old database is underivable
#: and makes the run refuse rather than silently stamping the wrong country.
COUNTRY_BY_NAME_KEY: dict[str, str] = {
    name.strip().casefold(): country for name, _lat, _lon, country in DEFAULT_CITIES
}


@dataclass
class Plan:
    total: int = 0
    already: int = 0
    updates: dict[str, list[Any]] = field(default_factory=dict)
    underivable: list[str] = field(default_factory=list)
    legacy_indexes: list[str] = field(default_factory=list)
    index_present: bool = False
    updated: int = 0

    @property
    def to_backfill(self) -> int:
        return sum(len(ids) for ids in self.updates.values())


def _name_key(name: str) -> str:
    return name.strip().casefold()


def _valid_country(value: object) -> str | None:
    """The normalised country when ``value`` already is a valid code, else None."""
    if not isinstance(value, str):
        return None
    normalised = value.strip().upper()
    return normalised if COUNTRY_PATTERN.fullmatch(normalised) else None


def _index_keys(info: dict[str, Any]) -> list[tuple[str, int]]:
    return [(field, direction) for field, direction in info.get("key", [])]


def plan_collection(collection) -> Plan:
    """Read the registry and decide every write the migration would make."""
    plan = Plan(total=collection.count_documents({}))
    for name, info in collection.index_information().items():
        if name == "_id_":
            continue
        keys = _index_keys(info)
        if keys == [("name_key", 1), ("country", 1)] and info.get("unique"):
            plan.index_present = True
        elif keys == [("name_key", 1)]:
            plan.legacy_indexes.append(name)

    projection = {"name": 1, "name_key": 1, "country": 1}
    for doc in collection.find({}, projection):
        norm = _valid_country(doc.get("country"))
        if norm is not None:
            if norm == doc.get("country"):
                plan.already += 1
            else:
                # Lower-case or padded codes are normalised, not rejected.
                plan.updates.setdefault(norm, []).append(doc["_id"])
            continue
        name = doc.get("name")
        key = doc.get("name_key")
        if not isinstance(key, str) or not key:
            key = _name_key(name) if isinstance(name, str) and name.strip() else ""
        country = COUNTRY_BY_NAME_KEY.get(key)
        if country is None:
            label = name if isinstance(name, str) and name else f"_id={doc.get('_id')!r}"
            plan.underivable.append(label)
        else:
            plan.updates.setdefault(country, []).append(doc["_id"])
    return plan


def apply_plan(collection, plan: Plan) -> Plan:
    """Write the plan. Refuses before writing a single document if anything is underivable."""
    if plan.underivable:
        return plan

    for country, ids in plan.updates.items():
        for start in range(0, len(ids), BATCH_SIZE):
            batch = ids[start : start + BATCH_SIZE]
            result = collection.update_many({"_id": {"$in": batch}}, {"$set": {"country": country}})
            plan.updated += result.modified_count

    for name in plan.legacy_indexes:
        collection.drop_index(name)
    if not plan.index_present or plan.legacy_indexes:
        collection.create_index([("name_key", 1), ("country", 1)], unique=True, name=INDEX_NAME)
    return plan


def run(db, apply: bool = False) -> Plan:
    """Plan (and optionally apply) against an open database handle."""
    collection = db[COLLECTION]
    plan = plan_collection(collection)
    return apply_plan(collection, plan) if apply else plan


def migrate(mongo_uri: str, apply: bool = False) -> Plan:
    client = MongoClient(mongo_uri)
    try:
        return run(client[DB_NAME], apply)
    finally:
        client.close()


def _print_refusal(plan: Plan) -> None:
    print(
        f"refusing to run: {len(plan.underivable)} city document(s) have no derivable country",
        file=sys.stderr,
    )
    for label in plan.underivable:
        print(f"  - {label}", file=sys.stderr)
    print(
        "add them to the lookup (or fix the registry) and re-run; nothing was written",
        file=sys.stderr,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="actually write the backfill and rebuild the index (default: dry-run only)",
    )
    args = parser.parse_args()

    mongo_uri = os.getenv("MONGO_URI") or os.getenv("MONGO_URL")
    if not mongo_uri:
        print("MONGO_URI environment variable is not set.", file=sys.stderr)
        return 1

    plan = migrate(mongo_uri, apply=args.apply)
    if plan.underivable:
        _print_refusal(plan)
        return 1

    print(f"registry documents : {plan.total}")
    print(f"already current    : {plan.already}")
    print(f"to backfill        : {plan.to_backfill}")
    for country, ids in sorted(plan.updates.items()):
        print(f"  {country}: {len(ids)}")
    print(f"unique index {INDEX_NAME}: {'present' if plan.index_present else 'missing'}")
    for name in plan.legacy_indexes:
        print(f"legacy index {name}: {'dropped' if args.apply else 'present'}")

    if args.apply:
        print(f"updated documents  : {plan.updated}")
        print(f"index              : {INDEX_NAME}")
    else:
        print("dry run: nothing written; re-run with --apply to migrate")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
