"""``scripts/migrate_cities_country.py`` backfills from a known lookup and refuses to guess.

The migration writes the country that completes the ``(name_key, country)``
identity, then replaces the old single-field unique index. These tests pin the
three properties that matter: only lookup-known cities are filled, a document
whose country cannot be derived stops the whole run before any write, and a
second run is a no-op.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

from tests.conftest import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts"))

import migrate_cities_country as migration  # noqa: E402

COMPOUND = ("name_key_1_country_1", [("name_key", 1), ("country", 1)])


class _Collection:
    def __init__(self, docs: list[dict], indexes: dict | None = None) -> None:
        self.docs = list(docs)
        self.indexes = dict(indexes or {})
        self.updates: list[tuple[dict, dict]] = []
        self.dropped: list[str] = []
        self.created: list[tuple] = []

    def count_documents(self, _query):
        return len(self.docs)

    def find(self, _query, _projection=None):
        return list(self.docs)

    def index_information(self):
        return self.indexes

    def update_many(self, query, update):
        ids = set(query["_id"]["$in"])
        modified = 0
        for doc in self.docs:
            if doc["_id"] in ids and doc.get("country") != update["$set"]["country"]:
                doc.update(update["$set"])
                modified += 1
        self.updates.append((query, update))
        return SimpleNamespace(modified_count=modified)

    def drop_index(self, name):
        self.dropped.append(name)
        self.indexes.pop(name, None)

    def create_index(self, keys, unique=False, name=None):
        self.created.append((name, keys, unique))
        self.indexes[name or "generated"] = {"key": keys, "unique": unique}


class _Db(dict):
    def __init__(self, collection: _Collection) -> None:
        super().__init__({migration.COLLECTION: collection})


LEGACY = {"name_key_1": {"key": [("name_key", 1)], "unique": True}}


def _spanish(*names: str) -> list[dict]:
    return [
        {"_id": index, "name": name, "name_key": name.casefold()}
        for index, name in enumerate(names)
    ]


def test_plan_backfills_the_known_stations_and_skips_current_ones():
    collection = _Collection(
        _spanish("Malaga", "Madrid") + [{"_id": 9, "name": "Alicante", "country": "ES"}],
        LEGACY,
    )

    plan = migration.plan_collection(collection)

    assert plan.total == 3
    assert plan.already == 1
    assert plan.to_backfill == 2
    assert plan.updates == {"ES": [0, 1]}
    assert plan.legacy_indexes == ["name_key_1"]
    assert plan.underivable == []


def test_apply_writes_the_country_and_replaces_the_unique_index():
    collection = _Collection(_spanish("Malaga", "Madrid"), LEGACY)

    plan = migration.run(_Db(collection), apply=False)  # type: ignore[arg-type]
    assert plan.updated == 0
    assert collection.updates == []  # dry run writes nothing

    plan = migration.run(_Db(collection), apply=True)  # type: ignore[arg-type]
    assert plan.updated == 2
    assert [doc["country"] for doc in collection.docs] == ["ES", "ES"]
    assert collection.dropped == ["name_key_1"]
    assert collection.created == [(COMPOUND[0], COMPOUND[1], True)]
    assert collection.indexes["name_key_1_country_1"]["unique"] is True


def test_a_second_apply_is_a_no_op():
    collection = _Collection(
        _spanish("Malaga") + [{"_id": 1, "name": "Madrid", "country": "ES"}], LEGACY
    )
    migration.run(_Db(collection), apply=True)  # type: ignore[arg-type]

    updates_after_first = len(collection.updates)
    created_after_first = len(collection.created)
    plan = migration.run(_Db(collection), apply=True)  # type: ignore[arg-type]

    assert plan.updated == 0
    assert plan.already == 2
    assert len(collection.updates) == updates_after_first
    assert len(collection.created) == created_after_first


def test_an_underivable_document_refuses_the_whole_run():
    collection = _Collection(
        _spanish("Madrid") + [{"_id": 7, "name": "Springfield", "name_key": "springfield"}],
        LEGACY,
    )

    plan = migration.run(_Db(collection), apply=True)  # type: ignore[arg-type]

    assert plan.underivable == ["Springfield"]
    assert plan.updated == 0
    # Not even the known station was written, and the index is untouched.
    assert collection.updates == []
    assert collection.dropped == []
    assert collection.created == []
    assert collection.docs[0].get("country") is None


def test_lower_case_country_is_normalised_not_treated_as_underivable():
    collection = _Collection(
        [{"_id": 1, "name": "Madrid", "name_key": "madrid", "country": "es"}], {}
    )

    plan = migration.run(_Db(collection), apply=True)  # type: ignore[arg-type]

    assert plan.updated == 1
    assert collection.docs[0]["country"] == "ES"
    assert collection.created == [(COMPOUND[0], COMPOUND[1], True)]
