"""Unit tests for ``scripts/sync_to_atlas.py``.

Covers import hygiene (no import-time ``.env`` side effects or default password),
URI and database resolution, Atlas target validation, chunked idempotent
``bulk_write`` upserts, transient retry handling, ``--dry-run`` safety, and CLI
exit codes.
"""

from __future__ import annotations

import copy
import importlib
import sys
from types import SimpleNamespace

import pytest
from pymongo.errors import AutoReconnect

from tests.conftest import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts"))

import sync_to_atlas as sync  # noqa: E402


def _mongo_uri(
    host: str,
    *,
    db: str = "",
    user: str = "test-user",
    password: str = "test-pass",
    srv: bool = True,
) -> str:
    """Build a MongoDB URI in code so tests never embed credential-bearing URI literals."""
    scheme = "mongodb+srv" if srv else "mongodb"
    suffix = f"/{db}" if db else ""
    return f"{scheme}://{user}:{password}@{host}{suffix}"


class _FakeCollection:
    """In-memory pymongo collection supporting chunked ``ReplaceOne`` upserts."""

    def __init__(self, docs: list[dict] | None = None, errors: list[Exception | None] = ()):
        self.docs: dict[object, dict] = {}
        self.raw_docs: list[dict] = []
        for doc in docs or []:
            cloned = copy.deepcopy(doc)
            self.raw_docs.append(cloned)
            if "_id" in cloned and cloned["_id"] is not None:
                self.docs[cloned["_id"]] = cloned
        self.errors = list(errors)
        self.batches: list[tuple[int, bool]] = []

    def count_documents(self, query: dict) -> int:
        assert query == {}
        return len(self.raw_docs)

    def find(self):
        return (copy.deepcopy(doc) for doc in self.raw_docs)

    def bulk_write(self, operations, ordered: bool = True):
        ops = list(operations)
        call_index = len(self.batches)
        self.batches.append((len(ops), ordered))
        if call_index < len(self.errors) and self.errors[call_index] is not None:
            raise self.errors[call_index]

        matched = 0
        modified = 0
        upserted_ids: dict[int, object] = {}
        for idx, op in enumerate(ops):
            doc_id = op._filter["_id"]
            replacement = copy.deepcopy(op._doc)
            if doc_id in self.docs:
                matched += 1
                if self.docs[doc_id] != replacement:
                    modified += 1
                self.docs[doc_id] = replacement
            else:
                assert op._upsert is True
                self.docs[doc_id] = replacement
                self.raw_docs.append(replacement)
                upserted_ids[idx] = doc_id
        return SimpleNamespace(
            matched_count=matched,
            modified_count=modified,
            upserted_count=len(upserted_ids),
            upserted_ids=upserted_ids,
        )


class _FakeDb:
    def __init__(self, collections: dict[str, _FakeCollection] | None = None):
        self.collections = dict(collections or {})

    def __getitem__(self, name: str) -> _FakeCollection:
        return self.collections.setdefault(name, _FakeCollection())


class _FakeClient:
    def __init__(self, dbs: dict[str, _FakeDb] | None = None):
        self.dbs = dict(dbs or {})
        self.requested_dbs: list[str] = []
        self.closed = False

    def __getitem__(self, name: str) -> _FakeDb:
        self.requested_dbs.append(name)
        return self.dbs.setdefault(name, _FakeDb())

    def close(self) -> None:
        self.closed = True


# ---------------------------------------------------------------------------
# Import hygiene & security invariants
# ---------------------------------------------------------------------------


def test_import_has_no_dotenv_side_effect_and_no_hardcoded_password(monkeypatch):
    source = (REPO_ROOT / "scripts" / "sync_to_atlas.py").read_text(encoding="utf-8")
    assert "hardcoded-test-password" not in source

    called = []
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: called.append((a, k)))
    monkeypatch.delenv("MONGO_PASSWORD", raising=False)
    monkeypatch.delenv("LOCAL_MONGO_URI", raising=False)
    monkeypatch.delenv("MONGO_URI", raising=False)

    reloaded = importlib.reload(sync)
    assert called == []
    assert not hasattr(reloaded, "LOCAL_MONGO_URL")
    assert not hasattr(reloaded, "ATLAS_MONGO_URL")


# ---------------------------------------------------------------------------
# URI & database resolution
# ---------------------------------------------------------------------------


def test_local_mongo_url_requires_password_when_no_explicit_uri(monkeypatch):
    monkeypatch.delenv("LOCAL_MONGO_URI", raising=False)
    monkeypatch.delenv("MONGO_PASSWORD", raising=False)
    monkeypatch.delenv("MONGO_USERNAME", raising=False)

    with pytest.raises(ValueError, match="MONGO_PASSWORD"):
        sync.local_mongo_url()


def test_local_mongo_url_prefers_explicit_uri(monkeypatch):
    monkeypatch.setenv("LOCAL_MONGO_URI", "mongodb://custom:27017/custom_db")
    monkeypatch.delenv("MONGO_PASSWORD", raising=False)

    assert sync.local_mongo_url() == "mongodb://custom:27017/custom_db"


def test_local_mongo_url_percent_encodes_credentials_and_uses_mongo_db(monkeypatch):
    monkeypatch.delenv("LOCAL_MONGO_URI", raising=False)
    monkeypatch.setenv("MONGO_USERNAME", "ops@team")
    monkeypatch.setenv("MONGO_PASSWORD", "p&ss:w@rd")
    monkeypatch.setenv("MONGO_DB", "weather_staging")

    uri = sync.local_mongo_url()

    expected = (
        _mongo_uri(
            "localhost:27017",
            db="weather_staging",
            user="ops%40team",
            password="p%26ss%3Aw%40rd",
            srv=False,
        )
        + "?authSource=admin"
    )
    assert uri == expected


def test_resolve_db_name_precedence(monkeypatch):
    monkeypatch.delenv("MONGO_DB", raising=False)
    assert sync.resolve_db_name() == "weather_db"
    assert (
        sync.resolve_db_name(_mongo_uri("c.mongodb.net", db="prod_db", user="u", password="p"))
        == "prod_db"
    )

    monkeypatch.setenv("MONGO_DB", "override_db")
    assert (
        sync.resolve_db_name(_mongo_uri("c.mongodb.net", db="prod_db", user="u", password="p"))
        == "override_db"
    )


def test_atlas_target_precedence(monkeypatch):
    for key in ("ATLAS_MONGO_URI", "ATLAS_MONGO_URL", "MONGO_URI", "MONGO_URL"):
        monkeypatch.delenv(key, raising=False)
    assert sync.atlas_target() is None

    url = _mongo_uri("a.mongodb.net", db="db", user="u", password="p")
    monkeypatch.setenv("MONGO_URL", url)
    assert sync.atlas_target() == url

    uri = _mongo_uri("b.mongodb.net", db="db", user="u", password="p")
    monkeypatch.setenv("MONGO_URI", uri)
    assert sync.atlas_target() == uri

    atlas_uri = _mongo_uri("c.mongodb.net", db="db", user="u", password="p")
    monkeypatch.setenv("ATLAS_MONGO_URI", atlas_uri)
    assert sync.atlas_target() == atlas_uri


@pytest.mark.parametrize(
    ("uri", "expected"),
    [
        (
            _mongo_uri("cluster0.abcde.mongodb.net", db="weather_db", user="user", password="pass"),
            True,
        ),
        (
            _mongo_uri(
                "shard-00-00.abcde.mongodb.net:27017",
                db="weather_db",
                user="user",
                password="pass",
                srv=False,
            ),
            True,
        ),
        (None, False),
        ("", False),
        (
            _mongo_uri(
                "localhost:27017", db="weather_db", user="admin", password="secret", srv=False
            ),
            False,
        ),
        (
            _mongo_uri(
                "localhost:27017", db="weather_db", user="admin", password="cluster0", srv=False
            ),
            False,
        ),
        (
            _mongo_uri(
                "127.0.0.1:27017", db="cluster0", user="admin", password="secret", srv=False
            ),
            False,
        ),
        (
            _mongo_uri(
                "example.com:27017", db="cluster0", user="admin", password="secret", srv=False
            ),
            False,
        ),
    ],
)
def test_is_atlas_uri(uri, expected):
    assert sync.is_atlas_uri(uri) is expected


# ---------------------------------------------------------------------------
# sync_collection_to_atlas
# ---------------------------------------------------------------------------


def test_sync_skips_empty_local_collection():
    local_db = _FakeDb({"raw_weather": _FakeCollection()})
    atlas_db = _FakeDb()

    stats = sync.sync_collection_to_atlas(local_db, atlas_db, "raw_weather")

    assert stats == {"scanned": 0, "batches": 0, "matched": 0, "modified": 0, "upserted": 0}
    assert atlas_db["raw_weather"].batches == []


def test_sync_chunks_bulk_writes_and_is_idempotent():
    docs = [{"_id": f"Madrid_{idx}", "city": "Madrid", "temp": float(idx)} for idx in range(7)]
    local_db = _FakeDb({"weather_features": _FakeCollection(docs)})
    atlas_db = _FakeDb()

    first = sync.sync_collection_to_atlas(local_db, atlas_db, "weather_features", batch_size=3)

    assert first["scanned"] == 7
    assert first["batches"] == 3
    assert first["upserted"] == 7
    assert first["matched"] == 0
    assert atlas_db["weather_features"].batches == [(3, False), (3, False), (1, False)]
    assert len(atlas_db["weather_features"].docs) == 7

    # Re-running the exact same sync must upsert nothing and preserve every doc.
    second = sync.sync_collection_to_atlas(local_db, atlas_db, "weather_features", batch_size=3)

    assert second["scanned"] == 7
    assert second["upserted"] == 0
    assert second["matched"] == 7
    assert second["modified"] == 0
    assert len(atlas_db["weather_features"].docs) == 7


def test_sync_skips_docs_without_id():
    docs = [{"_id": "keep-1", "v": 1}, {"v": "no-id"}, {"_id": None, "v": "null-id"}]
    local_db = _FakeDb({"raw_weather": _FakeCollection(docs)})
    atlas_db = _FakeDb()

    stats = sync.sync_collection_to_atlas(local_db, atlas_db, "raw_weather", batch_size=2)

    assert stats["scanned"] == 1
    assert list(atlas_db["raw_weather"].docs) == ["keep-1"]


def test_sync_dry_run_never_writes_to_atlas():
    docs = [{"_id": f"doc-{i}", "v": i} for i in range(5)]
    local_db = _FakeDb({"raw_weather": _FakeCollection(docs)})
    atlas_db = _FakeDb()

    stats = sync.sync_collection_to_atlas(
        local_db, atlas_db, "raw_weather", batch_size=2, dry_run=True
    )

    assert stats["scanned"] == 5
    assert stats["batches"] == 0
    assert atlas_db["raw_weather"].batches == []
    assert atlas_db["raw_weather"].docs == {}


def test_sync_retries_transient_mongo_errors(monkeypatch):
    docs = [{"_id": "doc-1", "v": 1}]
    local_db = _FakeDb({"raw_weather": _FakeCollection(docs)})
    atlas_coll = _FakeCollection(errors=[AutoReconnect("transient drop"), None])
    atlas_db = _FakeDb({"raw_weather": atlas_coll})
    real_retry = sync.run_with_mongo_retries
    monkeypatch.setattr(
        sync,
        "run_with_mongo_retries",
        lambda fn, **kwargs: real_retry(fn, sleep=lambda _s: None, **kwargs),
    )

    stats = sync.sync_collection_to_atlas(local_db, atlas_db, "raw_weather", batch_size=10)

    assert stats["upserted"] == 1
    assert len(atlas_coll.batches) == 2


def test_sync_rejects_non_positive_batch_size():
    with pytest.raises(ValueError, match="batch_size"):
        sync.sync_collection_to_atlas(_FakeDb(), _FakeDb(), "raw_weather", batch_size=0)


# ---------------------------------------------------------------------------
# main() CLI
# ---------------------------------------------------------------------------


def test_main_refuses_non_atlas_uri_without_connecting(monkeypatch, capsys):
    monkeypatch.setattr(sync, "load_dotenv", lambda *_a, **_k: False)
    monkeypatch.delenv("ATLAS_MONGO_URI", raising=False)
    monkeypatch.delenv("ATLAS_MONGO_URL", raising=False)
    monkeypatch.setenv(
        "MONGO_URI",
        _mongo_uri("localhost:27017", db="weather_db", user="admin", password="secret", srv=False),
    )
    monkeypatch.setattr(
        sync,
        "MongoClient",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("must not connect")),
    )

    code = sync.main([])

    assert code == 1
    out = capsys.readouterr().out
    assert "MongoDB Atlas connection string required" in out
    assert "secret" not in out


def test_main_refuses_missing_local_password(monkeypatch, capsys):
    monkeypatch.setattr(sync, "load_dotenv", lambda *_a, **_k: False)
    monkeypatch.setenv(
        "ATLAS_MONGO_URI",
        _mongo_uri("cluster0.xyz.mongodb.net", db="weather_db", user="u", password="p"),
    )
    monkeypatch.delenv("LOCAL_MONGO_URI", raising=False)
    monkeypatch.delenv("MONGO_PASSWORD", raising=False)

    code = sync.main([])

    assert code == 1
    assert "MONGO_PASSWORD" in capsys.readouterr().err


def test_main_respects_mongo_db_override_and_closes_clients(monkeypatch, capsys):
    monkeypatch.setattr(sync, "load_dotenv", lambda *_a, **_k: False)
    monkeypatch.setenv("LOCAL_MONGO_URI", "mongodb://local:27017")
    monkeypatch.setenv(
        "ATLAS_MONGO_URI",
        _mongo_uri("cluster0.xyz.mongodb.net", user="u", password="test-credential"),
    )
    monkeypatch.setenv("MONGO_DB", "custom_weather_db")

    local_client = _FakeClient(
        {
            "custom_weather_db": _FakeDb(
                {
                    "raw_weather": _FakeCollection([{"_id": "m1", "city": "Madrid"}]),
                    "weather_features": _FakeCollection([{"_id": "f1", "city": "Madrid"}]),
                    "weather_predictions": _FakeCollection(),
                }
            )
        }
    )
    atlas_client = _FakeClient()
    clients = [local_client, atlas_client]
    monkeypatch.setattr(sync, "MongoClient", lambda _uri: clients.pop(0))

    code = sync.main(["--batch-size", "2"])

    assert code == 0
    assert local_client.requested_dbs == ["custom_weather_db"]
    assert atlas_client.requested_dbs == ["custom_weather_db"]
    assert local_client.closed is True
    assert atlas_client.closed is True
    assert list(atlas_client.dbs["custom_weather_db"]["raw_weather"].docs) == ["m1"]
    assert list(atlas_client.dbs["custom_weather_db"]["weather_features"].docs) == ["f1"]
    captured = capsys.readouterr()
    assert "test-credential" not in captured.out
    assert "test-credential" not in captured.err
