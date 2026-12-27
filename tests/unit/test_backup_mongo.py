"""Integrity, safety, and round-trip checks for ``scripts/backup_mongo.py``.

Hermetic: refusal checks assert ``MongoClient`` is never constructed, while
backup/verify/restore round-trip tests run against ``mongomock`` (including
GridFS ``fs.files`` + ``fs.chunks`` binary artifacts, ``ObjectId``, UTC
``datetime``, and metadata-only ``weather_features``).
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone

import mongomock
import pytest
from bson import Binary, ObjectId, json_util

from tests.conftest import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT))

import backup_mongo as bm  # noqa: E402

from pipeline import artifacts  # noqa: E402
from pipeline.settings import ARTIFACT_FORMAT  # noqa: E402


def _write_dump(
    out_dir,
    *,
    source_db: str = "weather_db",
    data: dict[str, list[dict]] | None = None,
    metadata: dict[str, dict] | None = None,
) -> dict:
    """Write a minimal dump + manifest in the on-disk format ``backup`` produces."""
    data = (
        {
            "model_registry": [{"_id": ObjectId(), "model_name": "temp_prediction_1h_LR"}],
            "weather_predictions": [{"_id": ObjectId(), "city": "Madrid", "temperature": 21.5}],
        }
        if data is None
        else data
    )
    entries: dict[str, dict] = {}
    for name, docs in data.items():
        payload = b"".join(
            (json_util.dumps(doc, separators=(",", ":")) + "\n").encode("utf-8") for doc in docs
        )
        (out_dir / f"{name}.jsonl").write_bytes(payload)
        entries[name] = {
            "file": f"{name}.jsonl",
            "documents": len(docs),
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    for name, entry in (metadata or {}).items():
        entries[name] = {"metadata_only": True, **entry}

    manifest = {
        "format": bm.FORMAT,
        "created_at": "2026-12-13T00:00:00+00:00",
        "source": {"database": source_db, "uri": "mongodb://***/weather_db"},
        "collections": entries,
    }
    (out_dir / bm.MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


class _NoConnection:
    """Fails loudly if a refusal path tries to reach Mongo."""

    def __init__(self, *args, **kwargs):
        raise AssertionError("MongoClient must not be constructed for a refused restore")


def _seed_source_db(client: mongomock.MongoClient, db_name: str = "weather_db") -> dict:
    """Seed a realistic source database including GridFS artifact chunks."""
    db = client[db_name]
    created_at = datetime(2026, 12, 13, 12, 30, tzinfo=timezone.utc)
    artifact_bytes = artifacts.dump_payload(
        {
            "format": ARTIFACT_FORMAT,
            "kind": "temperature",
            "horizon": 1,
            "features": ["temperature", "humidity"],
            "pipeline": {"weights": [0.75, -0.1]},
        }
    )
    split = len(artifact_bytes) // 2
    file_id = ObjectId()
    model_id = ObjectId()

    db["cities"].insert_one(
        {"_id": ObjectId(), "name": "Madrid", "country": "ES", "latitude": 40.42, "longitude": -3.7}
    )
    db["model_registry"].insert_one(
        {
            "_id": model_id,
            "model_name": "temp_prediction_1h_ElasticNet",
            "stage": "production",
            "artifact_format": ARTIFACT_FORMAT,
            "gridfs_file_id": file_id,
            "timestamp": created_at,
        }
    )
    db["model_shadow"].insert_one(
        {
            "_id": f"{model_id}_{ObjectId()}",
            "target": "temperature",
            "horizon_hours": 1,
            "n_samples": 14,
            "updated_at": created_at,
        }
    )
    db["fs.files"].insert_one(
        {
            "_id": file_id,
            "filename": "temp_prediction_1h_ElasticNet_20261213_023500.joblib",
            "length": len(artifact_bytes),
            "chunkSize": max(split, 1),
            "uploadDate": created_at,
        }
    )
    db["fs.chunks"].insert_many(
        [
            {
                "_id": ObjectId(),
                "files_id": file_id,
                "n": 0,
                "data": Binary(artifact_bytes[:split]),
            },
            {
                "_id": ObjectId(),
                "files_id": file_id,
                "n": 1,
                "data": Binary(artifact_bytes[split:]),
            },
        ]
    )
    db["weather_predictions"].insert_one(
        {
            "_id": "Madrid_1765629000_1h",
            "city": "Madrid",
            "horizon_hours": 1,
            "predicted_temperature": 14.2,
            "source_timestamp": created_at,
        }
    )
    db["prediction_errors"].insert_one(
        {
            "_id": "Madrid_1765629000_1h",
            "city": "Madrid",
            "horizon_hours": 1,
            "error": -0.3,
            "target_timestamp": created_at,
        }
    )
    db["weather_features"].insert_many(
        [
            {"_id": "Madrid_1", "city": "Madrid", "timestamp": created_at, "temperature": 14.0},
            {"_id": "Madrid_2", "city": "Madrid", "timestamp": created_at, "temperature": 14.5},
        ]
    )
    db["weather_features"].create_index([("city", 1), ("timestamp", -1)])
    return {
        "file_id": file_id,
        "model_id": model_id,
        "artifact_bytes": artifact_bytes,
        "ts": created_at,
    }


# ---------------------------------------------------------------------------
# Verification & safety guards
# ---------------------------------------------------------------------------


def test_supported_collections_include_gridfs_and_registry_state():
    assert "fs.files" in bm.DATA_COLLECTIONS
    assert "fs.chunks" in bm.DATA_COLLECTIONS
    assert "cities" in bm.DATA_COLLECTIONS
    assert "model_shadow" in bm.DATA_COLLECTIONS
    assert "model_registry" in bm.DATA_COLLECTIONS
    assert bm.METADATA_ONLY == ("weather_features",)


def test_verify_accepts_an_intact_dump(tmp_path):
    _write_dump(
        tmp_path,
        metadata={"weather_features": {"documents": 12278, "indexes": ["_id_", "city_1"]}},
    )

    manifest = bm.verify_backup(tmp_path)

    assert manifest["collections"]["model_registry"]["documents"] == 1
    assert manifest["collections"]["weather_features"]["metadata_only"] is True


def test_verify_rejects_a_corrupted_file(tmp_path):
    _write_dump(tmp_path)
    path = tmp_path / "model_registry.jsonl"
    path.write_bytes(path.read_bytes().replace(b"temp_prediction", b"temp_predicti0n"))

    with pytest.raises(bm.BackupError, match="sha256 mismatch"):
        bm.verify_backup(tmp_path)


def test_verify_rejects_a_document_count_mismatch(tmp_path):
    _write_dump(tmp_path)
    path = tmp_path / "weather_predictions.jsonl"
    payload = path.read_bytes() + b'{"_id":"extra"}\n'
    path.write_bytes(payload)

    # Keep the sha256 honest so only the count check can fail.
    manifest_path = tmp_path / bm.MANIFEST
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["collections"]["weather_predictions"]["sha256"] = hashlib.sha256(payload).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(bm.BackupError, match="document count mismatch"):
        bm.verify_backup(tmp_path)


def test_verify_rejects_path_traversal_in_manifest(tmp_path):
    dump_dir = tmp_path / "dump"
    dump_dir.mkdir()
    outside = tmp_path / "escape.jsonl"
    payload = b'{"_id":"x"}\n'
    outside.write_bytes(payload)
    manifest = {
        "format": bm.FORMAT,
        "created_at": "2026-12-13T00:00:00+00:00",
        "source": {"database": "weather_db", "uri": "mongodb://***/weather_db"},
        "collections": {
            "model_registry": {
                "file": "../escape.jsonl",
                "documents": 1,
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        },
    }
    (dump_dir / bm.MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(bm.BackupError, match="escapes"):
        bm.verify_backup(dump_dir)


@pytest.mark.parametrize(
    "mongo_uri",
    [
        "mongodb://127.0.0.1:27018/weather_db",
        "mongodb://127.0.0.1:27018",  # falls back to weather_db / $MONGO_DB
    ],
)
def test_restore_refuses_the_source_database_without_connecting(tmp_path, monkeypatch, mongo_uri):
    _write_dump(tmp_path, source_db="weather_db")
    monkeypatch.delenv("MONGO_DB", raising=False)
    monkeypatch.setattr(bm, "MongoClient", _NoConnection)

    with pytest.raises(bm.BackupError, match="source database"):
        bm.restore_backup(tmp_path, mongo_uri, "weather_db")


def test_restore_refuses_the_manifest_source_database_from_another_uri(tmp_path, monkeypatch):
    _write_dump(tmp_path, source_db="atlas_prod")
    monkeypatch.setattr(bm, "MongoClient", _NoConnection)

    with pytest.raises(bm.BackupError, match="source database"):
        bm.restore_backup(tmp_path, "mongodb://127.0.0.1:27018/local_scratch", "atlas_prod")


@pytest.mark.parametrize("system_db", sorted(bm.SYSTEM_DATABASES))
def test_restore_refuses_system_databases_without_connecting(tmp_path, monkeypatch, system_db):
    _write_dump(tmp_path, source_db="weather_db")
    monkeypatch.setattr(bm, "MongoClient", _NoConnection)

    with pytest.raises(bm.BackupError, match="system database"):
        bm.restore_backup(tmp_path, "mongodb://127.0.0.1:27018/weather_db", system_db)


def test_main_requires_yes_before_touching_anything(tmp_path, monkeypatch):
    _write_dump(tmp_path)
    monkeypatch.setenv("MONGO_URI", "mongodb://127.0.0.1:27018")
    monkeypatch.setattr(bm, "MongoClient", _NoConnection)

    assert bm.main(["--restore", str(tmp_path), "--target-db", "weather_db_restore_drill"]) == 2


def test_redact_uri_drops_credentials_host_and_options():
    redacted = bm.redact_uri(
        "mongodb+srv://user:secret@cluster0.example.mongodb.net/weather_db?retryWrites=true"
    )

    assert redacted == "mongodb+srv://***/weather_db"
    assert "secret" not in redacted
    assert "cluster0" not in redacted


# ---------------------------------------------------------------------------
# Full backup -> verify -> restore round-trip (including GridFS artifacts)
# ---------------------------------------------------------------------------


def test_full_backup_verify_restore_round_trip_preserves_gridfs_and_bson_types(
    tmp_path, monkeypatch
):
    client = mongomock.MongoClient(tz_aware=True)
    seeded = _seed_source_db(client, "weather_db")
    monkeypatch.setattr(bm, "MongoClient", lambda *_a, **_k: client)

    dump_dir = tmp_path / "dump"
    manifest = bm.backup(
        "mongodb://user:secret@127.0.0.1:27018/weather_db",
        dump_dir,
        bm.SUPPORTED_COLLECTIONS,
    )

    assert manifest["source"] == {"database": "weather_db", "uri": "mongodb://***/weather_db"}
    assert manifest["collections"]["weather_features"]["metadata_only"] is True
    assert manifest["collections"]["weather_features"]["documents"] == 2
    assert "city_1_timestamp_-1" in manifest["collections"]["weather_features"]["indexes"]
    assert manifest["collections"]["fs.files"]["documents"] == 1
    assert manifest["collections"]["fs.chunks"]["documents"] == 2
    assert not (dump_dir / "weather_features.jsonl").exists()

    verified = bm.verify_backup(dump_dir)
    assert verified == manifest

    loaded = bm.restore_backup(
        dump_dir,
        "mongodb://user:secret@127.0.0.1:27018/weather_db",
        "weather_db_restore_drill",
    )

    assert loaded == {
        "cities": 1,
        "model_registry": 1,
        "model_shadow": 1,
        "fs.files": 1,
        "fs.chunks": 2,
        "weather_predictions": 1,
        "prediction_errors": 1,
    }

    target = client["weather_db_restore_drill"]
    assert "weather_features" not in target.list_collection_names()

    reg_doc = target["model_registry"].find_one({"_id": seeded["model_id"]})
    assert reg_doc is not None
    assert reg_doc["gridfs_file_id"] == seeded["file_id"]
    assert isinstance(reg_doc["timestamp"], datetime)
    assert reg_doc["timestamp"].replace(tzinfo=timezone.utc) == seeded["ts"]

    file_doc = target["fs.files"].find_one({"_id": seeded["file_id"]})
    assert file_doc is not None
    chunks = list(target["fs.chunks"].find({"files_id": seeded["file_id"]}).sort("n", 1))
    assert len(chunks) == 2
    reassembled = b"".join(bytes(chunk["data"]) for chunk in chunks)
    assert reassembled == seeded["artifact_bytes"]

    payload = artifacts.load_payload(reassembled)
    assert payload["format"] == ARTIFACT_FORMAT
    assert payload["features"] == ["temperature", "humidity"]

    # Standard GridFS indexes are ensured on restored target DB.
    assert "files_id_1_n_1" in target["fs.chunks"].index_information()
    assert "filename_1_uploadDate_1" in target["fs.files"].index_information()


def test_restore_is_idempotent_and_drops_preexisting_target_collections(tmp_path, monkeypatch):
    client = mongomock.MongoClient(tz_aware=True)
    _seed_source_db(client, "weather_db")
    client["restore_scratch"]["model_registry"].insert_one({"_id": ObjectId(), "stale": True})
    monkeypatch.setattr(bm, "MongoClient", lambda *_a, **_k: client)

    dump_dir = tmp_path / "dump"
    bm.backup("mongodb://127.0.0.1:27018/weather_db", dump_dir, bm.SUPPORTED_COLLECTIONS)

    bm.restore_backup(dump_dir, "mongodb://127.0.0.1:27018/weather_db", "restore_scratch")
    bm.restore_backup(dump_dir, "mongodb://127.0.0.1:27018/weather_db", "restore_scratch")

    restored = client["restore_scratch"]
    assert restored["model_registry"].count_documents({}) == 1
    assert restored["model_registry"].find_one({"stale": True}) is None
    assert restored["fs.chunks"].count_documents({}) == 2


def test_load_collection_splits_large_chunks_by_byte_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(bm, "RESTORE_BATCH_MAX_BYTES", 200)
    dump_file = tmp_path / "fs.chunks.jsonl"
    docs = [
        {"_id": ObjectId(), "files_id": ObjectId(), "n": i, "data": Binary(b"x" * 120)}
        for i in range(4)
    ]
    dump_file.write_text(
        "".join(json_util.dumps(doc, separators=(",", ":")) + "\n" for doc in docs),
        encoding="utf-8",
    )

    batch_sizes: list[int] = []
    client = mongomock.MongoClient()
    db = client["target"]
    real_coll = db["fs.chunks"]
    real_insert_many = real_coll.insert_many

    def _recording_insert(batch, ordered=True):
        batch_sizes.append(len(batch))
        return real_insert_many(batch, ordered=ordered)

    monkeypatch.setattr(real_coll, "insert_many", _recording_insert)

    inserted = bm._load_collection(db, "fs.chunks", dump_file)

    assert inserted == 4
    assert len(batch_sizes) == 4
    assert sum(batch_sizes) == 4


def test_cli_backup_and_restore_round_trip(tmp_path, monkeypatch, capsys):
    client = mongomock.MongoClient(tz_aware=True)
    _seed_source_db(client, "weather_db")
    monkeypatch.setenv("MONGO_URI", "mongodb://127.0.0.1:27018/weather_db")
    monkeypatch.setattr(bm, "MongoClient", lambda *_a, **_k: client)

    dump_dir = tmp_path / "cli-dump"
    assert bm.main(["--out", str(dump_dir), "--yes"]) == 0
    assert bm.main(["--restore", str(dump_dir), "--target-db", "cli_drill", "--yes"]) == 0

    out = capsys.readouterr().out
    assert "fs.files: restored 1 doc(s) into cli_drill" in out
    assert "fs.chunks: restored 2 doc(s) into cli_drill" in out
    assert "restored 8 doc(s) into database cli_drill" in out


def test_cli_error_paths(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("MONGO_URI", raising=False)
    monkeypatch.delenv("MONGO_URL", raising=False)
    assert bm.main(["--out", str(tmp_path), "--yes"]) == 2
    assert "MONGO_URI" in capsys.readouterr().err

    monkeypatch.setenv("MONGO_URI", "mongodb://127.0.0.1:27018/weather_db")
    assert bm.main(["--out", str(tmp_path), "--target-db", "bad", "--yes"]) == 2
    assert bm.main(["--restore", str(tmp_path), "--yes"]) == 2
    assert bm.main(["--out", str(tmp_path), "--collections", "nonexistent", "--yes"]) == 1
