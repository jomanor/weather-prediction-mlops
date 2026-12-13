"""Integrity and safety checks for ``scripts/backup_mongo.py``.

Hermetic: every check under test reads local files. ``MongoClient`` is patched
in the restore-refusal tests to prove they fail before any connection is made.
"""

from __future__ import annotations

import hashlib
import json
import sys

import pytest
from bson import ObjectId, json_util

from tests.conftest import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts"))

import backup_mongo as bm  # noqa: E402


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
