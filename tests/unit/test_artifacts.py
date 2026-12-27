"""Unit tests for ``pipeline/artifacts.py`` -- joblib serialization and SHA-256 integrity."""

from __future__ import annotations

import io
from unittest.mock import patch

import joblib
import numpy as np
import pytest
from sklearn.linear_model import Ridge

from pipeline import artifacts
from pipeline.settings import ARTIFACT_FORMAT, ARTIFACT_SUFFIX


class _FakeGridOut:
    def __init__(self, data: bytes):
        self._data = data

    def read(self) -> bytes:
        return self._data


class _FakeGridFS:
    def __init__(self):
        self.files: dict = {}
        self.filenames: dict = {}
        self.deleted: list = []

    def put(self, handle, *, _id, filename):
        self.files[_id] = handle.read()
        self.filenames[_id] = filename

    def get(self, file_id):
        return _FakeGridOut(self.files[file_id])

    def exists(self, file_id) -> bool:
        return file_id in self.files

    def delete(self, file_id) -> None:
        self.deleted.append(file_id)
        self.files.pop(file_id, None)


def _sample_payload(**overrides) -> dict:
    model = Ridge().fit(np.array([[1.0], [2.0], [3.0]]), np.array([2.0, 4.0, 6.0]))
    payload = {
        "format": ARTIFACT_FORMAT,
        "kind": "temperature",
        "horizon": 1,
        "features": ["temperature", "humidity"],
        "pipeline": model,
        "target_mode": "residual",
        "baseline_feature": "temperature",
    }
    payload.update(overrides)
    return payload


class TestPayloadSerialization:
    def test_dump_and_load_round_trip_with_sha256_verification(self):
        payload = _sample_payload()
        raw = artifacts.dump_payload(payload)
        digest = artifacts.compute_sha256(raw)

        assert len(digest) == 64
        loaded = artifacts.load_payload(raw, expected_sha256=digest)

        assert loaded["format"] == ARTIFACT_FORMAT
        assert loaded["features"] == ["temperature", "humidity"]
        assert loaded["target_mode"] == "residual"
        expected_pred = payload["pipeline"].predict(np.array([[4.0]]))[0]
        assert loaded["pipeline"].predict(np.array([[4.0]]))[0] == pytest.approx(expected_pred)

    def test_dump_rejects_wrong_format(self):
        with pytest.raises(ValueError, match="artifact format"):
            artifacts.dump_payload({"format": "spark-pipeline"})

    def test_load_rejects_non_dict_or_wrong_format(self):
        buf = io.BytesIO()
        joblib.dump({"format": "legacy-v0"}, buf)
        with pytest.raises(ValueError, match="unsupported model artifact"):
            artifacts.load_payload(buf.getvalue())

        buf2 = io.BytesIO()
        joblib.dump([1, 2, 3], buf2)
        with pytest.raises(ValueError, match="unsupported model artifact"):
            artifacts.load_payload(buf2.getvalue())

    def test_sha256_mismatch_fails_before_unpickling(self):
        raw = artifacts.dump_payload(_sample_payload())
        tampered = raw + b"\x00"
        good_digest = artifacts.compute_sha256(raw)

        with patch.object(
            artifacts.joblib, "load", side_effect=AssertionError("must not unpickle tampered bytes")
        ):
            with pytest.raises(ValueError, match="SHA-256 mismatch"):
                artifacts.load_payload(tampered, expected_sha256=good_digest)

    def test_compress_level_3_shrinks_hgb_payload_and_loads_legacy_uncompressed(self):
        from sklearn.ensemble import HistGradientBoostingRegressor

        from pipeline.blending import ResidualBlendRegressor

        rng = np.random.default_rng(42)
        X = rng.normal(size=(400, 12)).astype(np.float32)
        y = (X[:, 0] * 2.5 - X[:, 1] + rng.normal(0, 0.2, 400)).astype(np.float32)
        hgb = HistGradientBoostingRegressor(max_iter=80, max_depth=5, random_state=42).fit(X, y)
        ridge = Ridge(alpha=10.0).fit(X, y)
        blended = ResidualBlendRegressor(primary=hgb, linear=ridge, weight=0.8)

        payload = _sample_payload(pipeline=blended)
        compressed = artifacts.dump_payload(payload)
        uncompressed = artifacts.dump_payload(payload, compress=0)

        # compress=3 cuts realistic HGB payloads by ~50%+ while preserving exact predictions.
        assert len(compressed) < 0.65 * len(uncompressed)

        loaded_comp = artifacts.load_payload(
            compressed, expected_sha256=artifacts.compute_sha256(compressed)
        )
        loaded_legacy = artifacts.load_payload(
            uncompressed, expected_sha256=artifacts.compute_sha256(uncompressed)
        )
        np.testing.assert_allclose(
            loaded_comp["pipeline"].predict(X[:10]), blended.predict(X[:10]), rtol=1e-6
        )
        np.testing.assert_allclose(
            loaded_legacy["pipeline"].predict(X[:10]), blended.predict(X[:10]), rtol=1e-6
        )


class TestFeatureSchemaHash:
    def test_hash_is_deterministic_and_sensitive_to_changes(self):
        h1 = artifacts.feature_schema_hash(["temperature", "humidity"])
        h2 = artifacts.feature_schema_hash(["temperature", "humidity"])
        h3 = artifacts.feature_schema_hash(["humidity", "temperature"])
        h4 = artifacts.feature_schema_hash(["temperature", "pressure"])

        assert len(h1) == 16
        assert h1 == h2
        assert h1 != h3
        assert h1 != h4


class TestGridFSStore:
    def test_put_and_get_artifact_with_digest_verification(self):
        fs = _FakeGridFS()
        payload = _sample_payload()

        info = artifacts.put_artifact(
            fs, "file-1", "temp_prediction_1h_Ridge", "20261217_020000", payload
        )

        assert (
            fs.filenames["file-1"] == f"temp_prediction_1h_Ridge_20261217_020000{ARTIFACT_SUFFIX}"
        )
        assert info["artifact_bytes"] == len(fs.files["file-1"])
        assert len(info["artifact_sha256"]) == 64

        recovered = artifacts.get_payload(fs, "file-1", expected_sha256=info["artifact_sha256"])
        assert recovered["kind"] == "temperature"

        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            artifacts.get_payload(fs, "file-1", expected_sha256="0" * 64)

    def test_put_artifact_cleans_up_partial_upload_on_error(self):
        fs = _FakeGridFS()

        def fail_put(handle, *, _id, filename):
            raise RuntimeError("socket dropped mid-upload")

        fs.put = fail_put

        with pytest.raises(RuntimeError, match="socket dropped"):
            artifacts.put_artifact(fs, "file-2", "m", "v1", _sample_payload())

        assert fs.deleted == ["file-2"]

    def test_put_artifact_is_idempotent_when_file_already_exists_on_retry(self):
        fs = _FakeGridFS()
        payload = _sample_payload()
        expected = artifacts.put_artifact(fs, "file-3", "m", "v1", payload)

        def duplicate_put(handle, *, _id, filename):
            raise RuntimeError("E11000 duplicate key error")

        fs.put = duplicate_put
        retry_info = artifacts.put_artifact(fs, "file-3", "m", "v1", payload)

        assert retry_info == expected
        assert fs.deleted == []
