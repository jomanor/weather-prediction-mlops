"""GridFS artifact store for the pandas pipeline.

The artifact is one joblib payload, not a zipped Spark ``PipelineModel``
directory (Batch E). The payload is the contract between ``train.py`` and
``inference.py``::

    {
        "format": "joblib-v1",        # settings.ARTIFACT_FORMAT
        "kind": "temperature"|"rain",
        "horizon": 1|3|6|12|24,
        "features": ["temperature", ...],   # column order the estimator expects
        "pipeline": <sklearn Pipeline>,     # imputer -> scaler -> estimator
        "target_mode": "residual"|"absolute",  # optional; legacy defaults to "absolute"
        "baseline_feature": "temperature",     # present when target_mode == "residual"
        "quantile_models": {...},              # optional CQR bundle for heteroscedastic bounds
    }

Everything else about a model (metrics, interval, calibration, lineage) lives
in the ``model_registry`` document, which is the metadata authority
(``docs/model-lifecycle.md``).
"""

from __future__ import annotations

import hashlib
import hmac
import io
from collections.abc import Iterable

import joblib

from pipeline.settings import ARTIFACT_COMPRESS, ARTIFACT_FORMAT, ARTIFACT_SUFFIX


def compute_sha256(data: bytes) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of *data*."""
    return hashlib.sha256(data).hexdigest()


def feature_schema_hash(features: Iterable[str]) -> str:
    """Deterministic 16-hex-char digest of the feature list order and names."""
    canonical = "\n".join(str(name) for name in features).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:16]


def dump_payload(payload: dict, *, compress: int = ARTIFACT_COMPRESS) -> bytes:
    """Serialise an artifact payload to compressed joblib bytes.

    Uses ``compress=3`` by default (zlib level 3: ~55% smaller GridFS chunks
    with <10 ms load overhead). ``load_payload`` transparently reads both
    compressed and legacy uncompressed ``compress=0`` artifacts.
    """
    if payload.get("format") != ARTIFACT_FORMAT:
        raise ValueError(f"artifact format must be {ARTIFACT_FORMAT!r}")
    buffer = io.BytesIO()
    joblib.dump(payload, buffer, compress=compress)
    return buffer.getvalue()


def load_payload(data: bytes, *, expected_sha256: str | None = None) -> dict:
    """Deserialise joblib bytes after optional SHA-256 integrity verification.

    When ``expected_sha256`` is provided, the digest is checked with a
    constant-time comparison *before* ``joblib.load`` runs so corrupted or
    tampered bytes are never unpickled.
    """
    if expected_sha256 is not None:
        actual = compute_sha256(data)
        if not hmac.compare_digest(actual, str(expected_sha256).lower()):
            raise ValueError(
                f"artifact SHA-256 mismatch (expected {expected_sha256}, got {actual})"
            )
    payload = joblib.load(io.BytesIO(data))
    if not isinstance(payload, dict) or payload.get("format") != ARTIFACT_FORMAT:
        raise ValueError(f"unsupported model artifact (expected {ARTIFACT_FORMAT!r})")
    return payload


def artifact_filename(model_name: str, version: str) -> str:
    """GridFS filename: ``{model_name}_{version}.joblib``.

    ``scripts/prune_models.py`` groups files into families by stripping the
    trailing ``_YYYYmmdd_HHMMSS``, so the version must stay a filename suffix --
    it is deliberately not part of the registry ``model_name``.
    """
    return f"{model_name}_{version}{ARTIFACT_SUFFIX}"


def put_artifact(fs, file_id, model_name: str, version: str, payload: dict) -> dict:
    """Upload one payload under a pre-generated ``file_id`` and return its digest info.

    Retry-safe by construction: a duplicate ``_id`` whose file already exists is
    treated as success (the files document is written last, so it means an
    earlier attempt completed before its ack was lost). A partially written
    upload is removed so a retry cannot leave an orphan.
    """
    data = dump_payload(payload)
    info = {
        "artifact_sha256": compute_sha256(data),
        "artifact_bytes": len(data),
    }
    try:
        fs.put(io.BytesIO(data), _id=file_id, filename=artifact_filename(model_name, version))
    except Exception as error:  # noqa: BLE001 - re-raised after cleanup
        try:
            if fs.exists(file_id):
                return info
        except Exception:
            pass
        try:
            fs.delete(file_id)
        except Exception:
            pass
        raise error
    return info


def get_payload(fs, file_id, *, expected_sha256: str | None = None) -> dict:
    """Download, optionally verify SHA-256, and deserialise a GridFS artifact."""
    return load_payload(fs.get(file_id).read(), expected_sha256=expected_sha256)
