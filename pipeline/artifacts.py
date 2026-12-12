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
    }

Everything else about a model (metrics, interval, lineage) lives in the
``model_registry`` document, which is the metadata authority
(``docs/model-lifecycle.md``).
"""

from __future__ import annotations

import io

import joblib

from pipeline.settings import ARTIFACT_FORMAT, ARTIFACT_SUFFIX


def dump_payload(payload: dict) -> bytes:
    """Serialise an artifact payload to joblib bytes."""
    if payload.get("format") != ARTIFACT_FORMAT:
        raise ValueError(f"artifact format must be {ARTIFACT_FORMAT!r}")
    buffer = io.BytesIO()
    joblib.dump(payload, buffer)
    return buffer.getvalue()


def load_payload(data: bytes) -> dict:
    """Deserialise joblib bytes and check the format marker."""
    payload = joblib.load(io.BytesIO(data))
    if not isinstance(payload, dict) or payload.get("format") != ARTIFACT_FORMAT:
        raise ValueError(f"unsupported model artifact (expected {ARTIFACT_FORMAT!r})")
    return payload


def artifact_filename(model_name: str, version: str) -> str:
    """GridFS filename: ``{model_name}_{version}.joblib``.

    ``scripts/prune_models.py`` groups files into families by stripping the
    trailing ``_YYYYmmdd_HHMMSS``, so the version must stay a filename suffix —
    it is deliberately not part of the registry ``model_name``.
    """
    return f"{model_name}_{version}{ARTIFACT_SUFFIX}"


def put_artifact(fs, file_id, model_name: str, version: str, payload: dict) -> None:
    """Upload one payload under a pre-generated ``file_id``.

    Retry-safe by construction: a duplicate ``_id`` whose file already exists is
    treated as success (the files document is written last, so it means an
    earlier attempt completed before its ack was lost). A partially written
    upload is removed so a retry cannot leave an orphan.
    """
    data = dump_payload(payload)
    try:
        fs.put(io.BytesIO(data), _id=file_id, filename=artifact_filename(model_name, version))
    except Exception as error:  # noqa: BLE001 - re-raised after cleanup
        try:
            if fs.exists(file_id):
                return
        except Exception:
            pass
        try:
            fs.delete(file_id)
        except Exception:
            pass
        raise error


def get_payload(fs, file_id) -> dict:
    """Download and deserialise the artifact referenced by a registry document."""
    return load_payload(fs.get(file_id).read())
