"""Payload-stable JSON responses with a strong ETag and ``If-None-Match`` 304.

Routes that already hold a cached payload (the in-process :mod:`app.core.cache`
TTL cache) use :func:`conditional_json` to serialise it exactly once and reuse
those bytes for both the validator and the response body. The same snapshot
therefore produces identical bytes on every call, which is what makes the
``sha256`` ETag stable across requests.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from fastapi import Request, Response
from pydantic import BaseModel

#: ETag hex length. A 128-bit prefix of the SHA-256 keeps the header short while
#: staying collision-free for this payload scale.
ETAG_HEX_LENGTH = 32


def serialize_payload(payload: Any) -> bytes:
    """Deterministic compact JSON bytes for a pydantic model, list or dict.

    Pydantic's model serializer is already deterministic (field order comes from
    the model definition), and ``sort_keys`` gives plain dicts the same property.
    Compact separators and ``ensure_ascii=False`` match FastAPI's ``JSONResponse``
    settings, so the body a client sees is the one that was hashed.
    """
    if isinstance(payload, BaseModel):
        return payload.model_dump_json().encode("utf-8")
    if isinstance(payload, (list, tuple)):
        return b"[" + b",".join(serialize_payload(item) for item in payload) + b"]"
    return json.dumps(
        payload,
        default=str,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def etag_for(payload: Any) -> str:
    """Strong ETag derived from the serialized payload bytes."""
    digest = hashlib.sha256(serialize_payload(payload)).hexdigest()[:ETAG_HEX_LENGTH]
    return f'"{digest}"'


def if_none_match(request: Request, etag: str) -> bool:
    """RFC 7232 §3.2 weak comparison against any validator in the header.

    Handles ``*``, a comma-separated list, and weak tags (``W/"..."``), which a
    caching proxy or browser may send for the same representation.
    """
    value = request.headers.get("if-none-match")
    if not value:
        return False
    for candidate in value.split(","):
        candidate = candidate.strip()
        if candidate == "*":
            return True
        if candidate.startswith("W/"):
            candidate = candidate[2:].strip()
        if candidate == etag:
            return True
    return False


def conditional_json(request: Request, payload: Any, *, max_age: int = 0) -> Response:
    """Return ``304`` when the request's validator matches, else a ``200`` body.

    The body is serialised once, before the ETag comparison, so a 200 and a 304
    are derived from the same bytes. The response is built by hand instead of
    letting FastAPI re-encode the value: that keeps the hashed bytes and the sent
    bytes identical and avoids a second serialisation on every request.
    """
    body = serialize_payload(payload)
    etag = f'"{hashlib.sha256(body).hexdigest()[:ETAG_HEX_LENGTH]}"'
    headers = {
        "ETag": etag,
        "Cache-Control": f"public, max-age={max_age}, must-revalidate",
    }
    if if_none_match(request, etag):
        return Response(status_code=304, headers=headers)
    return Response(content=body, media_type="application/json", headers=headers)
