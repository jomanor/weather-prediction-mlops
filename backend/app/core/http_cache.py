"""HTTP caching helpers: payload-stable JSON with a strong ETag, 304, and HEAD.

``HeadToGet`` exists because FastAPI's ``@router.get`` does not register HEAD,
so ``curl -I /api/models`` answered 405 and a cache probing the validator could
not see the ETag at all.

Routes that already hold a cached payload (the in-process :mod:`app.core.cache`
TTL cache) use :func:`conditional_json` to serialise it exactly once and reuse
those bytes for both the validator and the response body. The same snapshot
therefore produces identical bytes on every call, which is what makes the
``sha256`` ETag stable across requests.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import Request, Response
from pydantic import BaseModel

Message = dict[str, object]
Send = Callable[[Message], Awaitable[None]]
Scope = dict[str, object]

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


def conditional_json(
    request: Request,
    payload: Any,
    *,
    max_age: int = 0,
    stale_while_revalidate: bool = False,
) -> Response:
    """Return ``304`` when the request's validator matches, else a ``200`` body.

    The body is serialised once, before the ETag comparison, so a 200 and a 304
    are derived from the same bytes. The response is built by hand instead of
    letting FastAPI re-encode the value: that keeps the hashed bytes and the sent
    bytes identical and avoids a second serialisation on every request.

    ``stale_while_revalidate`` preserves the directive the TTL-cache routes used
    to emit through :func:`app.core.cache.cache_headers`; without it the
    validator is revalidated ``must-revalidate``.
    """
    body = serialize_payload(payload)
    etag = f'"{hashlib.sha256(body).hexdigest()[:ETAG_HEX_LENGTH]}"'
    cache_control = (
        f"public, max-age={max_age}, stale-while-revalidate={max_age}"
        if stale_while_revalidate
        else f"public, max-age={max_age}, must-revalidate"
    )
    headers = {"ETag": etag, "Cache-Control": cache_control}
    if if_none_match(request, etag):
        return Response(status_code=304, headers=headers)
    return Response(content=body, media_type="application/json", headers=headers)


class HeadToGet:
    """Answer ``HEAD`` from the GET handler, as RFC 9110 §9.3.2 expects.

    The method is rewritten before routing and the body dropped on the way out;
    status, ``Content-Length`` and every other header (ETag, Cache-Control) come
    from the real response, so a monitor or cache sees what a GET would return.
    """

    def __init__(self, app: Callable[..., Awaitable[None]]) -> None:
        self.app = app

    async def __call__(
        self,
        scope: Scope,
        receive: Callable[..., Awaitable[object]],
        send: Send,
    ) -> None:
        if scope.get("type") != "http" or scope.get("method") != "HEAD":
            await self.app(scope, receive, send)
            return

        async def send_without_body(message: Message) -> None:
            if message.get("type") == "http.response.body":
                if message.get("more_body"):
                    return
                message = {**message, "body": b""}
            await send(message)

        # Mutate the one scope instead of copying it: the router records its
        # route template on the scope, and an outer middleware reads it to label
        # the request in the metrics ("HEAD /api/models", not "<unmatched>").
        original = scope["method"]
        scope["method"] = "GET"
        try:
            await self.app(scope, receive, send_without_body)
        finally:
            scope["method"] = original
