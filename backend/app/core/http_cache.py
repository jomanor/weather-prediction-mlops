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

#: Shared GZip middleware settings (used by ``app.main``). ``compresslevel=5``
#: cuts CPU cost ~4-6x vs level 9 on Render's 0.1 vCPU for <2% size difference.
GZIP_MINIMUM_SIZE = 500
GZIP_COMPRESS_LEVEL = 5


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


def etag_from_bytes(body: bytes) -> str:
    """Strong ETag derived from pre-serialized payload bytes."""
    digest = hashlib.sha256(body).hexdigest()[:ETAG_HEX_LENGTH]
    return f'"{digest}"'


def etag_for(payload: Any) -> str:
    """Strong ETag derived from the serialized payload bytes."""
    return etag_from_bytes(serialize_payload(payload))


def cache_control_header(max_age: int, *, stale_while_revalidate: bool = False) -> str:
    if stale_while_revalidate:
        return f"public, max-age={max_age}, stale-while-revalidate={max_age}"
    return f"public, max-age={max_age}, must-revalidate"


def if_none_match(request: Request, etag: str) -> bool:
    """RFC 7232 §3.2 weak comparison against any validator in the header.

    Handles ``*``, a comma-separated list, weak tags (``W/"..."``), and
    proxy-appended gzip suffixes (``"<hex>-gzip"`` / ``W/"<hex>-gzip"``)
    that caching proxies or CDNs may emit for the compressed representation.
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
        if candidate.startswith('"') and candidate.endswith('-gzip"'):
            if f'{candidate[:-6]}"' == etag:
                return True
    return False


def conditional_bytes(
    request: Request,
    body: bytes,
    etag: str,
    *,
    max_age: int = 0,
    stale_while_revalidate: bool = False,
    extra_headers: dict[str, str] | None = None,
) -> Response:
    """Build a 304 or 200 JSON response from pre-serialized bytes and ETag.

    Emits ``Vary: Accept-Encoding`` on ``304`` responses (RFC 9110 §15.4.5) and
    on ``200`` responses below :data:`GZIP_MINIMUM_SIZE`. Larger ``200``
    responses receive ``Vary: Accept-Encoding`` from Starlette's
    ``GZipMiddleware``, avoiding duplicate ``Vary`` tokens.
    """
    headers = {
        "ETag": etag,
        "Cache-Control": cache_control_header(
            max_age, stale_while_revalidate=stale_while_revalidate
        ),
    }
    if extra_headers:
        headers.update(extra_headers)
    if if_none_match(request, etag):
        headers.setdefault("Vary", "Accept-Encoding")
        return Response(status_code=304, headers=headers)
    if len(body) < GZIP_MINIMUM_SIZE:
        headers.setdefault("Vary", "Accept-Encoding")
    return Response(content=body, media_type="application/json", headers=headers)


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
    etag = etag_from_bytes(body)
    return conditional_bytes(
        request,
        body,
        etag,
        max_age=max_age,
        stale_while_revalidate=stale_while_revalidate,
    )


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

        # Pass a shallow copy with method="GET" instead of mutating ``scope`` in
        # place: Uvicorn inspects the outer scope's method during ``send()`` and
        # raises ``Response content shorter than Content-Length`` if it sees GET
        # with an empty body. ``state`` is shared by reference, and ``route`` is
        # copied back before headers go out and in ``finally:`` so outer
        # middleware (metrics, legacy deprecation headers) still sees the matched
        # route template.
        inner_scope: Scope = {**scope, "method": "GET"}

        async def send_without_body(message: Message) -> None:
            if message.get("type") == "http.response.start" and "route" in inner_scope:
                scope["route"] = inner_scope["route"]
            if message.get("type") == "http.response.body":
                if message.get("more_body"):
                    return
                message = {**message, "body": b""}
            await send(message)

        try:
            await self.app(inner_scope, receive, send_without_body)
        finally:
            if "route" in inner_scope:
                scope["route"] = inner_scope["route"]
