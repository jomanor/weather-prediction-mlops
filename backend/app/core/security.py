"""Security headers and CORS-preserving unhandled-exception ASGI middlewares."""

from __future__ import annotations

import logging

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.errors import INTERNAL_ERROR_MESSAGE, STATUS_CODES, error_response
from app.core.logging import new_request_id

logger = logging.getLogger(__name__)

#: Response security headers attached to every HTTP response served directly by
#: FastAPI (including direct Render requests that bypass Netlify's edge rules).
SECURITY_HEADERS: tuple[tuple[str, str], ...] = (
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    ("Referrer-Policy", "strict-origin-when-cross-origin"),
    ("Permissions-Policy", "geolocation=(), camera=(), microphone=()"),
)


class SecurityHeadersMiddleware:
    """Plain ASGI middleware adding defensive HTTP security headers."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_security_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in SECURITY_HEADERS:
                    if name not in headers:
                        headers[name] = value
            await send(message)

        await self.app(scope, receive, send_with_security_headers)


class UnhandledExceptionMiddleware:
    """Catch unhandled exceptions INSIDE ``CORSMiddleware``.

    Starlette's built-in ``ServerErrorMiddleware`` sits *outside*
    ``CORSMiddleware``, so any unhandled 500 loses its
    ``Access-Control-Allow-Origin`` header and browsers block cross-origin
    clients from reading the error envelope or ``X-Request-Id``. Placing this
    middleware inside ``CORSMiddleware`` guarantees 500 responses still carry
    CORS headers, security headers, and the canonical error envelope.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        response_started = False

        async def tracked_send(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, receive, tracked_send)
        except Exception:  # noqa: BLE001 - intentional inner 500 boundary
            state = scope.get("state")
            raw_id = state.get("request_id") if isinstance(state, dict) else None
            request_id = raw_id if isinstance(raw_id, str) and raw_id else new_request_id()
            logger.exception("Unhandled exception [request_id=%s]", request_id)
            if response_started:
                raise
            response = error_response(
                500,
                STATUS_CODES[500],
                INTERNAL_ERROR_MESSAGE,
                request_id,
            )
            await response(scope, receive, send)
