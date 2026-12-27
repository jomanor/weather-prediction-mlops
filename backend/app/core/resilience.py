"""Lightweight dependency-free circuit breaker and Retry-After parser for upstream APIs."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Literal

CircuitState = Literal["closed", "open", "half_open"]

MIN_RETRY_AFTER_SECONDS = 1.0
MAX_RETRY_AFTER_SECONDS = 3600.0


def parse_retry_after(
    headers: Mapping[str, str], *, default_seconds: float | None = None
) -> float | None:
    """Extract a bounded cooldown in seconds from OpenSky/RFC 9110 retry headers.

    Checks ``X-Rate-Limit-Retry-After-Seconds`` first (OpenSky's documented
    header on HTTP 429), then standard ``Retry-After`` (either numeric seconds
    or an HTTP-date). Returns ``default_seconds`` when neither header is usable.
    """
    raw = headers.get("x-rate-limit-retry-after-seconds") or headers.get("retry-after")
    if raw is None:
        return default_seconds
    text = raw.strip()
    if not text:
        return default_seconds
    try:
        seconds = float(text)
    except ValueError:
        try:
            target = parsedate_to_datetime(text)
            if target.tzinfo is None:
                target = target.replace(tzinfo=timezone.utc)
            seconds = (target - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError):
            return default_seconds
    if not math.isfinite(seconds):
        return default_seconds
    return min(MAX_RETRY_AFTER_SECONDS, max(MIN_RETRY_AFTER_SECONDS, seconds))


class CircuitBreaker:
    """Minimal closed -> open -> half-open circuit breaker for single-worker asyncio.

    Opens after ``failure_threshold`` consecutive transient failures or
    immediately via :meth:`trip_cooldown` (for example on an upstream HTTP 429
    carrying ``Retry-After``). After the cooldown elapses, one half-open probe
    is permitted; success closes the circuit and failure re-opens it.
    """

    def __init__(
        self,
        *,
        failure_threshold: int = 3,
        cooldown_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._failure_threshold = max(1, failure_threshold)
        self._cooldown_seconds = max(1.0, cooldown_seconds)
        self._clock = clock
        self._consecutive_failures = 0
        self._opened_until: float | None = None
        self._half_open_in_flight = False

    def state(self) -> CircuitState:
        if self._opened_until is None:
            return "closed"
        if self._clock() < self._opened_until:
            return "open"
        return "half_open"

    def retry_after_seconds(self) -> float:
        if self._opened_until is None:
            return 0.0
        remaining = self._opened_until - self._clock()
        return round(remaining, 1) if remaining > 0 else 0.0

    def allow_request(self) -> bool:
        current = self.state()
        if current == "closed":
            return True
        if current == "open":
            return False
        if self._half_open_in_flight:
            return False
        self._half_open_in_flight = True
        return True

    def release_half_open(self) -> None:
        """Clear an in-flight half-open probe slot without changing open/closed state.

        Safe to call from a ``finally:`` block so non-transient errors or task
        cancellations can never permanently wedge the breaker in half-open.
        """
        self._half_open_in_flight = False

    def record_success(self) -> None:
        self._consecutive_failures = 0
        self._opened_until = None
        self._half_open_in_flight = False

    def record_failure(self, *, cooldown_seconds: float | None = None) -> None:
        self._half_open_in_flight = False
        self._consecutive_failures += 1
        if self._consecutive_failures >= self._failure_threshold or self._opened_until is not None:
            delay = (
                self._cooldown_seconds if cooldown_seconds is None else max(1.0, cooldown_seconds)
            )
            self._opened_until = self._clock() + delay

    def trip_cooldown(self, cooldown_seconds: float) -> None:
        """Open the circuit immediately for ``cooldown_seconds`` (e.g. HTTP 429)."""
        self._half_open_in_flight = False
        self._consecutive_failures += 1
        self._opened_until = self._clock() + max(MIN_RETRY_AFTER_SECONDS, cooldown_seconds)

    def reset(self) -> None:
        self.record_success()

    def status(self) -> dict[str, Any]:
        return {
            "state": self.state(),
            "consecutive_failures": self._consecutive_failures,
            "retry_after_seconds": self.retry_after_seconds(),
        }
