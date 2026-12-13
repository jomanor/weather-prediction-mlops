"""One retry policy for every Open-Meteo caller.

Used by ``ingest_weather.py`` and ``backfill_historical_data.py``.

A stalled provider used to cost a whole data cycle: on 2026-11-13 all 14 stations
timed out at 30 s and the pipeline run died, and on 2026-12-12 seven archive
requests timed out at 60 s each, adding **7 minutes** to ``job=all`` before the
``--best-effort`` flag swallowed the failures. One extra attempt absorbs a
single transient stall; a provider that is really down still fails, on the
second attempt, and the caller reports it exactly as before.

Only *transport* stalls are retried. HTTP status errors and unparseable payloads
are deterministic and must surface on the first attempt (the Batch-A rule: a
writer tells the truth).
"""

from __future__ import annotations

import time

import requests

#: Two attempts total: recovery from one stall, bounded cost when the API is out.
MAX_ATTEMPTS = 2
#: Per-attempt timeout. The pipeline only asks for current conditions or a couple
#: of days of hourly history (a few kB); a request that needs longer is stalled.
#: Short on purpose: with `MAX_ATTEMPTS=2` a stalled call now costs 40 s, and the
#: backfill fetches five at a time, so a mass stall costs seconds of wall clock.
REQUEST_TIMEOUT_S = 20
#: An archive chunk can legitimately be slower (months of hourly data).
HISTORICAL_TIMEOUT_S = 30
RETRY_BACKOFF_S = 2.0

RETRYABLE_ERRORS = (requests.Timeout, requests.ConnectionError)

#: Indirection so tests record backoffs instead of sleeping.
_sleep = time.sleep


def get_with_retry(
    get,
    url: str,
    params: dict | None = None,
    *,
    timeout: float = REQUEST_TIMEOUT_S,
    attempts: int = MAX_ATTEMPTS,
    backoff: float = RETRY_BACKOFF_S,
):
    """Call ``get(url, params=..., timeout=...)``, retrying transport stalls.

    ``get`` is ``requests.get`` or a session's bound ``get``. The last attempt
    re-raises the original exception so the caller keeps its existing
    per-request failure line. Any non-transport exception propagates at once.
    """
    if attempts < 1:
        raise ValueError("attempts must be >= 1")
    remaining = attempts
    while True:
        try:
            return get(url, params=params, timeout=timeout)
        except RETRYABLE_ERRORS:
            remaining -= 1
            if remaining <= 0:
                raise
            _sleep(backoff)
