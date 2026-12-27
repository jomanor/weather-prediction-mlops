"""Coercion helpers shared by the repository mappers.

MongoDB documents come from three writers (the ingest script, backfill script,
pipeline stages) and are not fully consistent: numbers may be strings, timestamps
may be naive or aware, optional keys may be missing or empty. These helpers
turn any of those into the strict types the API contract promises.
"""

import math
from datetime import datetime, timezone
from typing import Any


def as_utc(value: Any) -> datetime | None:
    """Return *value* as a timezone-aware UTC datetime, or None."""
    if not isinstance(value, datetime):
        return None
    if value.tzinfo is None:
        # Mongo stores naive datetimes as UTC; treat them as such.
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def to_float(value: Any) -> float | None:
    """Best-effort finite float; None for missing, blank, non-numeric, NaN, or Inf."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        parsed = float(value)
        return parsed if math.isfinite(parsed) else None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            parsed = float(text)
        except ValueError:
            return None
        return parsed if math.isfinite(parsed) else None
    return None


def to_int(value: Any) -> int | None:
    number = to_float(value)
    return None if number is None else int(number)


def sanitize_json_value(value: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with None for JSON safety."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize_json_value(item) for item in value]
    if isinstance(value, tuple):
        return [sanitize_json_value(item) for item in value]
    if isinstance(value, datetime):
        utc = as_utc(value)
        return utc.isoformat().replace("+00:00", "Z") if utc is not None else None
    return value


def first_not_none(*values: Any) -> Any:
    """First value that is neither None nor an empty string."""
    for value in values:
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        return value
    return None
