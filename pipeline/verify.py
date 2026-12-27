"""verify.py
============
Score served predictions against what actually happened
(``python -m pipeline.verify``).

``weather_predictions`` records what inference *said*; until now nothing read
it back once the target hour arrived, so model quality in production was
unknowable. This stage closes that loop:

- every prediction whose target timestamp (``source_timestamp`` + horizon) is
  already in the past is joined to the observation at that hour in
  ``raw_weather``;
- one row per prediction goes into ``prediction_errors``, keyed on the same
  stable ``{city}_{epoch(source_timestamp)}_{horizon}h`` id the prediction
  carries, so a re-run replaces instead of appending;
- a prediction whose observation is not in ``raw_weather`` is counted and
  skipped — never imputed;
- a prediction whose target is still in the future is left untouched;
- ``aggregate_errors`` (also importable from other stages/scripts) reports a
  rolling 7-day and 30-day MAE per horizon, the persistence baseline on the
  same rows, and interval coverage.

``--dry-run`` scores and reports without writing ``prediction_errors``.

Windows are anchored to the newest verified target (or ``now`` when that is
older) rather than blindly to wall-clock: a backfilled history stays
measurable, and a stale pipeline still reports the last 7 days it has.
"""

from __future__ import annotations

import argparse
import bisect
import logging
import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone

from pymongo import MongoClient, UpdateOne

from pipeline.mongo_retry import run_with_mongo_retries
from pipeline.settings import (
    DB_NAME,
    PREDICTION_ERRORS_COLLECTION,
    PREDICTIONS_COLLECTION,
    RAW_COLLECTION,
    mongo_uri,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

#: Rows per bulk upsert (one round trip instead of one per row).
ERROR_WRITE_BATCH = 500

#: Aligned with the 14-day ``weather_predictions`` TTL (+1d buffer) so hourly
#: verification scans only active predictions (~12x less Atlas I/O than 190d).
VERIFY_LOOKBACK_DAYS = 15

#: Rolling windows reported per horizon, in days.
ROLLING_WINDOWS_DAYS = (7, 30)

#: Maximum wall-clock offset (minutes) allowed when joining a prediction's
#: target timestamp to the nearest live observation (handles :15/:30/:45 live rows).
VERIFY_MATCH_TOLERANCE_MINUTES = 15

#: Legacy ``--recent`` forecast-API top-ups were tagged ``historical_backfill``
#: before distinct provenance tags were introduced. Because ERA5 Archive has a
#: ~5-day publication lag, any row fetched within 72h of its observation instant
#: came from the recent forecast API rather than ERA5 reanalysis.
RECENT_FILL_MAX_LAG_HOURS = 72

#: Probability threshold for binary rain hit-rate verification.
RAIN_VERIFY_THRESHOLD = 0.5

#: Epsilon clipping floor for rain log-loss computation.
LOG_LOSS_EPS = 1e-6

#: Only the fields scoring needs; repeated model strings stay in ``weather_predictions``.
PREDICTION_PROJECTION = {
    "city": 1,
    "source_timestamp": 1,
    "predicted_temperature": 1,
    "predicted_rain": 1,
    "horizon_hours": 1,
    "temp_lower": 1,
    "temp_upper": 1,
    "interval_level": 1,
}

OBSERVATION_PROJECTION = {
    "city": 1,
    "timestamp": 1,
    "fetched_at": 1,
    "source": 1,
    "temperature": 1,
    "rain": 1,
    "precipitation": 1,
    "payload.current.temperature_2m": 1,
    "payload.current.rain": 1,
    "payload.current.precipitation": 1,
}

#: Fields ``aggregate_errors`` reads back; the rest of each doc stays on disk.
ERROR_PROJECTION = {
    "city": 1,
    "horizon_hours": 1,
    "target_timestamp": 1,
    "error": 1,
    "persistence_error": 1,
    "lower": 1,
    "upper": 1,
    "covered": 1,
    "observed_will_rain": 1,
    "predicted_rain_prob": 1,
    "brier_error": 1,
    "log_loss_error": 1,
    "rain_hit": 1,
}


# ---------------------------------------------------------------------------
# Value helpers
# ---------------------------------------------------------------------------


def utc_datetime(value) -> datetime | None:
    """UTC-aware ``datetime`` for a BSON/pandas/epoch value; None stays None.

    BSON datetimes come back naive and holding UTC wall-clock values, so a
    naive value is *defined* to be UTC. That keeps the epoch key independent of
    the process ``TZ``.
    """
    if value is None:
        return None
    if isinstance(value, (int, float)):
        if value != value:  # NaN
            return None
        return datetime.fromtimestamp(int(value), tz=timezone.utc)
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    timestamp = getattr(value, "to_pydatetime", None)
    if callable(timestamp):
        return utc_datetime(timestamp())
    return None


def utc_epoch_seconds(value) -> int | None:
    """Epoch seconds of *value*, pinned to UTC; None when it is not a time."""
    timestamp = utc_datetime(value)
    return None if timestamp is None else int(timestamp.timestamp())


def as_float(value) -> float | None:
    """Finite float for *value*; NaN, infinities and non-numbers become None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def error_id(city: str, source_epoch: int, horizon: int) -> str:
    """Stable ``prediction_errors`` ``_id`` — same key as the prediction row."""
    return f"{city}_{int(source_epoch)}_{int(horizon)}h"


# Provenance values denoting ERA5 reanalysis backfill rows. Distinct live and
# recent-fill tags (e.g. "live", "open_meteo_recent", "recent_backfill",
# "recent_fill", "ingest") are deliberately NOT in this set so they remain
# verifiable observations.
BACKFILL_SOURCES = frozenset({"historical_backfill", "backfill", "era5", "era5_archive"})


def observation_temperature(document: dict) -> float | None:
    """Observed temperature from either ``raw_weather`` document shape."""
    current = (document.get("payload") or {}).get("current") or {}
    temperature = as_float(current.get("temperature_2m"))
    if temperature is None:
        temperature = as_float(document.get("temperature"))
    return temperature


def observation_rain(document: dict) -> float | None:
    """Observed rain (mm) from ``raw_weather``, falling back to precipitation."""
    current = (document.get("payload") or {}).get("current") or {}
    for value in (
        current.get("rain"),
        document.get("rain"),
        current.get("precipitation"),
        document.get("precipitation"),
    ):
        parsed = as_float(value)
        if parsed is not None:
            return parsed
    return None


def _is_recent_fill_row(document: dict, source: str) -> bool:
    """True when a legacy ``historical_backfill`` doc came from ``--recent``."""
    if source != "historical_backfill":
        return False
    ts = utc_datetime(document.get("timestamp"))
    fetched = utc_datetime(document.get("fetched_at"))
    if ts is None or fetched is None:
        return False
    lag = fetched - ts
    return timedelta(0) <= lag <= timedelta(hours=RECENT_FILL_MAX_LAG_HOURS)


def is_reanalysis_observation(observation: dict) -> bool:
    """True when an indexed observation represents excluded ERA5 reanalysis."""
    if observation.get("is_recent_fill"):
        return False
    return observation.get("source") in BACKFILL_SOURCES


def build_observation_index(documents) -> dict[tuple[str, int], dict]:
    """``(city, epoch_seconds) -> {temperature, rain, source, is_recent_fill}``.

    ``source`` records provenance so ERA5 reanalysis rows can be excluded while
    live rows, distinct recent-ingest tags, and legacy ``--recent`` rows stay
    verifiable. When duplicates share ``(city, epoch)``, verifiable live rows
    take precedence over reanalysis rows.
    """
    index: dict[tuple[str, int], dict] = {}
    for document in documents:
        city = document.get("city")
        epoch = utc_epoch_seconds(document.get("timestamp"))
        temperature = observation_temperature(document)
        if city is None or epoch is None or temperature is None:
            continue
        raw_source = document.get("source") or "live"
        recent_fill = _is_recent_fill_row(document, raw_source)
        entry = {
            "temperature": temperature,
            "rain": observation_rain(document),
            "source": "recent_fill" if recent_fill else raw_source,
            "is_recent_fill": recent_fill,
        }
        key = (city, epoch)
        existing = index.get(key)
        if existing is not None:
            # Never let a reanalysis row overwrite a verifiable observation.
            if not is_reanalysis_observation(existing) and is_reanalysis_observation(entry):
                continue
        index[key] = entry
    return index


def _group_observations_by_city(
    observations: dict[tuple[str, int], dict],
) -> dict[str, tuple[list[int], list[dict]]]:
    """Pre-index observations by city as sorted ``(epochs, entries)`` for O(log N) lookup."""
    grouped: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for (city, epoch), entry in observations.items():
        grouped[city].append((int(epoch), entry))
    result: dict[str, tuple[list[int], list[dict]]] = {}
    for city, items in grouped.items():
        items.sort(key=lambda pair: pair[0])
        result[city] = ([pair[0] for pair in items], [pair[1] for pair in items])
    return result


def _match_observation(
    city_timeline: tuple[list[int], list[dict]] | None,
    target_epoch: int,
    max_offset_seconds: int,
) -> tuple[dict | None, int | None]:
    """Find the closest observation within ``+/- max_offset_seconds`` of ``target_epoch``.

    Prefers verifiable (non-reanalysis) observations over reanalysis rows when
    both fall inside the tolerance window; among verifiable rows prefers the
    smallest absolute offset (breaking ties in favor of ``source == "live"``).
    """
    if city_timeline is None:
        return None, None
    epochs, entries = city_timeline
    if not epochs:
        return None, None

    lo_idx = bisect.bisect_left(epochs, target_epoch - max_offset_seconds)
    hi_idx = bisect.bisect_right(epochs, target_epoch + max_offset_seconds)
    if lo_idx >= hi_idx:
        return None, None

    verifiable: list[tuple[int, int, int, dict]] = []
    reanalysis: list[tuple[int, int, dict]] = []
    for idx in range(lo_idx, hi_idx):
        obs_epoch = epochs[idx]
        entry = entries[idx]
        abs_offset = abs(obs_epoch - target_epoch)
        if is_reanalysis_observation(entry):
            reanalysis.append((abs_offset, obs_epoch, entry))
        else:
            live_rank = 0 if entry.get("source") == "live" else 1
            verifiable.append((abs_offset, live_rank, obs_epoch, entry))

    if verifiable:
        verifiable.sort(key=lambda item: (item[0], item[1], item[2]))
        abs_offset, _, _, best = verifiable[0]
        return best, abs_offset

    reanalysis.sort(key=lambda item: (item[0], item[1]))
    abs_offset, _, best = reanalysis[0]
    return best, abs_offset


def _rain_log_loss(predicted_prob: float, observed_will_rain: int) -> float:
    p = min(max(float(predicted_prob), LOG_LOSS_EPS), 1.0 - LOG_LOSS_EPS)
    y = float(observed_will_rain)
    return float(-(y * math.log(p) + (1.0 - y) * math.log(1.0 - p)))


# ---------------------------------------------------------------------------
# Scoring (pure: takes documents, returns documents)
# ---------------------------------------------------------------------------


def score_predictions(
    predictions,
    observations,
    now=None,
    *,
    tolerance_minutes: int = VERIFY_MATCH_TOLERANCE_MINUTES,
) -> tuple[list[dict], dict]:
    """Build ``prediction_errors`` docs from predictions and observations.

    *observations* is ``{(city, epoch_seconds): {"temperature", "source", ...}}``.
    Matches each target timestamp to the nearest verifiable observation within
    ``+/- tolerance_minutes`` (default 15 min) so live ``:15``/``:30``/``:45``
    predictions verify reliably without losing provenance discipline.
    """
    now = utc_datetime(now) or datetime.now(timezone.utc)
    max_offset_seconds = max(0, int(tolerance_minutes)) * 60
    timelines = _group_observations_by_city(observations)

    stats = {
        "predictions": 0,
        "target_in_future": 0,
        "missing_source_timestamp": 0,
        "invalid": 0,
        "missing_observation": 0,
        "backfilled_observation": 0,
        "scored": 0,
        "rain_scored": 0,
    }
    documents: list[dict] = []

    for prediction in predictions:
        stats["predictions"] += 1
        city = prediction.get("city")
        horizon = as_float(prediction.get("horizon_hours"))
        source = utc_datetime(prediction.get("source_timestamp"))
        predicted = as_float(prediction.get("predicted_temperature"))

        if source is None:
            stats["missing_source_timestamp"] += 1
            continue
        if city is None or horizon is None or horizon <= 0 or predicted is None:
            stats["invalid"] += 1
            continue

        horizon = int(horizon)
        target = source + timedelta(hours=horizon)
        if target > now:
            stats["target_in_future"] += 1
            continue

        city_timeline = timelines.get(city)
        observation, offset_seconds = _match_observation(
            city_timeline, int(target.timestamp()), max_offset_seconds
        )
        if observation is None:
            stats["missing_observation"] += 1
            continue
        if is_reanalysis_observation(observation):
            # D3: a reanalysis/backfilled hour is not observed weather. Scoring
            # against it would report model skill contaminated by ERA5 data.
            stats["backfilled_observation"] += 1
            continue
        observed = observation["temperature"]

        lower = as_float(prediction.get("temp_lower"))
        upper = as_float(prediction.get("temp_upper"))
        covered = None if lower is None or upper is None else bool(lower <= observed <= upper)

        persistence_observation, _ = _match_observation(
            city_timeline, int(source.timestamp()), max_offset_seconds
        )
        # The baseline must be observed weather too: a backfilled origin hour
        # would make the persistence comparison say nothing about production.
        persistence = (
            None
            if persistence_observation is None or is_reanalysis_observation(persistence_observation)
            else persistence_observation["temperature"]
        )

        # Rain verification (additive; null when either predicted prob or observed rain absent)
        observed_rain = as_float(observation.get("rain"))
        observed_will_rain = None if observed_rain is None else (1 if observed_rain > 0.0 else 0)
        raw_rain_prob = as_float(prediction.get("predicted_rain"))
        predicted_rain_prob = (
            raw_rain_prob if raw_rain_prob is not None and 0.0 <= raw_rain_prob <= 1.0 else None
        )
        if observed_will_rain is not None and predicted_rain_prob is not None:
            brier_error = float((predicted_rain_prob - observed_will_rain) ** 2)
            stats["rain_scored"] += 1
        else:
            brier_error = None

        # Compact 16-field (+ scored_at = 17 fields, ~360 B BSON vs 784 B)
        # schema preserving 100% of fields read by ``/models/verification`` and
        # ``verify.aggregate_errors`` (log-loss, rain hit-rate and interval
        # width are recomputed on-the-fly during aggregation).
        document = {
            "_id": error_id(city, int(source.timestamp()), horizon),
            "city": city,
            "horizon_hours": horizon,
            "source_timestamp": source,
            "target_timestamp": target,
            "prediction": predicted,
            "observed": observed,
            "error": predicted - observed,
            "lower": lower,
            "upper": upper,
            "covered": covered,
            "interval_level": as_float(prediction.get("interval_level")),
            "persistence_error": None if persistence is None else persistence - observed,
            "observed_will_rain": observed_will_rain,
            "predicted_rain_prob": predicted_rain_prob,
            "brier_error": brier_error,
        }
        documents.append(document)
        stats["scored"] += 1

    return documents, stats


# ---------------------------------------------------------------------------
# Aggregation (pure)
# ---------------------------------------------------------------------------


def _window_metrics(rows: list[dict]) -> dict:
    """Temperature + rain verification metrics for *rows*."""
    errors = [row["error"] for row in rows if as_float(row.get("error")) is not None]
    paired = [
        (row["error"], row["persistence_error"])
        for row in rows
        if as_float(row.get("error")) is not None
        and as_float(row.get("persistence_error")) is not None
    ]
    interval_rows = [row for row in rows if row.get("covered") is not None]
    covered = sum(1 for row in interval_rows if row["covered"])
    widths = [
        float(row["upper"]) - float(row["lower"])
        for row in rows
        if as_float(row.get("lower")) is not None and as_float(row.get("upper")) is not None
    ]

    mae = sum(abs(error) for error in errors) / len(errors) if errors else None
    rmse = math.sqrt(sum(error**2 for error in errors) / len(errors)) if errors else None
    bias = sum(errors) / len(errors) if errors else None
    persistence_mae = None
    skill = None
    if paired:
        model_paired = sum(abs(error) for error, _ in paired) / len(paired)
        persistence_paired = sum(abs(error) for _, error in paired) / len(paired)
        persistence_mae = persistence_paired
        if persistence_paired > 0:
            skill = 1.0 - model_paired / persistence_paired

    # Rain verification aggregates (Brier, log-loss, hit-rate, climatology skill)
    rain_briers: list[float] = []
    rain_log_losses: list[float] = []
    rain_hits: list[bool] = []
    rain_targets: list[int] = []
    for row in rows:
        brier_val = as_float(row.get("brier_error"))
        obs_rain = row.get("observed_will_rain")
        pred_prob = as_float(row.get("predicted_rain_prob"))
        if brier_val is None and obs_rain is not None and pred_prob is not None:
            brier_val = float((pred_prob - float(obs_rain)) ** 2)
        if brier_val is None:
            continue
        rain_briers.append(brier_val)

        ll_val = as_float(row.get("log_loss_error"))
        if ll_val is None and obs_rain is not None and pred_prob is not None:
            ll_val = _rain_log_loss(pred_prob, int(obs_rain))
        if ll_val is not None:
            rain_log_losses.append(ll_val)

        hit_val = row.get("rain_hit")
        if hit_val is None and obs_rain is not None and pred_prob is not None:
            hit_val = bool((pred_prob >= RAIN_VERIFY_THRESHOLD) == bool(obs_rain))
        if hit_val is not None:
            rain_hits.append(bool(hit_val))

        if obs_rain is not None:
            rain_targets.append(int(obs_rain))

    rain_n = len(rain_briers)
    rain_brier = sum(rain_briers) / rain_n if rain_n else None
    rain_log_loss = sum(rain_log_losses) / len(rain_log_losses) if rain_log_losses else None
    rain_hit_rate = (sum(1 for h in rain_hits if h) / len(rain_hits)) if rain_hits else None
    rain_prevalence = sum(rain_targets) / len(rain_targets) if rain_targets else None
    rain_skill = None
    if rain_brier is not None and rain_prevalence is not None:
        clim_brier = rain_prevalence * (1.0 - rain_prevalence)
        if clim_brier > 0:
            rain_skill = 1.0 - rain_brier / clim_brier

    return {
        "n": len(errors),
        "mae": mae,
        "rmse": rmse,
        "bias": bias,
        "persistence_n": len(paired),
        "persistence_mae": persistence_mae,
        "skill": skill,
        "interval_n": len(interval_rows),
        "coverage": (covered / len(interval_rows)) if interval_rows else None,
        "mean_interval_width": (sum(widths) / len(widths)) if widths else None,
        "rain_n": rain_n,
        "rain_brier": rain_brier,
        "rain_log_loss": rain_log_loss,
        "rain_hit_rate": rain_hit_rate,
        "rain_prevalence": rain_prevalence,
        "rain_skill": rain_skill,
    }


def aggregate_error_docs(documents, now=None, windows=ROLLING_WINDOWS_DAYS) -> dict:
    """Per-horizon rolling MAE vs persistence, coverage, rain metrics & 7d per-city breakdown.

    The window end is ``min(now, newest target)`` so a backfilled history is
    measurable while a live pipeline is still bounded by the current hour.
    Rows are bucketed by ``target_timestamp``: that is the instant the
    verification became possible, not when it was run.
    """
    now = utc_datetime(now) or datetime.now(timezone.utc)
    rows_by_horizon: dict[int, list[dict]] = defaultdict(list)
    newest_target: datetime | None = None

    for document in documents:
        target = utc_datetime(document.get("target_timestamp"))
        horizon = as_float(document.get("horizon_hours"))
        if target is None or horizon is None or target > now:
            continue
        rows_by_horizon[int(horizon)].append({**document, "_target": target})
        if newest_target is None or target > newest_target:
            newest_target = target

    window_end = newest_target or now
    horizons: dict[int, dict] = {}
    by_city_7d: list[dict] = []
    cutoff_7d = window_end - timedelta(days=7)

    for horizon in sorted(rows_by_horizon):
        horizons[horizon] = {}
        for days in windows:
            cutoff = window_end - timedelta(days=days)
            window_rows = [row for row in rows_by_horizon[horizon] if row["_target"] > cutoff]
            horizons[horizon][f"{days}d"] = _window_metrics(window_rows)

        city_groups: dict[str, list[dict]] = defaultdict(list)
        for row in rows_by_horizon[horizon]:
            if row["_target"] > cutoff_7d and row.get("city"):
                city_groups[str(row["city"])].append(row)
        for city in sorted(city_groups):
            city_metrics = _window_metrics(city_groups[city])
            by_city_7d.append({"city": city, "horizon_hours": horizon, **city_metrics})

    return {"window_end": window_end, "horizons": horizons, "by_city_7d": by_city_7d}


def _format_metric(value, digits=2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def summary_lines(metrics: dict) -> list[str]:
    """One human-readable line per horizon, ready for the stage log."""
    lines = []
    for horizon, windows in metrics["horizons"].items():
        parts = []
        for label, window in windows.items():
            coverage = "n/a" if window["coverage"] is None else f"{window['coverage'] * 100:.1f}%"
            part = (
                f"{label}: n={window['n']} MAE={_format_metric(window['mae'])}°C "
                f"vs persistence {_format_metric(window['persistence_mae'])}°C "
                f"(skill {_format_metric(window['skill'], 3)}), coverage {coverage}"
            )
            if window.get("rain_n"):
                hit = (
                    "n/a"
                    if window.get("rain_hit_rate") is None
                    else f"{window['rain_hit_rate'] * 100:.1f}%"
                )
                part += (
                    f", rain Brier={_format_metric(window.get('rain_brier'), 3)} "
                    f"log_loss={_format_metric(window.get('rain_log_loss'), 3)} "
                    f"hit={hit}"
                )
            parts.append(part)
        lines.append(f"Horizon {horizon}h — " + "; ".join(parts))
    return lines


# ---------------------------------------------------------------------------
# MongoDB I/O
# ---------------------------------------------------------------------------


def load_predictions(db, since: datetime, now: datetime):
    """Predictions whose source timestamp falls in the verifiable window."""
    query = {"source_timestamp": {"$gte": since, "$lte": now}}
    return run_with_mongo_retries(
        lambda: list(db[PREDICTIONS_COLLECTION].find(query, PREDICTION_PROJECTION)),
        label=f"{PREDICTIONS_COLLECTION} read",
    )


def load_observations(db, since: datetime, now: datetime):
    """Raw observations in the verifiable window (padded by match tolerance)."""
    pad = timedelta(minutes=VERIFY_MATCH_TOLERANCE_MINUTES)
    query = {"timestamp": {"$gte": since - pad, "$lte": now + pad}}
    documents = run_with_mongo_retries(
        lambda: list(db[RAW_COLLECTION].find(query, OBSERVATION_PROJECTION)),
        label=f"{RAW_COLLECTION} read",
    )
    return build_observation_index(documents)


def _error_update(document: dict, now: datetime) -> dict:
    """Mongo update for one error doc: values set, first-scored time kept."""
    return {
        "$set": {key: value for key, value in document.items() if key != "_id"},
        "$setOnInsert": {"scored_at": now},
    }


def _upsert_batch(collection, batch, now: datetime) -> tuple[int, int]:
    """One unordered bulk upsert; returns ``(inserted, updated)``."""
    operations = [
        UpdateOne({"_id": document["_id"]}, _error_update(document, now), upsert=True)
        for document in batch
    ]
    result = collection.bulk_write(operations, ordered=False)
    return (
        getattr(result, "upserted_count", 0) or 0,
        getattr(result, "modified_count", 0) or 0,
    )


def write_errors(db, documents, now: datetime) -> dict:
    """Idempotent upsert of error docs; returns inserted/updated counters.

    ``$setOnInsert`` keeps ``scored_at`` at the first scoring run, so re-running
    an unchanged window reports zero inserted and zero modified rows.
    """
    collection = db[PREDICTION_ERRORS_COLLECTION]
    inserted = 0
    updated = 0
    for start in range(0, len(documents), ERROR_WRITE_BATCH):
        batch = documents[start : start + ERROR_WRITE_BATCH]
        new, changed = run_with_mongo_retries(
            lambda b=batch: _upsert_batch(collection, b, now),
            label=f"{PREDICTION_ERRORS_COLLECTION} write",
        )
        inserted += new
        updated += changed
    return {"inserted": inserted, "updated": updated}


def verify_predictions(
    db,
    now=None,
    dry_run: bool = False,
    *,
    lookback_days: int = VERIFY_LOOKBACK_DAYS,
) -> dict:
    """Join every matured prediction to its observation and upsert the errors."""
    now = utc_datetime(now) or datetime.now(timezone.utc)
    since = now - timedelta(days=max(1, int(lookback_days)))

    predictions = load_predictions(db, since, now)
    observations = load_observations(db, since, now)
    documents, stats = score_predictions(predictions, observations, now=now)

    logger.info(
        "Verification: %d prediction(s) read, %d target still future, "
        "%d missing observation, %d backfilled observation skipped, %d invalid, "
        "%d missing source_timestamp, %d scored.",
        stats["predictions"],
        stats["target_in_future"],
        stats["missing_observation"],
        stats["backfilled_observation"],
        stats["invalid"],
        stats["missing_source_timestamp"],
        stats["scored"],
    )

    if dry_run:
        logger.info("--dry-run: %d error document(s) not written.", len(documents))
        write_stats = {"inserted": 0, "updated": 0}
    else:
        write_stats = write_errors(db, documents, now)
        logger.info(
            "Wrote %s: %d inserted, %d updated.",
            PREDICTION_ERRORS_COLLECTION,
            write_stats["inserted"],
            write_stats["updated"],
        )

    return {
        "documents": documents,
        "stats": stats,
        "write": write_stats,
        "metrics": aggregate_error_docs(documents, now=now),
        "window_end": now,
    }


def aggregate_errors(db, now=None, windows=ROLLING_WINDOWS_DAYS) -> dict:
    """Rolling MAE per horizon from the stored ``prediction_errors`` rows.

    The one entry point other stages/scripts should call: it owns the query and
    delegates the arithmetic to the pure ``aggregate_error_docs``.

    Only the rows inside the widest requested window are read: the audit trail
    grows by ~36k rows per backfill and the 7/30-day report does not need the
    history before it. The probe and the scan both use the standalone
    ``{target_timestamp: 1}`` TTL index (``backend/app/db/mongo.py``, scanned in
    reverse for descending sorts), so neither is a collection scan. A collection
    with no rows returns an empty report rather than raising.
    """
    now = utc_datetime(now) or datetime.now(timezone.utc)
    collection = db[PREDICTION_ERRORS_COLLECTION]
    # Anchor on the newest target that is already past: `aggregate_error_docs`
    # does the same, so a collection holding future-dated rows cannot pull the
    # cutoff forward and silently truncate the window it reports.
    newest_doc = run_with_mongo_retries(
        lambda: collection.find_one(
            {"target_timestamp": {"$lte": now}},
            {"target_timestamp": 1},
            sort=[("target_timestamp", -1)],
        ),
        label=f"{PREDICTION_ERRORS_COLLECTION} newest read",
    )
    newest = utc_datetime((newest_doc or {}).get("target_timestamp"))
    if newest is None:
        return aggregate_error_docs([], now=now, windows=windows)
    cutoff = newest - timedelta(days=max(windows) if windows else 0)
    documents = run_with_mongo_retries(
        lambda: list(collection.find({"target_timestamp": {"$gt": cutoff}}, ERROR_PROJECTION)),
        label=f"{PREDICTION_ERRORS_COLLECTION} read",
    )
    return aggregate_error_docs(documents, now=now, windows=windows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Score past weather predictions against observed weather."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="score and print the summary, write nothing to prediction_errors",
    )
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=VERIFY_LOOKBACK_DAYS,
        help=f"days of weather_predictions to verify (default: {VERIFY_LOOKBACK_DAYS})",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    uri = mongo_uri()
    if not uri:
        raise RuntimeError("MONGO_URI (or MONGO_URL) is not set; verification needs MongoDB.")

    client = MongoClient(uri)
    try:
        db = client[DB_NAME]
        result = verify_predictions(db, dry_run=args.dry_run, lookback_days=args.lookback_days)
        lines = summary_lines(result["metrics"])
        if not lines:
            logger.warning(
                "No verifiable predictions yet (targets are future or observations missing)."
            )
        for line in lines:
            logger.info("%s", line)
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    main()
