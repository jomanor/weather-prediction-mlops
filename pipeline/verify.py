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

#: ``raw_weather`` keeps 180 days (``backend/app/db/mongo.py``); older targets
#: cannot be joined, so there is no point scanning older predictions.
VERIFY_LOOKBACK_DAYS = 190

#: Rolling windows reported per horizon, in days.
ROLLING_WINDOWS_DAYS = (7, 30)

#: Only the fields scoring needs; ``payload.hourly`` is never pulled.
PREDICTION_PROJECTION = {
    "city": 1,
    "source_timestamp": 1,
    "prediction_timestamp": 1,
    "predicted_temperature": 1,
    "horizon_hours": 1,
    "temp_lower": 1,
    "temp_upper": 1,
    "interval_level": 1,
    "temp_model_name": 1,
    "temp_model_version": 1,
}

OBSERVATION_PROJECTION = {
    "city": 1,
    "timestamp": 1,
    "source": 1,
    "temperature": 1,
    "payload.current.temperature_2m": 1,
}

#: Fields ``aggregate_errors`` reads back; the rest of each doc stays on disk.
ERROR_PROJECTION = {
    "horizon_hours": 1,
    "target_timestamp": 1,
    "error": 1,
    "persistence_error": 1,
    "covered": 1,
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


# Provenance values `scripts/backfill_historical_data.py` writes for reanalysis
# rows, plus the generic label other loaders may use. Anything in this set is
# excluded from scoring (D3) rather than counted as an observation.
BACKFILL_SOURCES = frozenset({"historical_backfill", "backfill", "era5"})


def observation_temperature(document: dict) -> float | None:
    """Observed temperature from either ``raw_weather`` document shape."""
    current = (document.get("payload") or {}).get("current") or {}
    temperature = as_float(current.get("temperature_2m"))
    if temperature is None:
        temperature = as_float(document.get("temperature"))
    return temperature


def build_observation_index(documents) -> dict[tuple[str, int], dict]:
    """``(city, epoch_seconds) -> {temperature, source}`` for joinable rows.

    ``source`` records whether the row was ingested live or backfilled, so a
    consumer can exclude reanalysis rows when that matters.
    """
    index: dict[tuple[str, int], dict] = {}
    for document in documents:
        city = document.get("city")
        epoch = utc_epoch_seconds(document.get("timestamp"))
        temperature = observation_temperature(document)
        if city is None or epoch is None or temperature is None:
            continue
        index[(city, epoch)] = {
            "temperature": temperature,
            "source": document.get("source") or "live",
        }
    return index


# ---------------------------------------------------------------------------
# Scoring (pure: takes documents, returns documents)
# ---------------------------------------------------------------------------


def score_predictions(predictions, observations, now=None) -> tuple[list[dict], dict]:
    """Build ``prediction_errors`` docs from predictions and observations.

    *observations* is ``{(city, epoch_seconds): {"temperature", "source"}}``.
    Returns
    ``(error_documents, stats)``; every rejected prediction is counted in
    ``stats`` under exactly one reason so the log cannot hide a data gap.
    """
    now = utc_datetime(now) or datetime.now(timezone.utc)
    stats = {
        "predictions": 0,
        "target_in_future": 0,
        "missing_source_timestamp": 0,
        "invalid": 0,
        "missing_observation": 0,
        "backfilled_observation": 0,
        "scored": 0,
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

        observation = observations.get((city, int(target.timestamp())))
        if observation is None:
            stats["missing_observation"] += 1
            continue
        if observation["source"] in BACKFILL_SOURCES:
            # D3: a reanalysis/backfilled hour is not observed weather. Scoring
            # against it would report model skill contaminated by ERA5 data.
            stats["backfilled_observation"] += 1
            continue
        observed = observation["temperature"]

        lower = as_float(prediction.get("temp_lower"))
        upper = as_float(prediction.get("temp_upper"))
        covered = None if lower is None or upper is None else bool(lower <= observed <= upper)

        persistence_observation = observations.get((city, int(source.timestamp())))
        # The baseline must be observed weather too: a backfilled origin hour
        # would make the persistence comparison say nothing about production.
        persistence = (
            None
            if persistence_observation is None
            or persistence_observation["source"] in BACKFILL_SOURCES
            else persistence_observation["temperature"]
        )
        document = {
            "_id": error_id(city, int(source.timestamp()), horizon),
            "city": city,
            "horizon_hours": horizon,
            "source_timestamp": source,
            "target_timestamp": target,
            "prediction_timestamp": utc_datetime(prediction.get("prediction_timestamp")),
            "prediction": predicted,
            "observed": observed,
            "error": predicted - observed,
            "observation_source": observation["source"],
            "lower": lower,
            "upper": upper,
            "covered": covered,
            "interval_level": as_float(prediction.get("interval_level")),
            "persistence_prediction": persistence,
            "persistence_error": None if persistence is None else persistence - observed,
            "temp_model_name": prediction.get("temp_model_name"),
            "temp_model_version": prediction.get("temp_model_version"),
        }
        documents.append(document)
        stats["scored"] += 1

    return documents, stats


# ---------------------------------------------------------------------------
# Aggregation (pure)
# ---------------------------------------------------------------------------


def _window_metrics(rows: list[dict]) -> dict:
    """MAE, paired persistence baseline and interval coverage for *rows*."""
    errors = [row["error"] for row in rows if as_float(row.get("error")) is not None]
    paired = [
        (row["error"], row["persistence_error"])
        for row in rows
        if as_float(row.get("error")) is not None
        and as_float(row.get("persistence_error")) is not None
    ]
    interval_rows = [row for row in rows if row.get("covered") is not None]
    covered = sum(1 for row in interval_rows if row["covered"])

    mae = sum(abs(error) for error in errors) / len(errors) if errors else None
    persistence_mae = None
    skill = None
    if paired:
        model_paired = sum(abs(error) for error, _ in paired) / len(paired)
        persistence_paired = sum(abs(error) for _, error in paired) / len(paired)
        persistence_mae = persistence_paired
        if persistence_paired > 0:
            skill = 1.0 - model_paired / persistence_paired
    return {
        "n": len(errors),
        "mae": mae,
        "persistence_n": len(paired),
        "persistence_mae": persistence_mae,
        "skill": skill,
        "interval_n": len(interval_rows),
        "coverage": (covered / len(interval_rows)) if interval_rows else None,
    }


def aggregate_error_docs(documents, now=None, windows=ROLLING_WINDOWS_DAYS) -> dict:
    """Per-horizon rolling MAE vs persistence and coverage from error docs.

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
    for horizon in sorted(rows_by_horizon):
        horizons[horizon] = {}
        for days in windows:
            cutoff = window_end - timedelta(days=days)
            window_rows = [row for row in rows_by_horizon[horizon] if row["_target"] > cutoff]
            horizons[horizon][f"{days}d"] = _window_metrics(window_rows)

    return {"window_end": window_end, "horizons": horizons}


def _format_metric(value, digits=2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def summary_lines(metrics: dict) -> list[str]:
    """One human-readable line per horizon, ready for the stage log."""
    lines = []
    for horizon, windows in metrics["horizons"].items():
        parts = []
        for label, window in windows.items():
            coverage = "n/a" if window["coverage"] is None else f"{window['coverage'] * 100:.1f}%"
            parts.append(
                f"{label}: n={window['n']} MAE={_format_metric(window['mae'])}°C "
                f"vs persistence {_format_metric(window['persistence_mae'])}°C "
                f"(skill {_format_metric(window['skill'], 3)}), coverage {coverage}"
            )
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
    """Raw observations in the same window, already indexable for the join."""
    query = {"timestamp": {"$gte": since, "$lte": now}}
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
        new, changed = _upsert_batch(collection, documents[start : start + ERROR_WRITE_BATCH], now)
        inserted += new
        updated += changed
    return {"inserted": inserted, "updated": updated}


def verify_predictions(db, now=None, dry_run: bool = False) -> dict:
    """Join every matured prediction to its observation and upsert the errors."""
    now = utc_datetime(now) or datetime.now(timezone.utc)
    since = now - timedelta(days=VERIFY_LOOKBACK_DAYS)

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
    ``{target_timestamp: -1}`` index (``pipeline.features``), so neither is a
    collection scan. A collection with no rows returns an empty report rather
    than raising.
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
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    uri = mongo_uri()
    if not uri:
        raise RuntimeError("MONGO_URI (or MONGO_URL) is not set; verification needs MongoDB.")

    client = MongoClient(uri)
    try:
        db = client[DB_NAME]
        result = verify_predictions(db, dry_run=args.dry_run)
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
