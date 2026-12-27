"""Steady-state Atlas M0 storage budget for the 54-city Spanish persistent network.

Atlas M0 enforces a hard **512 MiB** quota on logical ``dbStats.dataSize +
dbStats.indexSize`` (uncompressed BSON documents plus B-tree indexes, NOT
WiredTiger's compressed disk ``storageSize``).

Under the legacy 14-city wide schema (``weather_features`` 4,185 B/doc,
``raw_weather`` 1,362 B/doc x 180d, ``weather_predictions`` 90d, unbounded
``prediction_errors``, uncompressed GridFS), live production ``weather_db``
reached **424 MiB / 512 MiB (83%)** on 2026-12-13.

With the Phase 2D compaction & tuned TTL architecture:
* **54 persistent Spanish stations** (all 50 provincial capitals + Ceuta +
  Melilla covering INE provinces ``01..52`` + legacy El Ejido & Paterna,
  sourced from ``scripts/spain_cities.py``).
* ``weather_features``: compact 26-field base telemetry (**493 B/doc** x 180d
  rolling prune, -88.9% vs 4,440 B; derived/spatial features materialized in
  vectorized ``float32`` RAM during training & inference).
* ``raw_weather``: stripped Open-Meteo metadata (**632 B/doc** x 30d TTL,
  -53.4% vs 1,355 B).
* ``weather_predictions``: **497 B/doc** x 14d TTL (2x the 7-day benchmark window).
* ``prediction_errors``: compacted **360 B/doc** x 30d TTL (bounded).
* GridFS (``fs.files`` + ``fs.chunks``): ``joblib(..., compress=3)`` averaging
  **396,000 B/artifact** across 50 retained files (``KEEP=2``,
  ``KEEP_SUPERSEDED=2`` -> **~18.9 MiB**).
* Conservative explicit B-tree index accounting (**48 B/index entry**, ~1.6x
  WiredTiger's prefix-compressed average) instead of a flat percentage.

Steady-state 54-city footprint (full 24h/day cadence + 5% sub-hourly slack):
* **Primary target (3 feat / 5 pred / 3 err idx): ~356.0 MiB / 512 MiB (69.5%, ~156 MiB free).**
* **Worst-case (all 3 feat / 7 pred / 4 err idx): ~373.1 MiB / 512 MiB (72.9%, ~139 MiB free).**
"""

from __future__ import annotations

import ast
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import bson

from tests.conftest import REPO_ROOT, eval_python_constant

SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import backfill_historical_data as bh  # noqa: E402
import ingest_weather as ig  # noqa: E402
import spain_cities as sc  # noqa: E402

# ---------------------------------------------------------------------------
# Sources (parsed, never imported: avoids pulling FastAPI/Motor into unit runs)
# ---------------------------------------------------------------------------

MONGO_SOURCE = REPO_ROOT / "backend" / "app" / "db" / "mongo.py"
CITIES_SOURCE = REPO_ROOT / "backend" / "app" / "core" / "cities.py"
PIPELINE_SETTINGS_SOURCE = REPO_ROOT / "pipeline" / "settings.py"
FEATURES_SOURCE = REPO_ROOT / "pipeline" / "features.py"
PRUNE_SOURCE = REPO_ROOT / "scripts" / "prune_models.py"

# ---------------------------------------------------------------------------
# Constants (54-city compacted Atlas M0 architecture)
# ---------------------------------------------------------------------------

MB = 1024 * 1024
ATLAS_M0_CAP_MB = 512
ATLAS_M0_CAP_BYTES = ATLAS_M0_CAP_MB * MB
#: Hard headroom guard: never exceed 90% (460.8 MiB).
SAFETY_MARGIN = 0.90
#: Target steady-state margin: <= 75% (384.0 MiB).
TARGET_HEADROOM_MARGIN = 0.75
#: Strict 54-city budget ceiling: < 72% (368.64 MiB), preserving > 150 MiB free.
STRICT_54_CITY_MARGIN = 0.72
MIN_FREE_MARGIN_MB = 150.0

HOURS_PER_DAY = 24
#: 5% buffer for interleaved sub-hourly (:15/:30/:45) live observations.
SUBHOURLY_SLACK = 1.05
#: Hourly incremental feature rebuilds paired with hourly inference.
FEATURE_REBUILDS_PER_DAY = 24
#: Authoritative 54-city persistent Spanish station network.
LIVE_CITY_COUNT = 54
#: Number of prediction targets (temperature + rain).
MODEL_TARGETS = 2
#: M2 ``target_horizons`` fallback if ``pipeline/settings.py`` ever drops the key.
FROZEN_M2_HORIZONS: tuple[int, ...] = (1, 3, 6, 12, 24)

#: Tuned 54-city Atlas M0 retention policy (days).
TARGET_RETENTION_DAYS: dict[str, int] = {
    "raw_weather": 30,
    "weather_features": 180,
    "weather_predictions": 14,
    "prediction_errors": 30,
    "weather_data": 30,
}

#: Measured BSON document sizes (``bson.BSON.encode``) for the compacted schema.
MEASURED_AVG_OBJ_SIZE: dict[str, int] = {
    "raw_weather": 632,  # stripped current_units/metadata + int32 casts (-53.4% vs 1,355 B)
    "weather_features": 493,  # 26 readable base fields + int32 casts (-88.9% vs 4,440 B)
    "weather_predictions": 497,  # API contract preserved; 14d TTL
    "prediction_errors": 360,  # compat 17-field verification schema; 30d TTL
    "model_registry": 13_636,  # 54-city by_city metrics payload
}
#: Legacy wide ``weather_features`` BSON size (Dec 2026 live measurement) for regression tripwire.
LEGACY_WIDE_FEATURES_BYTES = 4185

#: Bounded metadata & retired collections (``cities`` + ``drift_reports`` + ``model_shadow`` +
#: empty ``weather_data``): ~180 KiB actual, budgeted at 200 KiB.
MISC_BOUNDED_BYTES = 200 * 1024
#: Bounded ``model_registry`` docs: 10 slots x (1 prod + 2 superseded + 2 staging).
MODEL_REGISTRY_BUDGET_DOCS = 50
#: Average ``joblib(..., compress=3)`` GridFS payload across temp (626 KiB) & rain (166 KiB).
GRIDFS_BYTES_PER_ARTIFACT = 396_000

#: Conservative B-tree index entry cost (1.6x WiredTiger's ~30 B prefix-compressed average).
INDEX_BYTES_PER_ENTRY = 48

#: Index counts per collection (including ``_id`` + compound + TTL indexes).
PRIMARY_INDEX_COUNTS: dict[str, int] = {
    "raw_weather": 3,  # _id, {city:1, timestamp:-1}, {timestamp:1} TTL
    "weather_features": 3,  # _id, {city:1, timestamp:-1}, {timestamp:1} TTL
    "weather_predictions": 5,  # _id, 3 consolidated compound + 1 TTL
    "prediction_errors": 3,  # _id, 1 compound + 1 TTL
    "model_registry": 3,  # _id, 2 lookup indexes
    "gridfs": 4,  # fs.files + fs.chunks default indexes
}
WORST_CASE_INDEX_COUNTS: dict[str, int] = {
    **PRIMARY_INDEX_COUNTS,
    "weather_predictions": 7,  # all 5 current compound indexes + _id + TTL
    "prediction_errors": 4,  # all 2 current compound indexes + _id + TTL
}


# ---------------------------------------------------------------------------
# AST helpers (parse source constants without importing FastAPI/Motor)
# ---------------------------------------------------------------------------


def _eval_expr_with_env(node: ast.AST, env: dict[str, Any]) -> Any:
    """Evaluate literal, arithmetic, module-const and ``int(os.getenv(..., 'N'))`` AST nodes."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        raise KeyError(f"unresolved identifier {node.id!r}")
    if isinstance(node, ast.Tuple):
        return tuple(_eval_expr_with_env(e, env) for e in node.elts)
    if isinstance(node, ast.List):
        return [_eval_expr_with_env(e, env) for e in node.elts]
    if isinstance(node, ast.Dict):
        return {
            _eval_expr_with_env(k, env): _eval_expr_with_env(v, env)
            for k, v in zip(node.keys, node.values)
        }
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        val = _eval_expr_with_env(node.operand, env)
        return -val if isinstance(node.op, ast.USub) else val
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Mult, ast.Add, ast.Sub, ast.FloorDiv)
    ):
        left = _eval_expr_with_env(node.left, env)
        right = _eval_expr_with_env(node.right, env)
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        return left // right
    if isinstance(node, ast.Call):
        func = node.func
        # Support ``int(os.getenv("VAR", "30"))`` or ``max(1, int(os.getenv(...)))``.
        if isinstance(func, ast.Name) and func.id == "int" and len(node.args) == 1:
            return int(_eval_expr_with_env(node.args[0], env))
        if isinstance(func, ast.Name) and func.id == "max" and node.args:
            return max(_eval_expr_with_env(a, env) for a in node.args)
        if isinstance(func, ast.Attribute) and func.attr == "getenv" and len(node.args) >= 2:
            return _eval_expr_with_env(node.args[1], env)
    raise ValueError(f"unsupported AST expression: {type(node).__name__}")


def _parse_module_constant(source_path: Path, name: str) -> Any:
    """Resolve *name* from *source_path*, handling literal and env-default constants."""
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    env: dict[str, Any] = {}
    for node in tree.body:
        target_name: str | None = None
        value_node: ast.AST | None = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            if isinstance(node.targets[0], ast.Name):
                target_name = node.targets[0].id
                value_node = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target_name = node.target.id
            value_node = node.value

        if target_name is None or value_node is None:
            continue
        try:
            resolved = _eval_expr_with_env(value_node, env)
        except (KeyError, ValueError, TypeError):
            if target_name == name:
                raise
            continue
        env[target_name] = resolved
        if target_name == name:
            return resolved
    raise KeyError(f"{name} not found in {source_path}")


def _parse_int_env_default(source_path: Path, name: str) -> int:
    """Extract the default integer from ``NAME = int(os.getenv(..., "N"))``."""
    return int(_parse_module_constant(source_path, name))


#: Declared TTLs from ``backend/app/db/mongo.py`` (``{collection: days}``).
DECLARED_TTL_SPEC: dict[str, list[tuple[str, int]]] = _parse_module_constant(
    MONGO_SOURCE, "TTL_INDEXES"
)
RETENTION_DAYS: dict[str, int] = {
    collection: spec[0][1] // 86400 for collection, spec in DECLARED_TTL_SPEC.items()
}

KEEP_STAGING_PER_FAMILY: int = _parse_int_env_default(PRUNE_SOURCE, "KEEP")
KEEP_SUPERSEDED_PER_SLOT: int = _parse_int_env_default(PRUNE_SOURCE, "KEEP_SUPERSEDED")


def _normalize_horizons(value) -> tuple[int, ...]:
    """Accept the M2 ``list`` or a single ``int`` horizon."""
    if isinstance(value, bool):
        raise TypeError("horizons must be int or list, not bool")
    if isinstance(value, int):
        return (value,)
    return tuple(int(horizon) for horizon in value)


def configured_horizons() -> tuple[int, ...]:
    """``FEATURES_CONFIG`` horizons; frozen M2 set fallback."""
    config = eval_python_constant(PIPELINE_SETTINGS_SOURCE, "FEATURES_CONFIG")
    if "target_horizons" in config:
        return _normalize_horizons(config["target_horizons"])
    return FROZEN_M2_HORIZONS


HORIZONS: tuple[int, ...] = configured_horizons()


# ---------------------------------------------------------------------------
# Capacity model (logical dataSize + indexSize)
# ---------------------------------------------------------------------------


def rows_per_day(cities: int | None = None, *, subhourly_slack: float = SUBHOURLY_SLACK) -> float:
    """Hourly observations per day across the station fleet (with sub-hourly slack)."""
    station_count = LIVE_CITY_COUNT if cities is None else cities
    return HOURS_PER_DAY * station_count * subhourly_slack


def prediction_rows_per_day(
    rebuilds: int | None = None,
    horizons: int | None = None,
    cities: int | None = None,
) -> int:
    """Prediction / verification rows added per day: rebuilds x cities x horizons."""
    rebuild_rate = FEATURE_REBUILDS_PER_DAY if rebuilds is None else rebuilds
    horizon_count = len(HORIZONS) if horizons is None else horizons
    station_count = LIVE_CITY_COUNT if cities is None else cities
    return rebuild_rate * station_count * horizon_count


def artifact_count(
    *,
    horizons: int | None = None,
    keep_superseded: int | None = None,
    keep_staging: int | None = None,
) -> int:
    """Bounded GridFS artifact count: (1 prod + keep_superseded + keep_staging) per slot."""
    horizon_count = len(HORIZONS) if horizons is None else horizons
    superseded = KEEP_SUPERSEDED_PER_SLOT if keep_superseded is None else keep_superseded
    staging = KEEP_STAGING_PER_FAMILY if keep_staging is None else keep_staging
    slots = MODEL_TARGETS * horizon_count
    return slots * (1 + superseded + staging)


def gridfs_budget_bytes(
    *,
    horizons: int | None = None,
    keep_superseded: int | None = None,
    keep_staging: int | None = None,
) -> int:
    """Bounded GridFS footprint under ``joblib(..., compress=3)``."""
    return (
        artifact_count(
            horizons=horizons, keep_superseded=keep_superseded, keep_staging=keep_staging
        )
        * GRIDFS_BYTES_PER_ARTIFACT
    )


def steady_state_doc_counts(
    *,
    rebuilds: int | None = None,
    horizons: int | None = None,
    cities: int | None = None,
    raw_retention_days: int | None = None,
    features_retention_days: int | None = None,
    predictions_retention_days: int | None = None,
    errors_retention_days: int | None = None,
    keep_superseded: int | None = None,
) -> dict[str, int]:
    """Steady-state document count per collection."""
    obs_per_day = rows_per_day(cities=cities)
    preds_per_day = prediction_rows_per_day(rebuilds=rebuilds, horizons=horizons, cities=cities)
    raw_days = (
        TARGET_RETENTION_DAYS["raw_weather"] if raw_retention_days is None else raw_retention_days
    )
    feat_days = (
        TARGET_RETENTION_DAYS["weather_features"]
        if features_retention_days is None
        else features_retention_days
    )
    pred_days = (
        TARGET_RETENTION_DAYS["weather_predictions"]
        if predictions_retention_days is None
        else predictions_retention_days
    )
    err_days = (
        TARGET_RETENTION_DAYS["prediction_errors"]
        if errors_retention_days is None
        else errors_retention_days
    )
    artifacts = artifact_count(horizons=horizons, keep_superseded=keep_superseded)
    return {
        "raw_weather": int(round(raw_days * obs_per_day)),
        "weather_features": int(round(feat_days * obs_per_day)),
        "weather_predictions": pred_days * preds_per_day,
        "prediction_errors": err_days * preds_per_day,
        "model_registry": max(MODEL_REGISTRY_BUDGET_DOCS, artifacts),
        "gridfs": artifacts,
    }


def steady_state_bytes(
    *,
    rebuilds: int | None = None,
    horizons: int | None = None,
    cities: int | None = None,
    raw_retention_days: int | None = None,
    features_retention_days: int | None = None,
    predictions_retention_days: int | None = None,
    errors_retention_days: int | None = None,
    keep_superseded: int | None = None,
    features_avg_obj_size: int | None = None,
) -> dict[str, int]:
    """Per-collection logical ``dataSize`` bytes (including GridFS & bounded misc)."""
    counts = steady_state_doc_counts(
        rebuilds=rebuilds,
        horizons=horizons,
        cities=cities,
        raw_retention_days=raw_retention_days,
        features_retention_days=features_retention_days,
        predictions_retention_days=predictions_retention_days,
        errors_retention_days=errors_retention_days,
        keep_superseded=keep_superseded,
    )
    feat_size = (
        MEASURED_AVG_OBJ_SIZE["weather_features"]
        if features_avg_obj_size is None
        else features_avg_obj_size
    )
    return {
        "raw_weather": counts["raw_weather"] * MEASURED_AVG_OBJ_SIZE["raw_weather"],
        "weather_features": counts["weather_features"] * feat_size,
        "weather_predictions": (
            counts["weather_predictions"] * MEASURED_AVG_OBJ_SIZE["weather_predictions"]
        ),
        "prediction_errors": (
            counts["prediction_errors"] * MEASURED_AVG_OBJ_SIZE["prediction_errors"]
        ),
        "model_registry": counts["model_registry"] * MEASURED_AVG_OBJ_SIZE["model_registry"],
        "gridfs": counts["gridfs"] * GRIDFS_BYTES_PER_ARTIFACT,
        "misc_bounded": MISC_BOUNDED_BYTES,
    }


def index_bytes(
    *,
    rebuilds: int | None = None,
    horizons: int | None = None,
    cities: int | None = None,
    raw_retention_days: int | None = None,
    features_retention_days: int | None = None,
    predictions_retention_days: int | None = None,
    errors_retention_days: int | None = None,
    keep_superseded: int | None = None,
    worst_case_indexes: bool = False,
) -> dict[str, int]:
    """Explicit per-collection logical B-tree ``indexSize`` at 48 B/entry."""
    counts = steady_state_doc_counts(
        rebuilds=rebuilds,
        horizons=horizons,
        cities=cities,
        raw_retention_days=raw_retention_days,
        features_retention_days=features_retention_days,
        predictions_retention_days=predictions_retention_days,
        errors_retention_days=errors_retention_days,
        keep_superseded=keep_superseded,
    )
    index_counts = WORST_CASE_INDEX_COUNTS if worst_case_indexes else PRIMARY_INDEX_COUNTS
    return {
        name: docs * index_counts[name] * INDEX_BYTES_PER_ENTRY for name, docs in counts.items()
    }


def total_bytes(
    *,
    rebuilds: int | None = None,
    horizons: int | None = None,
    cities: int | None = None,
    raw_retention_days: int | None = None,
    features_retention_days: int | None = None,
    predictions_retention_days: int | None = None,
    errors_retention_days: int | None = None,
    keep_superseded: int | None = None,
    features_avg_obj_size: int | None = None,
    worst_case_indexes: bool = False,
) -> int:
    """Total Atlas M0 logical quota usage: ``dataSize + indexSize``."""
    data = steady_state_bytes(
        rebuilds=rebuilds,
        horizons=horizons,
        cities=cities,
        raw_retention_days=raw_retention_days,
        features_retention_days=features_retention_days,
        predictions_retention_days=predictions_retention_days,
        errors_retention_days=errors_retention_days,
        keep_superseded=keep_superseded,
        features_avg_obj_size=features_avg_obj_size,
    )
    indexes = index_bytes(
        rebuilds=rebuilds,
        horizons=horizons,
        cities=cities,
        raw_retention_days=raw_retention_days,
        features_retention_days=features_retention_days,
        predictions_retention_days=predictions_retention_days,
        errors_retention_days=errors_retention_days,
        keep_superseded=keep_superseded,
        worst_case_indexes=worst_case_indexes,
    )
    return sum(data.values()) + sum(indexes.values())


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_retention_days_track_mongo_ttl_indexes():
    """Declared Mongo TTL indexes cover required collections on the expected BSON date fields."""
    declared = _parse_module_constant(MONGO_SOURCE, "TTL_INDEXES")
    assert {
        "raw_weather",
        "weather_features",
        "weather_predictions",
        "prediction_errors",
        "weather_data",
    }.issubset(declared)
    assert all(days > 0 for days in RETENTION_DAYS.values())
    assert declared["raw_weather"][0][0] == "timestamp"
    assert declared["weather_features"][0][0] == "timestamp"
    assert declared["weather_data"][0][0] == "timestamp"
    assert declared["weather_predictions"][0][0] == "prediction_timestamp"
    assert declared["prediction_errors"][0][0] == "target_timestamp"
    # Declared Mongo TTL retention windows stay aligned with the tuned 54-city policy.
    assert RETENTION_DAYS["raw_weather"] == TARGET_RETENTION_DAYS["raw_weather"] == 30
    assert RETENTION_DAYS["weather_features"] == TARGET_RETENTION_DAYS["weather_features"] == 180
    assert (
        RETENTION_DAYS["weather_predictions"] == TARGET_RETENTION_DAYS["weather_predictions"] == 14
    )
    assert RETENTION_DAYS["prediction_errors"] == TARGET_RETENTION_DAYS["prediction_errors"] == 30


def test_worst_case_index_counts_match_all_declared_live_indexes():
    """Budget model accounts for every live _id + compound + TTL index (zero hidden indexes)."""
    declared_indexes = _parse_module_constant(MONGO_SOURCE, "INDEXES")
    declared_ttls = _parse_module_constant(MONGO_SOURCE, "TTL_INDEXES")
    pipeline_err_indexes = _parse_module_constant(FEATURES_SOURCE, "PREDICTION_ERRORS_INDEXES")

    # Every pipeline-created prediction_errors index must already be declared in mongo.py
    # (no unbudgeted redundant index such as target_timestamp_-1 alongside target_timestamp_1 TTL).
    mongo_err_specs = {tuple(spec) for spec in declared_indexes["prediction_errors"]}
    for spec in pipeline_err_indexes:
        assert tuple(spec) in mongo_err_specs, f"unbudgeted pipeline index: {spec}"

    for collection in (
        "raw_weather",
        "weather_features",
        "weather_predictions",
        "prediction_errors",
        "model_registry",
    ):
        live_count = (
            1 + len(declared_indexes.get(collection, ())) + len(declared_ttls.get(collection, ()))
        )
        assert WORST_CASE_INDEX_COUNTS[collection] == live_count, (
            f"{collection}: budget has {WORST_CASE_INDEX_COUNTS[collection]} indexes "
            f"but mongo.py declares {live_count}"
        )


def test_live_city_count_matches_54_city_spain_catalog():
    """Budget station count is pinned to the authoritative 54-city Spanish catalog."""
    assert len(sc.SPAIN_CITIES) == LIVE_CITY_COUNT == 54
    names = [city.name for city in sc.SPAIN_CITIES]
    assert len(names) == len(set(names)) == 54
    assert "Malaga" in names
    assert "Pasadena" not in names
    assert {city.ine_province for city in sc.SPAIN_CITIES} == {f"{i:02d}" for i in range(1, 53)}
    # Every backend seed station remains present in the expanded 54-city catalog.
    backend_seed = eval_python_constant(CITIES_SOURCE, "DEFAULT_CITIES")
    assert {entry[0] for entry in backend_seed}.issubset(set(names))


def test_horizons_come_from_pipeline_settings():
    config = eval_python_constant(PIPELINE_SETTINGS_SOURCE, "FEATURES_CONFIG")
    assert HORIZONS == _normalize_horizons(config["target_horizons"]) == (1, 3, 6, 12, 24)


def test_gridfs_retention_is_bounded_with_compress_3():
    """``KEEP=2`` + ``KEEP_SUPERSEDED=2`` with ``compress=3`` keeps GridFS at ~18.9 MiB."""
    assert KEEP_SUPERSEDED_PER_SLOT == 2
    assert KEEP_STAGING_PER_FAMILY == 2
    assert artifact_count() == 50
    gridfs_mb = gridfs_budget_bytes() / MB
    assert 18.0 <= gridfs_mb <= 19.5


def test_54_city_steady_state_fits_under_72_percent_with_over_150_mib_free():
    """Primary stays <72% (>150 MiB free); worst-case live indexes stay <75% (>135 MiB free)."""
    primary_mb = total_bytes(worst_case_indexes=False) / MB
    worst_mb = total_bytes(worst_case_indexes=True) / MB
    strict_ceiling_mb = ATLAS_M0_CAP_MB * STRICT_54_CITY_MARGIN
    target_ceiling_mb = ATLAS_M0_CAP_MB * TARGET_HEADROOM_MARGIN

    assert 350.0 <= primary_mb <= 362.0, f"unexpected primary footprint: {primary_mb:.2f} MiB"
    assert 368.0 <= worst_mb <= 378.0, f"unexpected worst-case footprint: {worst_mb:.2f} MiB"
    assert primary_mb < strict_ceiling_mb < worst_mb < target_ceiling_mb
    assert (ATLAS_M0_CAP_MB - primary_mb) >= MIN_FREE_MARGIN_MB
    assert (ATLAS_M0_CAP_MB - worst_mb) >= 135.0


def test_budget_tripwires_are_non_vacuous():
    """Uncompacted features, legacy TTLs, unbounded GridFS, or over-expansion MUST trip guards."""
    hard_guard = ATLAS_M0_CAP_BYTES * SAFETY_MARGIN
    target_guard = ATLAS_M0_CAP_BYTES * TARGET_HEADROOM_MARGIN

    # 1. Expanding to 54 cities WITHOUT compacting weather_features blows past 512 MiB!
    uncompacted_54 = total_bytes(features_avg_obj_size=LEGACY_WIDE_FEATURES_BYTES)
    assert uncompacted_54 > ATLAS_M0_CAP_BYTES

    # 2. Expanding to 54 cities WITHOUT tuning raw_weather (180d) & predictions (90d) blows 512 MiB!
    legacy_ttl_54 = total_bytes(
        raw_retention_days=180,
        predictions_retention_days=90,
        errors_retention_days=90,
    )
    assert legacy_ttl_54 > ATLAS_M0_CAP_BYTES

    # 3. Over-expanding station count far past 54 trips the 90% hard guard.
    assert total_bytes(cities=80, worst_case_indexes=True) > hard_guard

    # 4. Unbounded GridFS rollback retention trips the 75% target margin.
    assert total_bytes(keep_superseded=15, worst_case_indexes=True) > target_guard


def test_120_day_feature_window_leaves_over_180_mib_free():
    """120-day ``weather_features`` sensitivity check stays below 65% with >180 MiB free."""
    projected_120d_mb = total_bytes(features_retention_days=120, worst_case_indexes=True) / MB
    assert projected_120d_mb < ATLAS_M0_CAP_MB * 0.65
    assert (ATLAS_M0_CAP_MB - projected_120d_mb) > 180.0


def test_compacted_raw_weather_writers_stay_within_bson_budget():
    """Live ``ingest_weather`` & ``backfill_historical_data`` docs encode within budget."""
    ts = int(datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc).timestamp())
    live_payload = {
        "city": "Madrid",
        "latitude": 40.4168,
        "longitude": -3.7038,
        "generationtime_ms": 0.41,
        "utc_offset_seconds": 3600,
        "timezone": "Europe/Madrid",
        "timezone_abbreviation": "CEST",
        "elevation": 667.0,
        "current_units": {"temperature_2m": "degC", "wind_speed_10m": "m/s"},
        "current": {
            "time": ts,
            "interval": 900,
            "temperature_2m": 22.5,
            "relative_humidity_2m": 65.0,
            "apparent_temperature": 21.8,
            "is_day": 1.0,
            "wind_speed_10m": 4.2,
            "wind_direction_10m": 225.0,
            "wind_gusts_10m": 7.8,
            "precipitation": 0.0,
            "rain": 0.0,
            "showers": 0.0,
            "weather_code": 1.0,
            "cloud_cover": 20.0,
            "pressure_msl": 1015.2,
            "surface_pressure": 1014.1,
            "snowfall": 0.0,
            "visibility": 24000.0,
            "shortwave_radiation": 620.0,
            "dew_point_2m": 15.6,
            "uv_index": 5.0,
            "cape": 10.0,
            "wind_speed_80m": 6.1,
            "wind_direction_80m": 230.0,
        },
    }
    live_doc = ig.build_document(live_payload)
    assert live_doc is not None
    assert len(bson.BSON.encode(live_doc)) <= MEASURED_AVG_OBJ_SIZE["raw_weather"]

    hourly = {"time": [ts]}
    for var in bh.HOURLY_VARIABLES:
        hourly[var] = [live_payload["current"][var]]
    recent_docs = bh.build_documents(
        "Madrid",
        {
            "latitude": 40.4168,
            "longitude": -3.7038,
            "elevation": 667.0,
            "timezone": "Europe/Madrid",
            "utc_offset_seconds": 3600,
            "hourly": hourly,
        },
        source=bh.RECENT_SOURCE,
    )
    assert len(recent_docs) == 1
    assert len(bson.BSON.encode(recent_docs[0])) <= MEASURED_AVG_OBJ_SIZE["raw_weather"] + 16


def test_weather_features_is_the_largest_collection():
    """Names the primary axis driving Atlas M0 storage."""
    sizes = steady_state_bytes()
    assert max(sizes, key=sizes.get) == "weather_features"
    assert sizes["weather_features"] > sizes["raw_weather"]


def test_safety_margins_are_ordered_and_meaningful():
    assert 0.0 < STRICT_54_CITY_MARGIN < TARGET_HEADROOM_MARGIN < SAFETY_MARGIN < 1.0


# ---------------------------------------------------------------------------
# weather_features upsert invariant -- justifies treating it as a snapshot.
# ---------------------------------------------------------------------------


def _function_body(source: str, name: str) -> str:
    """Source of the top-level ``def name`` block (up to the next top-level def)."""
    start = source.index(f"def {name}(")
    tail = source[start:]
    following = re.search(r"\ndef ", tail[1:])
    return tail if following is None else tail[: following.start() + 1]


def test_weather_features_write_is_an_idempotent_upsert():
    """Upsert invariant: replace each doc by ``_id``, never drop the collection."""
    source = FEATURES_SOURCE.read_text(encoding="utf-8")
    plan = re.sub(r"\s+", "", _function_body(source, "feature_write_operations"))
    write = re.sub(r"\s+", "", _function_body(source, "write_features"))

    assert "ReplaceOne(" in plan
    assert '{"_id":' in plan
    assert "upsert=True)" in plan
    assert "bulk_write" in write
    assert "drop(" not in source
    assert "delete_many({})" not in source

    settings_source = PIPELINE_SETTINGS_SOURCE.read_text(encoding="utf-8")
    assert re.search(r'^FEATURES_COLLECTION = "weather_features"$', settings_source, re.MULTILINE)
    assert "settings.FEATURES_COLLECTION" in source
