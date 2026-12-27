"""Human promotion gate for the model registry (M5).

Every training run writes ``stage="staging"``; nothing is scored as production
until a human promotes it. This script is that gate:

    # promote the newest staging temperature model for horizon 1
    python scripts/promote_model.py --model-name temp_prediction_ --horizon 1

    # review all 10 (target, horizon) slots without writing
    python scripts/promote_model.py --all --dry-run

    # promote every passing slot across all 10 slots
    python scripts/promote_model.py --all

    # promote one exact document, overriding a soft quality gate with audit trail
    python scripts/promote_model.py --id 6512ab... --force --reason "seasonal regime change"

    # undo the last promote
    python scripts/promote_model.py --model-name temp_prediction_1h_ --rollback

Semantics:

- A promote sets ``stage="production"``, ``promoted_at`` (UTC), ``promoted_by``,
  and ``promotion_gates``. Any *other* production document in the same slot
  (same ``model_name`` prefix + ``horizon_hours``) becomes ``stage="superseded"``
  with ``superseded_at``/``superseded_by``. Nothing is ever deleted and
  ``weather_predictions`` is never touched.
- Hard loadability gates (``artifact_format == ARTIFACT_FORMAT``, present
  ``gridfs_file_id``, existing GridFS file) can never be bypassed, even with
  ``--force``, because ``pipeline.inference`` cannot load incompatible or
  missing artifacts.
- Champion-challenger quality gates (``min_test_samples``, ``positive_skill``,
  ``interval_calibration``, ``beats_incumbent``) block promotion unless
  ``--force --reason "..."`` is explicitly supplied.
- A rollback restores the most recently superseded loadable document in the
  selector back to production (clearing ``superseded_at``/``superseded_by``)
  and marks the current production document in that slot superseded.
- Slot peers are demoted *before* the target is promoted, so a crash between the
  two writes leaves zero production (inference falls back to staging) rather
  than two production documents.

The selector prefix comes from :mod:`pipeline.model_selection` -- the same
module ``inference.py`` uses -- so "what production means" has one definition.
"""

from __future__ import annotations

import argparse
import getpass
import math
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from gridfs import GridFS  # noqa: E402
from pymongo import MongoClient  # noqa: E402

from pipeline import model_selection as ms  # noqa: E402
from pipeline.settings import ARTIFACT_FORMAT, FEATURES_CONFIG  # noqa: E402

DEFAULT_DB = "weather_db"
SHADOW_COLLECTION = "model_shadow"

#: A horizon already present in the prefix ("temp_prediction_1h_", "..._12h_GBT").
_HORIZON_IN_NAME = re.compile(r"\d+h(?:_|$)")

#: Rollback candidate ordering: newest supersede first, then newest training run.
_ROLLBACK_SORT = [("superseded_at", -1), ("timestamp", -1)]

#: Minimum test rows required to trust a candidate's offline metrics.
MIN_TEST_SAMPLES = 200
#: Maximum allowed gap between empirical interval coverage and nominal level.
MAX_INTERVAL_CALIBRATION_ERROR = 0.12
#: Relative tolerance band for champion-vs-challenger primary metric comparison.
PROMOTION_NOISE_BAND = 0.01


class PromotionError(RuntimeError):
    """A refuse-to-act condition; ``main`` prints it and exits non-zero."""


@dataclass(frozen=True)
class GateResult:
    """Outcome of one promotion gate."""

    name: str
    passed: bool
    detail: str
    advisory: bool = False
    hard: bool = False

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "passed": self.passed,
            "detail": self.detail,
            "advisory": self.advisory,
            "hard": self.hard,
        }


# ---------------------------------------------------------------------------
# Actor / selector / clock helpers
# ---------------------------------------------------------------------------


def utcnow() -> datetime:
    """Timezone-aware UTC timestamp for ``promoted_at``/``superseded_at``."""
    return datetime.now(timezone.utc)


def resolve_actor() -> str:
    """Who is promoting: ``$GITHUB_ACTOR``, else the local user, else ``"unknown"``."""
    actor = os.getenv("GITHUB_ACTOR")
    if actor:
        return actor
    try:
        return getpass.getuser()
    except Exception:  # noqa: BLE001 - a missing passwd entry must not fail a promote
        return "unknown"


def resolve_prefix(model_name: str, horizon: int | None = None) -> str:
    """Turn ``--model-name`` (+ optional ``--horizon``) into a match prefix."""
    if horizon is None or _HORIZON_IN_NAME.search(model_name):
        return model_name
    separator = "" if model_name.endswith("_") else "_"
    return f"{model_name}{separator}{horizon}h_"


def _promotion_fields(
    actor: str,
    now: datetime,
    *,
    gates: list[GateResult] | None = None,
    force: bool = False,
    reason: str | None = None,
) -> dict:
    fields: dict = {
        "stage": ms.STAGE_PRODUCTION,
        "promoted_at": now,
        "promoted_by": actor,
    }
    if gates is not None:
        fields["promotion_gates"] = [gate.to_dict() for gate in gates]
    if reason and reason.strip():
        fields["promotion_reason"] = reason.strip()
    if force:
        fields["promotion_forced"] = True
    return fields


def _supersede_fields(actor: str, now: datetime, via: str = "promote") -> dict:
    """Stage-change fields for a superseded document."""
    return {
        "stage": ms.STAGE_SUPERSEDED,
        "superseded_at": now,
        "superseded_by": actor,
        "superseded_via": via,
    }


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


# ---------------------------------------------------------------------------
# Slot queries & promotion gates
# ---------------------------------------------------------------------------


#: Registry ``target`` -> the family segment of ``model_name``.
_FAMILY_BY_TARGET = {"temperature": "temp", "rain": "rain"}


def slot_prefix(doc: dict, fallback: str | None = None) -> str | None:
    """The family prefix a document occupies, e.g. ``temp_prediction_1h_``."""
    kind = _FAMILY_BY_TARGET.get(doc.get("target"))
    horizon = doc.get("horizon_hours")
    if kind is None or horizon is None:
        return fallback
    return f"{kind}_prediction_{horizon}h_"


def _production_in_slot(
    coll,
    target: dict,
    prefix: str | None,
) -> list[dict]:
    """Production documents that share *target*'s slot and must be superseded."""
    horizon = target.get("horizon_hours")
    query: dict = {
        "_id": {"$ne": target["_id"]},
        "stage": ms.STAGE_PRODUCTION,
    }
    if horizon is None:
        query["horizon_hours"] = {"$exists": False}
    else:
        query["horizon_hours"] = horizon
    slot = slot_prefix(target, prefix)
    if slot:
        query["model_name"] = {"$regex": f"^{re.escape(slot)}"}
    if target.get("target"):
        query["target"] = target["target"]
    return list(coll.find(query, sort=list(ms.SORT)))


def _rollback_candidates(prefix: str) -> dict:
    """Superseded documents a rollback may restore."""
    query = ms.prefix_query(prefix, ms.STAGE_SUPERSEDED)
    query["superseded_via"] = {"$ne": "rollback"}
    return query


def _require_loadable(doc: dict, fs=None) -> None:
    """Refuse a document whose artifact format is incompatible or missing in GridFS."""
    artifact_format = doc.get("artifact_format")
    if artifact_format != ARTIFACT_FORMAT:
        raise PromotionError(
            f"model_registry doc {doc.get('_id')} ('{doc.get('model_name')}') has "
            f"incompatible artifact_format={artifact_format!r} (expected {ARTIFACT_FORMAT!r}); "
            "refusing to put an unloadable model in production."
        )
    file_id = doc.get("gridfs_file_id")
    if not file_id:
        raise PromotionError(
            f"model_registry doc {doc.get('_id')} ('{doc.get('model_name')}') has no "
            "gridfs_file_id; refusing to put an unloadable model in production."
        )
    if fs is not None and not fs.exists(file_id):
        raise PromotionError(
            f"model_registry doc {doc.get('_id')} ('{doc.get('model_name')}') points at "
            f"GridFS file {file_id} that does not exist; refusing to promote a dead artifact."
        )


def _primary_metric(doc: dict, peer: dict | None = None) -> tuple[str, str, float | None]:
    """Return ``(metric_name, direction, value)`` for champion-challenger comparison."""
    metrics = doc.get("metrics") if isinstance(doc.get("metrics"), dict) else {}
    target = doc.get("target")
    if target == "rain":
        peer_metrics = (
            peer.get("metrics")
            if isinstance(peer, dict) and isinstance(peer.get("metrics"), dict)
            else {}
        )
        brier = _finite_number(metrics.get("brier"))
        peer_brier = _finite_number(peer_metrics.get("brier")) if peer is not None else brier
        if brier is not None and peer_brier is not None:
            return "brier", "lower", brier
        return "auc_pr", "higher", _finite_number(metrics.get("auc_pr"))
    return "rmse", "lower", _finite_number(metrics.get("rmse"))


def _interval_coverage(doc: dict) -> tuple[float | None, float]:
    """Extract empirical coverage and nominal level from ``calibration`` or ``interval``."""
    calibration = doc.get("calibration") if isinstance(doc.get("calibration"), dict) else {}
    interval = doc.get("interval") if isinstance(doc.get("interval"), dict) else {}
    level = _finite_number(calibration.get("level")) or _finite_number(interval.get("level")) or 0.8
    for raw in (
        calibration.get("coverage"),
        calibration.get("test_coverage"),
        interval.get("test_coverage"),
        interval.get("coverage"),
    ):
        cov = _finite_number(raw)
        if cov is not None:
            return cov, level
    return None, level


def _lookup_shadow(db, incumbent: dict | None, candidate: dict) -> dict | None:
    """Return the latest ``model_shadow`` doc comparing *incumbent* and *candidate*, if any."""
    if incumbent is None or incumbent.get("_id") is None or candidate.get("_id") is None:
        return None
    try:
        return db[SHADOW_COLLECTION].find_one({"_id": f"{incumbent['_id']}_{candidate['_id']}"})
    except Exception:  # noqa: BLE001 - advisory lookup must not break promotion
        return None


def evaluate_promotion_gates(
    candidate: dict,
    incumbent: dict | None = None,
    *,
    fs=None,
    shadow: dict | None = None,
    min_test_samples: int = MIN_TEST_SAMPLES,
) -> list[GateResult]:
    """Evaluate hard loadability, quality, and advisory gates for *candidate*."""
    gates: list[GateResult] = []
    metrics = candidate.get("metrics") if isinstance(candidate.get("metrics"), dict) else {}

    # 1. Hard gate: artifact_format compatibility.
    fmt = candidate.get("artifact_format")
    gates.append(
        GateResult(
            name="artifact_format",
            passed=(fmt == ARTIFACT_FORMAT),
            detail=f"format={fmt!r} (expected {ARTIFACT_FORMAT!r})",
            hard=True,
        )
    )

    # 2. Hard gate: GridFS artifact presence.
    file_id = candidate.get("gridfs_file_id")
    if not file_id:
        gates.append(
            GateResult(
                name="artifact_exists",
                passed=False,
                detail="missing gridfs_file_id",
                hard=True,
            )
        )
    elif fs is not None and not fs.exists(file_id):
        gates.append(
            GateResult(
                name="artifact_exists",
                passed=False,
                detail=f"GridFS file {file_id} not found",
                hard=True,
            )
        )
    else:
        gates.append(
            GateResult(
                name="artifact_exists",
                passed=True,
                detail=f"gridfs_file_id={file_id}",
                hard=True,
            )
        )

    # 3. Minimum held-out test samples.
    n_test = _finite_number(metrics.get("n_test"))
    if n_test is None:
        gates.append(
            GateResult(
                name="min_test_samples",
                passed=False,
                detail=f"metrics.n_test missing (min {min_test_samples})",
            )
        )
    else:
        gates.append(
            GateResult(
                name="min_test_samples",
                passed=(n_test >= min_test_samples),
                detail=f"n_test={int(n_test)} (min {min_test_samples})",
            )
        )

    # 4. Positive skill against naive reference forecast.
    skill = _finite_number(metrics.get("skill_score"))
    if skill is None:
        gates.append(
            GateResult(
                name="positive_skill",
                passed=False,
                detail="metrics.skill_score missing",
            )
        )
    else:
        gates.append(
            GateResult(
                name="positive_skill",
                passed=(skill > 0.0),
                detail=f"skill_score={skill:.4f} (must be > 0)",
            )
        )

    # 5. Out-of-sample interval calibration (temperature models).
    if candidate.get("target") == "temperature":
        coverage, level = _interval_coverage(candidate)
        if coverage is None:
            gates.append(
                GateResult(
                    name="interval_calibration",
                    passed=True,
                    detail="no interval coverage recorded",
                )
            )
        else:
            err = abs(coverage - level)
            gates.append(
                GateResult(
                    name="interval_calibration",
                    passed=(err <= MAX_INTERVAL_CALIBRATION_ERROR),
                    detail=(
                        f"coverage={coverage:.3f} vs nominal {level:.2f} "
                        f"(|err|={err:.3f} <= {MAX_INTERVAL_CALIBRATION_ERROR:.2f})"
                    ),
                )
            )

    # 6. Champion-vs-challenger comparison when an incumbent exists.
    if incumbent is not None and incumbent.get("_id") != candidate.get("_id"):
        cand_ref = candidate.get("skill_reference")
        inc_ref = incumbent.get("skill_reference")
        if cand_ref and inc_ref and cand_ref != inc_ref:
            gates.append(
                GateResult(
                    name="beats_incumbent",
                    passed=True,
                    detail=f"skill_reference changed ({inc_ref!r} -> {cand_ref!r})",
                )
            )
        else:
            metric_name, direction, cand_val = _primary_metric(candidate, incumbent)
            _, _, inc_val = _primary_metric(incumbent, candidate)
            if cand_val is None or inc_val is None:
                gates.append(
                    GateResult(
                        name="beats_incumbent",
                        passed=True,
                        detail=f"{metric_name} unavailable for direct comparison",
                    )
                )
            else:
                if direction == "lower":
                    ceiling = inc_val * (1.0 + PROMOTION_NOISE_BAND) if inc_val > 0 else inc_val
                    ok = cand_val <= ceiling
                else:
                    floor = inc_val * (1.0 - PROMOTION_NOISE_BAND) if inc_val > 0 else inc_val
                    ok = cand_val >= floor
                rel = (cand_val - inc_val) / abs(inc_val) if inc_val else 0.0
                gates.append(
                    GateResult(
                        name="beats_incumbent",
                        passed=ok,
                        detail=(
                            f"{metric_name}={cand_val:.4f} vs incumbent "
                            f"{inc_val:.4f} ({rel:+.1%})"
                        ),
                    )
                )

    # 7. Advisory: live shadow A/B disagreement when recorded.
    if isinstance(shadow, dict):
        n_samples = shadow.get("n_samples", 0)
        delta_parts = []
        temp_delta = _finite_number(shadow.get("temp_abs_delta_mean"))
        if temp_delta is not None:
            delta_parts.append(f"temp_abs_delta_mean={temp_delta:.3f}")
        rain_delta = _finite_number(shadow.get("rain_prob_delta_mean"))
        if rain_delta is not None:
            delta_parts.append(f"rain_prob_delta_mean={rain_delta:.3f}")
        disagree = _finite_number(shadow.get("rain_disagreement_rate"))
        if disagree is not None:
            delta_parts.append(f"rain_disagreement={disagree:.3f}")
        detail = f"n_samples={n_samples}" + (", " + ", ".join(delta_parts) if delta_parts else "")
        gates.append(
            GateResult(
                name="shadow_disagreement",
                passed=True,
                detail=detail,
                advisory=True,
            )
        )

    return gates


# ---------------------------------------------------------------------------
# Promote / rollback
# ---------------------------------------------------------------------------


def _record(doc: dict, before: str | None, after: str) -> dict:
    return {
        "model_name": doc.get("model_name"),
        "version": doc.get("version"),
        "stage_before": before,
        "stage_after": after,
    }


def _check_force_reason(force: bool, reason: str | None) -> None:
    if force and not (reason or "").strip():
        raise PromotionError(
            "--force requires a non-empty --reason explaining why promotion gates were overridden."
        )


def promote(
    db,
    *,
    prefix: str | None = None,
    doc_id=None,
    actor: str | None = None,
    now: datetime | None = None,
    dry_run: bool = False,
    fs=None,
    force: bool = False,
    reason: str | None = None,
    min_test_samples: int = MIN_TEST_SAMPLES,
) -> dict:
    """Promote one registry document to production and supersede its slot peers.

    Returns ``{"rows": [...], "target": doc, "changed": bool, "dry_run": bool,
    "gates": [...]}``; raises :class:`PromotionError` when nothing matches,
    the target is unloadable, or a blocking quality gate fails without
    ``force=True`` and a non-empty ``reason``.
    """
    _check_force_reason(force, reason)
    coll = ms.registry_collection(db)
    actor = actor or resolve_actor()
    now = now or utcnow()

    if doc_id is not None:
        target = coll.find_one({"_id": doc_id})
        if target is None:
            raise PromotionError(f"No model_registry document with _id={doc_id}.")
        _require_loadable(target, fs)
    else:
        if not prefix:
            raise PromotionError("A --model-name prefix or an --id is required.")
        incumbent = ms.production_entry(db, prefix)
        candidate = ms.newest_matching(db, prefix, ms.STAGE_STAGING)
        if candidate is None and incumbent is None:
            raise PromotionError(
                f"No staging model matches prefix '{prefix}'. "
                "Train one first (python -m pipeline.train) or pass --id."
            )
        incumbent_ts = incumbent.get("timestamp") if incumbent is not None else None
        candidate_ts = candidate.get("timestamp") if candidate is not None else None
        if candidate is None or (
            incumbent_ts is not None and candidate_ts is not None and incumbent_ts >= candidate_ts
        ):
            target = incumbent if incumbent is not None else candidate
            return {
                "rows": [_record(target, target.get("stage"), target.get("stage"))],
                "target": target,
                "changed": False,
                "dry_run": dry_run,
                "action": "promote",
                "actor": actor,
                "noop": "already production",
                "gates": [],
            }
        target = candidate
        _require_loadable(target, fs)

    peers = _production_in_slot(coll, target, prefix)
    rows = []
    if target.get("stage") != ms.STAGE_PRODUCTION:
        rows.append(_record(target, target.get("stage"), ms.STAGE_PRODUCTION))
    else:
        # Idempotent re-run: keep the original promoted_at/promoted_by.
        rows.append(_record(target, ms.STAGE_PRODUCTION, ms.STAGE_PRODUCTION))
    rows.extend(_record(peer, peer.get("stage"), ms.STAGE_SUPERSEDED) for peer in peers)

    changed = target.get("stage") != ms.STAGE_PRODUCTION or bool(peers)
    gates: list[GateResult] = []
    if target.get("stage") != ms.STAGE_PRODUCTION:
        slot_incumbent = peers[0] if peers else None
        shadow = _lookup_shadow(db, slot_incumbent, target)
        gates = evaluate_promotion_gates(
            target,
            incumbent=slot_incumbent,
            fs=fs,
            shadow=shadow,
            min_test_samples=min_test_samples,
        )
        blocking = [g for g in gates if not g.passed and not g.advisory]
        if blocking:
            hard_failed = [g for g in blocking if g.hard]
            if hard_failed or not force:
                summary = "; ".join(f"{g.name} ({g.detail})" for g in blocking)
                hint = (
                    ""
                    if hard_failed
                    else ' Pass --force --reason "..." to override soft quality gates.'
                )
                raise PromotionError(
                    f"Promotion gates failed for '{target.get('model_name')}': {summary}.{hint}"
                )

    if not dry_run:
        # Demote peers BEFORE promoting the target: a crash in between leaves
        # zero production (staging fallback) instead of two production docs.
        for peer in peers:
            coll.update_one({"_id": peer["_id"]}, {"$set": _supersede_fields(actor, now)})
        if target.get("stage") != ms.STAGE_PRODUCTION:
            coll.update_one(
                {"_id": target["_id"]},
                {
                    "$set": _promotion_fields(
                        actor,
                        now,
                        gates=gates,
                        force=force,
                        reason=reason,
                    )
                },
            )

    return {
        "rows": rows,
        "target": target,
        "changed": changed,
        "dry_run": dry_run,
        "action": "promote",
        "actor": actor,
        "gates": [g.to_dict() for g in gates],
    }


def _discover_slots(db) -> list[tuple[str, int]]:
    """All configured ``(target, horizon)`` slots plus any active slots in Mongo."""
    slots: set[tuple[str, int]] = {
        (target, int(horizon))
        for target in _FAMILY_BY_TARGET
        for horizon in FEATURES_CONFIG["target_horizons"]
    }
    coll = ms.registry_collection(db)
    for doc in coll.find({}):
        target = doc.get("target")
        horizon = doc.get("horizon_hours")
        if (
            target in _FAMILY_BY_TARGET
            and isinstance(horizon, int)
            and not isinstance(horizon, bool)
        ):
            slots.add((target, horizon))
    return sorted(slots, key=lambda item: (item[0], item[1]))


def _format_metric_cell(doc: dict | None, peer: dict | None = None) -> str:
    if doc is None:
        return "-"
    metric_name, _direction, value = _primary_metric(doc, peer)
    if value is None:
        return f"{metric_name}=n/a"
    return f"{metric_name}={value:.4f}"


def promote_all(
    db,
    *,
    actor: str | None = None,
    now: datetime | None = None,
    dry_run: bool = False,
    fs=None,
    force: bool = False,
    reason: str | None = None,
    min_test_samples: int = MIN_TEST_SAMPLES,
) -> dict:
    """Review and promote all ``(target, horizon)`` slots through champion-challenger gates."""
    _check_force_reason(force, reason)
    actor = actor or resolve_actor()
    now = now or utcnow()

    slot_rows: list[dict] = []
    promoted_count = 0
    held_count = 0
    noop_count = 0
    empty_count = 0

    for target_kind, horizon in _discover_slots(db):
        prefix = f"{_FAMILY_BY_TARGET[target_kind]}_prediction_{horizon}h_"
        slot_label = f"{target_kind} {horizon}h"
        incumbent = ms.production_entry(db, prefix)
        candidate = ms.newest_matching(db, prefix, ms.STAGE_STAGING)

        if candidate is None and incumbent is None:
            empty_count += 1
            slot_rows.append(
                {
                    "slot": slot_label,
                    "verdict": "EMPTY",
                    "candidate": "-",
                    "candidate_metric": "-",
                    "incumbent_metric": "-",
                    "gates": "no models",
                }
            )
            continue

        incumbent_ts = incumbent.get("timestamp") if incumbent is not None else None
        candidate_ts = candidate.get("timestamp") if candidate is not None else None
        if candidate is None or (
            incumbent_ts is not None and candidate_ts is not None and incumbent_ts >= candidate_ts
        ):
            noop_count += 1
            slot_rows.append(
                {
                    "slot": slot_label,
                    "verdict": "NOOP",
                    "candidate": (incumbent or candidate or {}).get("model_name", "unknown"),
                    "candidate_metric": _format_metric_cell(incumbent),
                    "incumbent_metric": _format_metric_cell(incumbent),
                    "gates": "already production",
                }
            )
            continue

        shadow = _lookup_shadow(db, incumbent, candidate)
        gates = evaluate_promotion_gates(
            candidate,
            incumbent=incumbent,
            fs=fs,
            shadow=shadow,
            min_test_samples=min_test_samples,
        )
        hard_failed = [g for g in gates if not g.passed and g.hard]
        soft_failed = [g for g in gates if not g.passed and not g.hard and not g.advisory]

        if hard_failed or (soft_failed and not force):
            held_count += 1
            failed_names = ", ".join(g.name for g in (hard_failed + soft_failed))
            slot_rows.append(
                {
                    "slot": slot_label,
                    "verdict": "HOLD",
                    "candidate": candidate.get("model_name", "unknown"),
                    "candidate_metric": _format_metric_cell(candidate, incumbent),
                    "incumbent_metric": _format_metric_cell(incumbent, candidate),
                    "gates": f"FAIL: {failed_names}",
                }
            )
            continue

        promote(
            db,
            doc_id=candidate["_id"],
            actor=actor,
            now=now,
            dry_run=dry_run,
            fs=fs,
            force=force,
            reason=reason,
            min_test_samples=min_test_samples,
        )
        promoted_count += 1
        verdict = "FORCE" if soft_failed else "PASS"
        gate_note = (
            f"forced ({', '.join(g.name for g in soft_failed)})"
            if soft_failed
            else "all gates passed"
        )
        slot_rows.append(
            {
                "slot": slot_label,
                "verdict": verdict,
                "candidate": candidate.get("model_name", "unknown"),
                "candidate_metric": _format_metric_cell(candidate, incumbent),
                "incumbent_metric": _format_metric_cell(incumbent, candidate),
                "gates": gate_note,
            }
        )

    return {
        "action": "promote-all",
        "actor": actor,
        "dry_run": dry_run,
        "slots": slot_rows,
        "promoted": promoted_count,
        "held": held_count,
        "noop": noop_count,
        "empty": empty_count,
        "changed": promoted_count > 0,
    }


def rollback(
    db,
    *,
    prefix: str | None = None,
    doc_id=None,
    actor: str | None = None,
    now: datetime | None = None,
    dry_run: bool = False,
    fs=None,
) -> dict:
    """Restore the most recently superseded document in the slot to production.

    Raises :class:`PromotionError` when there is no candidate to restore or the
    candidate is unloadable.
    """
    coll = ms.registry_collection(db)
    actor = actor or resolve_actor()
    now = now or utcnow()

    if doc_id is not None:
        target = coll.find_one({"_id": doc_id})
        if target is None:
            raise PromotionError(f"No model_registry document with _id={doc_id}.")
        if target.get("stage") != ms.STAGE_SUPERSEDED:
            raise PromotionError(
                f"model_registry doc {doc_id} is stage='{target.get('stage')}', not "
                "'superseded'; nothing to roll back to."
            )
    else:
        if not prefix:
            raise PromotionError("A --model-name prefix or an --id is required.")
        target = coll.find_one(
            _rollback_candidates(prefix),
            sort=list(_ROLLBACK_SORT),
        )
        if target is None:
            raise PromotionError(
                f"No superseded model matches prefix '{prefix}'; nothing to roll back to."
            )

    _require_loadable(target, fs)

    peers = _production_in_slot(coll, target, prefix)
    rows = [_record(target, target.get("stage"), ms.STAGE_PRODUCTION)]
    rows.extend(_record(peer, peer.get("stage"), ms.STAGE_SUPERSEDED) for peer in peers)

    if not dry_run:
        # Same ordering rule as promote: never leave two production docs behind a
        # crash partway through the stage flip.
        for peer in peers:
            coll.update_one(
                {"_id": peer["_id"]},
                {"$set": _supersede_fields(actor, now, via="rollback")},
            )
        coll.update_one(
            {"_id": target["_id"]},
            {
                "$set": _promotion_fields(actor, now),
                # A restored model is not superseded any more; dropping the stale
                # audit fields keeps "one stage per doc" honest.
                "$unset": {"superseded_at": "", "superseded_by": ""},
            },
        )

    return {
        "rows": rows,
        "target": target,
        "changed": True,
        "dry_run": dry_run,
        "action": "rollback",
        "actor": actor,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def format_table(rows: list[dict]) -> str:
    """Compact one-line-per-model before/after table."""
    if not rows:
        return "(no changes)"
    headers = ("model_name", "version", "stage_before", "stage_after")
    cells = [
        (
            str(row.get("model_name") or "unknown"),
            str(row.get("version") or "unknown"),
            str(row.get("stage_before") or "none"),
            str(row.get("stage_after") or "none"),
        )
        for row in rows
    ]
    widths = [
        max(len(header), *(len(cell[i]) for cell in cells)) for i, header in enumerate(headers)
    ]
    lines = [
        "  ".join(header.ljust(widths[i]) for i, header in enumerate(headers)),
        "  ".join("-" * width for width in widths),
    ]
    lines.extend("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)) for row in cells)
    return "\n".join(lines)


def format_all_table(slots: list[dict]) -> str:
    """Structured Champion-vs-Challenger table for ``--all`` batch review."""
    if not slots:
        return "(no slots)"
    headers = ("slot", "verdict", "candidate", "candidate_metric", "incumbent_metric", "gates")
    cells = [tuple(str(row.get(key) or "-") for key in headers) for row in slots]
    widths = [
        max(len(header), *(len(cell[i]) for cell in cells)) for i, header in enumerate(headers)
    ]
    lines = [
        "  ".join(header.ljust(widths[i]) for i, header in enumerate(headers)),
        "  ".join("-" * width for width in widths),
    ]
    lines.extend("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)) for row in cells)
    return "\n".join(lines)


def _parse_object_id(raw: str | None):
    """CLI ``--id`` -> ``ObjectId`` (``None`` when absent); clear error otherwise."""
    if not raw:
        return None
    from bson import ObjectId

    try:
        return ObjectId(raw)
    except Exception as exc:  # noqa: BLE001 - invalid ids are user input, not faults
        raise PromotionError(f"--id '{raw}' is not a valid ObjectId: {exc}")


def _mongo_uri(cli_value: str | None) -> str:
    uri = cli_value or os.getenv("MONGO_URI") or os.getenv("MONGO_URL")
    if not uri:
        raise PromotionError("MONGO_URI is not set (or pass --mongo-uri).")
    return uri


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Promote (or roll back) a model_registry document in the M5 lifecycle."
    )
    parser.add_argument(
        "--model-name",
        help="Model name prefix or full name, e.g. temp_prediction_1h_. "
        "Required unless --id or --all is given.",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        help="Narrow to {prefix}{horizon}h_ when the prefix names no horizon.",
    )
    parser.add_argument("--id", dest="doc_id", help="Target one model_registry ObjectId.")
    parser.add_argument(
        "--all",
        dest="promote_all_slots",
        action="store_true",
        help="Review/promote all (target, horizon) slots through champion-challenger gates.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print the plan, write nothing.")
    parser.add_argument(
        "--rollback",
        action="store_true",
        help="Restore the most recently superseded model in the selector.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Override failed soft quality gates (requires --reason; "
            "never bypasses artifact checks)."
        ),
    )
    parser.add_argument(
        "--reason",
        help="Audit reason persisted on the promoted doc (required with --force).",
    )
    parser.add_argument(
        "--min-test-samples",
        type=int,
        default=MIN_TEST_SAMPLES,
        help=(
            f"Minimum metrics.n_test required by the sample-size gate "
            f"(default {MIN_TEST_SAMPLES})."
        ),
    )
    parser.add_argument("--mongo-uri", dest="mongo_uri", help="Defaults to $MONGO_URI/$MONGO_URL.")
    parser.add_argument("--db", default=DEFAULT_DB, help=f"Mongo database (default {DEFAULT_DB}).")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.promote_all_slots:
        if args.model_name or args.doc_id or args.rollback:
            parser.error("--all cannot be combined with --model-name, --id, or --rollback.")
    elif not args.model_name and not args.doc_id:
        parser.error("--model-name is required unless --id or --all is given.")

    try:
        doc_id = _parse_object_id(args.doc_id)
        uri = _mongo_uri(args.mongo_uri)

        client = MongoClient(uri)
        try:
            db = client[args.db]
            if args.promote_all_slots:
                result = promote_all(
                    db,
                    dry_run=args.dry_run,
                    fs=GridFS(db),
                    force=args.force,
                    reason=args.reason,
                    min_test_samples=args.min_test_samples,
                )
            elif args.rollback:
                prefix = resolve_prefix(args.model_name, args.horizon) if args.model_name else None
                result = rollback(
                    db,
                    prefix=prefix,
                    doc_id=doc_id,
                    dry_run=args.dry_run,
                    fs=GridFS(db),
                )
            else:
                prefix = resolve_prefix(args.model_name, args.horizon) if args.model_name else None
                result = promote(
                    db,
                    prefix=prefix,
                    doc_id=doc_id,
                    dry_run=args.dry_run,
                    fs=GridFS(db),
                    force=args.force,
                    reason=args.reason,
                    min_test_samples=args.min_test_samples,
                )
        finally:
            client.close()

    except PromotionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if result["action"] == "promote-all":
        verb = "promote-all" + (" (dry run)" if result["dry_run"] else "")
        print(
            f"{verb} by {result['actor']}: "
            f"promoted={result['promoted']}, held={result['held']}, "
            f"noop={result['noop']}, empty={result['empty']}"
        )
        print(format_all_table(result["slots"]))
        if not result["dry_run"] and (
            result["held"] > 0 or (result["promoted"] == 0 and result["noop"] == 0)
        ):
            return 1
        return 0

    verb = result["action"] + (" (dry run)" if result["dry_run"] else "")
    if result.get("noop"):
        target = result.get("target") or {}
        print(
            f"{verb}: '{target.get('model_name')}' (version {target.get('version')}) "
            f"is already production, nothing to do by {result['actor']}"
        )
    else:
        print(
            f"{verb} by {result['actor']}" + ("" if result["changed"] else " -- nothing to change")
        )
    print(format_table(result["rows"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
