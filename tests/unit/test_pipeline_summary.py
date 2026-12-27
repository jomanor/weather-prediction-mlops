"""M4 drift summary from ``scripts/pipeline_summary.py``.

Covers the pure helpers only: the summary must never fail the pipeline, so a
legacy registry doc without ``diagnostics`` is skipped, non-finite PSI values
are ignored, and the top drifting features are listed per model. The actionable
``::warning`` fires only when a model's test ``skill_score`` is at or below the
persistence baseline (``SKILL_SCORE_WARN_THRESHOLD = 0.0``) — not on PSI, whose
equal-width ``pressure`` value saturates at ~0.51 for every model.
"""

from __future__ import annotations

import math
import sys
from datetime import datetime, timezone

from tests.conftest import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts"))

import pipeline_summary as ps  # noqa: E402


def _model(**overrides):
    doc = {
        "model_type": "GradientBoostedTrees",
        "target": "temperature",
        "horizon_hours": 1,
        "model_name": "temp_prediction_1h_GradientBoostedTrees",
        "metrics": {"skill_score": 0.4},
        "diagnostics": {
            "drift_psi": {
                "pressure": 0.51,
                "temperature": 0.26,
                "specific_humidity": 0.18,
                "humidity": 0.07,
                "wind_speed": 0.06,
                "precipitation": 0.02,
            }
        },
    }
    doc.update(overrides)
    return doc


# ---------------------------------------------------------------------------
# _finite_drift / max_drift_psi
# ---------------------------------------------------------------------------


def test_max_drift_psi_is_the_max_finite_value():
    assert ps.max_drift_psi(_model()) == 0.51


def test_max_drift_psi_skips_missing_and_malformed_diagnostics():
    assert ps.max_drift_psi({}) is None
    assert ps.max_drift_psi({"diagnostics": None}) is None
    assert ps.max_drift_psi({"diagnostics": "nope"}) is None
    assert ps.max_drift_psi({"diagnostics": {}}) is None
    assert ps.max_drift_psi({"diagnostics": {"drift_psi": {}}}) is None
    assert ps.max_drift_psi({"diagnostics": {"drift_psi": None}}) is None
    assert ps.max_drift_psi(None) is None


def test_max_drift_psi_ignores_non_finite_and_boolean_values():
    doc = {
        "diagnostics": {
            "drift_psi": {
                "temperature": None,
                "humidity": float("nan"),
                "pressure": float("inf"),
                "wind_speed": True,  # bool is an int subclass; not a PSI
                "ok": 0.2,
            }
        }
    }
    assert ps.max_drift_psi(doc) == 0.2
    # A float('nan') would poison max(); assert it did not leak through.
    assert not math.isnan(ps.max_drift_psi(doc))


# ---------------------------------------------------------------------------
# top_drift_features
# ---------------------------------------------------------------------------


def test_top_drift_features_orders_descending_and_truncates():
    doc = _model(diagnostics={"drift_psi": {"a": 0.1, "b": 0.5, "c": 0.3, "d": 0.9, "e": 0.7}})
    assert ps.top_drift_features(doc, n=3) == [("d", 0.9), ("e", 0.7), ("b", 0.5)]


def test_top_drift_features_skips_non_finite_and_boolean():
    doc = _model(
        diagnostics={"drift_psi": {"a": float("nan"), "b": True, "c": 0.2, "d": float("inf")}}
    )
    assert ps.top_drift_features(doc) == [("c", 0.2)]


def test_top_drift_features_empty_for_legacy_or_missing_diagnostics():
    assert ps.top_drift_features({}) == []
    assert ps.top_drift_features({"diagnostics": {"drift_psi": {}}}) == []
    assert ps.top_drift_features(_model(diagnostics={"drift_psi": {"p": None}})) == []


# ---------------------------------------------------------------------------
# skill_score
# ---------------------------------------------------------------------------


def test_skill_score_returns_finite_value():
    assert ps.skill_score(_model()) == 0.4


def test_skill_score_none_when_absent_malformed_or_non_finite():
    assert ps.skill_score({}) is None
    assert ps.skill_score({"metrics": None}) is None
    assert ps.skill_score({"metrics": {}}) is None
    assert ps.skill_score(_model(metrics={"skill_score": None})) is None
    assert ps.skill_score(_model(metrics={"skill_score": float("nan")})) is None
    assert ps.skill_score(_model(metrics={"skill_score": True})) is None


# ---------------------------------------------------------------------------
# drift_report
# ---------------------------------------------------------------------------


def test_drift_report_lists_top_features_and_no_warning_when_healthy():
    lines, warning = ps.drift_report([_model()])
    assert lines[0] == "- `model_registry` drift: 1 model(s) scored"
    assert any("temperature 1h (GradientBoostedTrees)" in line for line in lines)
    assert any("pressure=0.510" in line for line in lines)
    assert any("specific_humidity=0.180" in line for line in lines)
    assert warning is None


def test_drift_report_warns_when_skill_at_or_below_persistence_baseline():
    degrading = _model(target="temperature", horizon_hours=24, metrics={"skill_score": -0.1056})
    lines, warning = ps.drift_report([_model(), degrading])
    assert "2 model(s) scored" in lines[0]
    assert warning is not None
    assert "temperature 24h (GradientBoostedTrees)" in warning
    assert "skill_score=-0.106" in warning
    assert any("skill warning" in line for line in lines)


def test_drift_report_warns_at_exactly_the_threshold():
    # skill_score == 0.0 means "no better than persistence" -> still actionable.
    at_baseline = _model(metrics={"skill_score": 0.0})
    _, warning = ps.drift_report([at_baseline])
    assert warning is not None


def test_drift_report_does_not_warn_when_skill_is_positive():
    healthy = _model(metrics={"skill_score": 0.0001})
    _, warning = ps.drift_report([healthy])
    assert warning is None


def test_drift_report_skips_legacy_docs_and_reports_zero_scored():
    lines, warning = ps.drift_report([{"model_name": "legacy"}])
    assert lines == ["- `model_registry` drift: 0 model(s) scored"]
    assert warning is None


def test_drift_report_is_empty_but_complete():
    lines, warning = ps.drift_report([])
    assert lines == ["- `model_registry` drift: 0 model(s) scored"]
    assert warning is None


# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------


def test_threshold_constants():
    """The warn trigger is skill at/below the persistence baseline; PSI is
    informational only (top-features count), never a warning."""
    assert ps.SKILL_SCORE_WARN_THRESHOLD == 0.0
    assert ps.TOP_DRIFT_FEATURES == 3
    assert not hasattr(ps, "DRIFT_PSI_WARN_THRESHOLD")


# ---------------------------------------------------------------------------
# Prediction coverage (2026-10-30: 1 of 15 cities scored, silently)
# ---------------------------------------------------------------------------


def test_coverage_warning_threshold_is_ninety_percent():
    """Imported from the shared module, not a local copy (audit finding 5)."""
    from app.core import thresholds

    assert ps.PREDICTION_COVERAGE_WARN_RATIO is thresholds.PREDICTION_COVERAGE_WARN_RATIO
    assert ps.PREDICTION_COVERAGE_WARN_RATIO == 0.9
    assert ps.SKILL_SCORE_WARN_THRESHOLD is thresholds.SKILL_SCORE_ADVISORY_AT_OR_BELOW


def test_coverage_warning_fires_when_one_of_fifteen_cities_is_scored():
    body = ps.coverage_warning(1, 15)
    assert body is not None
    assert "prediction coverage 1/15 cities (7%)" in body


def test_coverage_warning_is_silent_at_and_above_ninety_percent():
    assert ps.coverage_warning(15, 15) is None
    assert ps.coverage_warning(9, 10) is None  # exactly 90 %
    assert ps.coverage_warning(14, 15) is None


def test_coverage_warning_fires_just_below_ninety_percent():
    assert ps.coverage_warning(8, 10) is not None
    assert ps.coverage_warning(13, 15) is not None


def test_coverage_warning_is_silent_when_no_cities_are_known():
    # An empty/fresh weather_features must not produce a false alarm.
    assert ps.coverage_warning(0, 0) is None


def _coverage_db(rows, cities):
    """mongomock db with ``rows`` predictions and ``cities`` featured stations."""
    import mongomock

    db = mongomock.MongoClient().weather_db
    if rows:
        db.weather_predictions.insert_many(rows)
    for city in cities:
        db.weather_features.insert_one(
            {"city": city, "timestamp": datetime(2026, 10, 30, 9, tzinfo=timezone.utc)}
        )
    return db


class TestPredictionCoverageSection:
    def test_rows_and_cities_are_reported_per_horizon(self):
        rows = [
            {"city": "Madrid", "horizon_hours": 1, "source_timestamp": datetime(2026, 10, 30, 9)},
            {"city": "Valencia", "horizon_hours": 1, "source_timestamp": datetime(2026, 10, 30, 9)},
            {"city": "Madrid", "horizon_hours": 3, "source_timestamp": datetime(2026, 10, 29, 15)},
        ]
        db = _coverage_db(rows, ["Madrid", "Valencia"])

        stats = ps.prediction_horizon_stats(db)
        assert sorted(stats) == [1, 3]
        assert stats[1]["rows"] == 2 and stats[1]["cities"] == 2
        assert stats[1]["cities_at_newest"] == 2
        assert stats[3]["rows"] == 1 and stats[3]["cities"] == 1

        lines = ps.prediction_coverage_lines(stats, ps.available_cities(db))
        joined = "\n".join(lines)
        assert "1h 2 rows / 2 cities" in joined
        assert "3h 1 rows / 1 cities" in joined
        assert "oldest source_timestamp 2026-10-29T15:00:00Z" in joined
        assert "coverage: 1/2 cities (50%)" in joined

    def test_newest_batch_coverage_is_what_collapses(self):
        """History keeps 15 cities while the newest batch holds one: a lifetime
        city count would hide the incident, ``cities_at_newest`` does not."""
        rows = [
            {"city": f"City{index}", "horizon_hours": 1, "source_timestamp": datetime(2026, 10, 29)}
            for index in range(15)
        ] + [
            {"city": "Pasadena", "horizon_hours": 1, "source_timestamp": datetime(2026, 9, 25)},
        ]
        db = _coverage_db(rows, [f"City{index}" for index in range(15)])

        stats = ps.prediction_horizon_stats(db)
        assert stats[1]["cities"] == 16  # lifetime rows still name 16 cities
        assert stats[1]["cities_at_newest"] == 15

    def test_empty_predictions_report_no_rows_without_warning(self):
        db = _coverage_db([], ["Madrid"])
        stats = ps.prediction_horizon_stats(db)
        assert stats == {}
        assert ps.prediction_coverage_lines(stats, 1) == [
            "- `weather_predictions` coverage: no prediction rows"
        ]

    def test_aggregation_failure_is_swallowed(self):
        class _Boom:
            def __getitem__(self, _name):
                raise RuntimeError("atlas unavailable")

        assert ps.prediction_horizon_stats(_Boom()) == {}
        assert ps.available_cities(_Boom()) == 0

    def test_summary_emits_the_coverage_warning_only_below_ninety_percent(self):
        """Full coverage: no warning. One of fifteen cities: ``::warning``."""
        cities = [f"City{index}" for index in range(15)]
        full = ps.summary_and_warnings(
            _coverage_db(
                [
                    {
                        "city": city,
                        "horizon_hours": 1,
                        "source_timestamp": datetime(2026, 10, 30, 9),
                    }
                    for city in cities
                ],
                cities,
            )
        )
        full_lines, full_warnings = full
        assert not any(title == "Prediction coverage" for title, _ in full_warnings)
        assert any("coverage: 15/15 cities (100%)" in line for line in full_lines)

        partial = ps.summary_and_warnings(
            _coverage_db(
                [
                    {
                        "city": "Pasadena",
                        "horizon_hours": 1,
                        "source_timestamp": datetime(2026, 9, 25),
                    }
                ],
                cities,
            )
        )
        partial_lines, partial_warnings = partial
        titles = [title for title, _ in partial_warnings]
        assert "Prediction coverage" in titles
        body = dict(partial_warnings)["Prediction coverage"]
        assert "1/15 cities (7%)" in body
        # Existing sections are intact.
        assert any(line.startswith("- `weather_features`:") for line in partial_lines)
        assert any(line.startswith("- `model_registry`") for line in partial_lines)
        assert any(line.startswith("- `weather_predictions`") for line in partial_lines)

    def test_summary_warning_starts_below_ninety_percent_not_below_fifty(self):
        """13 of 15 cities (87 %) must warn: pins the 90 % boundary end to end."""
        cities = [f"City{index}" for index in range(15)]
        _, warnings = ps.summary_and_warnings(
            _coverage_db(
                [
                    {
                        "city": city,
                        "horizon_hours": 1,
                        "source_timestamp": datetime(2026, 10, 30, 9),
                    }
                    for city in cities[:13]
                ],
                cities,
            )
        )
        assert "Prediction coverage" in [title for title, _ in warnings]

    def test_main_prints_the_annotation_on_stderr_only(self, capsys, monkeypatch):
        import mongomock

        cities = [f"City{index}" for index in range(15)]
        db = _coverage_db(
            [{"city": "Pasadena", "horizon_hours": 1, "source_timestamp": datetime(2026, 9, 25)}],
            cities,
        )
        # ``main`` owns its client: hand it one whose weather_db is pre-seeded.
        monkeypatch.setenv("MONGO_URI", "mongodb://unit-test")
        client = mongomock.MongoClient()
        client.weather_db.weather_predictions.insert_many(db.weather_predictions.find({}))
        client.weather_db.weather_features.insert_many(db.weather_features.find({}))
        monkeypatch.setattr(ps, "MongoClient", lambda *a, **k: client)

        assert ps.main() == 0
        captured = capsys.readouterr()
        assert "### Pipeline data snapshot" in captured.out
        assert "::warning" not in captured.out, "annotations must not pollute the step summary"
        assert (
            "::warning title=Prediction coverage::prediction coverage 1/15 cities" in captured.err
        )


class TestPromotionCandidates:
    """The human promote gate gets its one number in the job summary."""

    @staticmethod
    def _db(*docs):
        import mongomock

        db = mongomock.MongoClient().weather_db
        if docs:
            db.model_registry.insert_many(list(docs))
        return db

    @staticmethod
    def _model(target, horizon, stage, metric, value, name, timestamp):
        return {
            "model_name": name,
            "model_type": "HistGradientBoostingRegressor",
            "target": target,
            "horizon_hours": horizon,
            "stage": stage,
            "metrics": {metric: value},
            "timestamp": timestamp,
        }

    def test_better_worse_and_within_noise(self):
        db = self._db(
            self._model("temperature", 1, "staging", "rmse", 1.0, "new1", datetime(2026, 1, 2)),
            self._model("temperature", 1, "production", "rmse", 1.2, "prod1", datetime(2026, 1, 1)),
            self._model("temperature", 3, "staging", "rmse", 1.3, "new3", datetime(2026, 1, 2)),
            self._model("temperature", 3, "production", "rmse", 1.2, "prod3", datetime(2026, 1, 1)),
            self._model("rain", 6, "staging", "auc_pr", 0.50, "new6", datetime(2026, 1, 2)),
            self._model("rain", 6, "production", "auc_pr", 0.50, "prod6", datetime(2026, 1, 1)),
        )

        block = "\n".join(ps.promotion_candidates(db))

        assert "temperature 1h" in block and "better" in block
        assert "temperature 3h" in block and "worse" in block
        assert "rain 6h" in block and "within noise" in block

    def test_no_incumbent_says_promote(self):
        db = self._db(self._model("rain", 1, "staging", "auc_pr", 0.4, "new", datetime(2026, 1, 2)))

        block = "\n".join(ps.promotion_candidates(db))

        assert "no production incumbent, promote it" in block

    def test_missing_metric_is_reported_not_invented(self):
        db = self._db(
            self._model("temperature", 1, "staging", "mae", 1.0, "new", datetime(2026, 1, 2)),
            self._model("temperature", 1, "production", "rmse", 1.2, "prod", datetime(2026, 1, 1)),
        )

        block = "\n".join(ps.promotion_candidates(db))

        assert "n/a — staging has no test rmse" in block

    def test_superseded_documents_are_ignored(self):
        db = self._db(
            self._model("rain", 3, "staging", "auc_pr", 0.4, "new", datetime(2026, 1, 2)),
            self._model("rain", 3, "superseded", "auc_pr", 0.9, "old", datetime(2025, 12, 1)),
        )

        block = "\n".join(ps.promotion_candidates(db))

        assert "no production incumbent, promote it" in block


class TestIndexedSortsAndProductionDriftScope:
    """Hard Rule 2 (no unindexed global sorts) and production-only drift grouping."""

    def test_summary_never_runs_unindexed_global_sort_on_large_collections(self):
        import mongomock

        raw_db = mongomock.MongoClient().weather_db
        raw_db.weather_features.insert_many(
            [
                {"city": "Madrid", "timestamp": datetime(2026, 12, 12, 10, tzinfo=timezone.utc)},
                {"city": "Valencia", "timestamp": datetime(2026, 12, 13, 14, tzinfo=timezone.utc)},
            ]
        )
        raw_db.weather_predictions.insert_many(
            [
                {
                    "city": "Madrid",
                    "horizon_hours": 1,
                    "source_timestamp": datetime(2026, 12, 12, 10, tzinfo=timezone.utc),
                },
                {
                    "city": "Valencia",
                    "horizon_hours": 1,
                    "source_timestamp": datetime(2026, 12, 13, 14, tzinfo=timezone.utc),
                },
            ]
        )

        class _GuardedCollection:
            def __init__(self, inner, name):
                self._inner = inner
                self._name = name

            def find_one(self, query=None, *args, **kwargs):
                if kwargs.get("sort") and self._name in ("weather_features", "weather_predictions"):
                    assert isinstance(query, dict) and "city" in query, (
                        f"unindexed global sort on {self._name}: query={query!r}, "
                        f"sort={kwargs.get('sort')!r}"
                    )
                return self._inner.find_one(query, *args, **kwargs)

            def __getattr__(self, attr):
                return getattr(self._inner, attr)

        class _GuardedDb:
            def __getitem__(self, name):
                return _GuardedCollection(raw_db[name], name)

        # Standalone summary_and_warning AND full summary_and_warnings must both obey Hard Rule 2.
        lines, _ = ps.summary_and_warning(_GuardedDb())
        joined = "\n".join(lines)
        assert "2026-12-13T14:00:00Z" in joined

        all_lines, _ = ps.summary_and_warnings(_GuardedDb())
        assert any("2026-12-13T14:00:00Z" in line for line in all_lines)

    def test_latest_registry_models_prefers_production_grouped_by_target_and_horizon(self):
        import mongomock

        db = mongomock.MongoClient().weather_db
        db.model_registry.insert_many(
            [
                # Active production ElasticNet (healthy skill)
                _model(
                    model_type="ElasticNet",
                    target="temperature",
                    horizon_hours=1,
                    stage="production",
                    metrics={"skill_score": 0.42},
                    timestamp=datetime(2026, 12, 13, 3, tzinfo=timezone.utc),
                ),
                # Old superseded RandomForest for the same slot (negative skill) -- must NOT warn
                _model(
                    model_type="RandomForestRegressor",
                    target="temperature",
                    horizon_hours=1,
                    stage="superseded",
                    metrics={"skill_score": -0.25},
                    timestamp=datetime(2026, 12, 10, 3, tzinfo=timezone.utc),
                ),
                # Unpromoted staging experiment (negative skill) -- must NOT warn
                _model(
                    model_type="HistGradientBoostingRegressor",
                    target="temperature",
                    horizon_hours=1,
                    stage="staging",
                    metrics={"skill_score": -0.15},
                    timestamp=datetime(2026, 12, 14, 3, tzinfo=timezone.utc),
                ),
            ]
        )

        selected = ps.latest_registry_models(db)
        assert len(selected) == 1
        assert selected[0]["model_type"] == "ElasticNet"
        assert selected[0]["stage"] == "production"

        _, warning = ps.drift_report(selected)
        assert warning is None

    def test_latest_registry_models_falls_back_to_staging_when_no_production_exists(self):
        import mongomock

        db = mongomock.MongoClient().weather_db
        db.model_registry.insert_many(
            [
                _model(
                    model_type="ElasticNet",
                    target="temperature",
                    horizon_hours=1,
                    stage="staging",
                    metrics={"skill_score": 0.31},
                    timestamp=datetime(2026, 12, 14, 3, tzinfo=timezone.utc),
                ),
                _model(
                    model_type="RandomForestRegressor",
                    target="temperature",
                    horizon_hours=1,
                    stage="superseded",
                    metrics={"skill_score": -0.5},
                    timestamp=datetime(2026, 12, 10, 3, tzinfo=timezone.utc),
                ),
            ]
        )

        selected = ps.latest_registry_models(db)
        assert len(selected) == 1
        assert selected[0]["model_type"] == "ElasticNet"


class TestRunTimedStep:
    """Unit tests for ``scripts/run_timed_step.py`` timing & peak RSS telemetry."""

    def test_runs_command_records_tsv_and_renders_markdown_summary(self, tmp_path, capsys):
        import run_timed_step as rts

        metrics_file = tmp_path / "metrics.tsv"
        rc1 = rts.main(
            [
                "--name",
                "Ingest current observations",
                "--metrics-file",
                str(metrics_file),
                "--",
                sys.executable,
                "-c",
                "print('ok-1')",
            ]
        )
        rc2 = rts.main(
            [
                "--name",
                "Failing step",
                "--metrics-file",
                str(metrics_file),
                "--",
                sys.executable,
                "-c",
                "import sys; sys.exit(3)",
            ]
        )
        assert rc1 == 0
        assert rc2 == 3

        rows = rts.read_metrics(metrics_file)
        assert len(rows) == 2
        assert rows[0].name == "Ingest current observations"
        assert rows[0].elapsed_s >= 0.0
        assert rows[0].peak_rss_mib >= 0.0
        assert rows[0].status == "ok"
        assert rows[1].exit_code == 3
        assert rows[1].status == "exit 3"

        capsys.readouterr()
        rc_render = rts.main(["--render-summary", str(metrics_file)])
        assert rc_render == 0
        rendered = capsys.readouterr().out
        assert "### Step timing & peak RSS" in rendered
        assert "| Ingest current observations |" in rendered
        assert "| Failing step |" in rendered
        assert "| **Total / Max** |" in rendered
        assert "**degraded**" in rendered

    def test_summary_file_appends_single_step_table_and_missing_tsv_is_noop(self, tmp_path, capsys):
        import run_timed_step as rts

        summary_file = tmp_path / "step_summary.md"
        rc = rts.main(
            [
                "--name",
                "Single | step",
                "--summary-file",
                str(summary_file),
                "--",
                sys.executable,
                "-c",
                "pass",
            ]
        )
        assert rc == 0
        text = summary_file.read_text(encoding="utf-8")
        assert "| Single / step |" in text
        assert "Peak RSS (MiB)" in text

        capsys.readouterr()
        assert rts.main(["--render-summary", str(tmp_path / "does_not_exist.tsv")]) == 0
        assert capsys.readouterr().out == ""

    def test_read_metrics_ignores_malformed_lines(self, tmp_path):
        import run_timed_step as rts

        tsv = tmp_path / "bad.tsv"
        tsv.write_text("short\tline\nstep\tnot_a_float\t10.0\t0\ngood\t1.25\t42.5\t0\n")
        rows = rts.read_metrics(tsv)
        assert len(rows) == 1
        assert rows[0].name == "good"
        assert rows[0].elapsed_s == 1.25
        assert rows[0].peak_rss_mib == 42.5
        assert rts.format_markdown_table([]) == ""
