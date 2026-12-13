"""
tests/unit/test_train.py
========================
Unit tests for ``pipeline/train.py`` (the pandas/scikit-learn replacement of
``spark/spark-jobs/ml_training.py``).

Covers the temporal split helper, the honest-metric baselines (persistence /
climatology RMSE, Brier, prevalence), the interval offsets, the feature
exclusion (no ``target_*`` leakage), the 50%-presence filter, drift PSI and the
diagnostics slices, ``save_model``'s GridFS artifact + registry document, the
per-horizon loop in ``main`` and the opt-in MLflow side channel.

Everything runs on tiny synthetic pandas frames and in-memory fakes: no Mongo,
no GridFS, no network.
"""

from __future__ import annotations

import ast
import inspect
import logging
import re
import sys
from collections import defaultdict
from datetime import datetime, timedelta
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from bson import ObjectId
from pymongo.errors import AutoReconnect
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor

from pipeline import artifacts, train
from pipeline.settings import ARTIFACT_FORMAT

# ---------------------------------------------------------------------------
# Frames / fakes
# ---------------------------------------------------------------------------


def _split_frame(cities=("Madrid", "Valencia", "Sevilla"), hours=5) -> pd.DataFrame:
    """3 cities x N hourly timestamps (every city shares each hour)."""
    rows = [
        {
            "city": city,
            "timestamp": datetime(2026, 1, 1, hour, 0, 0),
            "temperature": float(hour),
            "target_temp_1h": float(hour + 1),
        }
        for city in cities
        for hour in range(hours)
    ]
    return pd.DataFrame(rows)


def _multi_horizon_frame(null_newest_targets=False) -> pd.DataFrame:
    """Every horizon's target columns plus observation inputs."""
    horizons = (1, 3, 6, 12, 24)
    rows = []
    n = 15
    for i in range(n):
        newest = i == n - 1
        row = {
            "city": "Madrid",
            "timestamp": datetime(2026, 1, 1, i, 0, 0),
            "temperature": float(i),
            "humidity": 50.0,
            "pressure": 1013.0,
            "wind_speed": 5.0,
            "weather_main": "Clear",
        }
        for h in horizons:
            target_temp = None if (null_newest_targets and newest) else float(i + h)
            row[f"target_temp_{h}h"] = target_temp
            row[f"target_will_rain_{h}h"] = None if target_temp is None else float((i + h) % 2)
        rows.append(row)
    return pd.DataFrame(rows)


def _diag_temp_frame() -> pd.DataFrame:
    rows = []
    for i in range(20):
        rows.append(
            {
                "city": "Madrid" if i < 10 else "Valencia",
                "hour": i % 24,
                # every fourth row is "moderate", the rest are dry
                "precipitation": 5.0 if i % 4 == 0 else 0.0,
                "target_temp_1h": 20.0 + i * 0.5,
                "prediction": 21.0 + i * 0.5,  # constant +1.0 over-forecast
                "temperature": float(i),
                "humidity": float(50 + i % 10),
                "pressure": float(1013 + i % 5),
                "wind_speed": 5.0,
                "specific_humidity": 0.01,
            }
        )
    return pd.DataFrame(rows)


class _FakeCollection:
    def __init__(self, docs=None):
        self.docs = list(docs or [])
        self.writes: list[dict] = []

    def find(self, query, projection=None):
        assert projection == {"_id": 0}
        return iter(self.docs)

    def replace_one(self, query, doc, upsert=False):
        assert upsert is True
        assert query == {"_id": doc["_id"]}
        self.writes.append(doc)
        return None


class _FakeClient:
    """``client[db_name][collection_name]`` over real collection fakes."""

    def __init__(self):
        self.dbs = defaultdict(lambda: defaultdict(_FakeCollection))

    def __getitem__(self, name):
        return self.dbs[name]


class _FakeGridFS:
    def __init__(self):
        self.puts: list[dict] = []
        self.deleted: list = []

    def put(self, handle, **kwargs):
        self.puts.append({"id": kwargs.get("_id"), "data": handle.read(), **kwargs})

    def exists(self, file_id):
        return any(entry["id"] == file_id for entry in self.puts)

    def delete(self, file_id):
        self.deleted.append(file_id)


def _tiny_model():
    """A fitted, joblib-serializable stand-in for the trained pipeline."""
    return GradientBoostingRegressor(random_state=0).fit(
        np.arange(10, dtype=float).reshape(-1, 1), np.arange(10, dtype=float)
    )


def _save_and_capture(monkeypatch, client, fs, model=None, commit="abc123", **save_kwargs):
    if commit is None:
        monkeypatch.delenv("GITHUB_SHA", raising=False)
    else:
        monkeypatch.setenv("GITHUB_SHA", commit)
    monkeypatch.setattr(train, "GridFS", lambda db: fs)
    kwargs = {
        "model_type": "GradientBoostingRegressor",
        "target": "temperature",
        "horizon": 1,
        "features": ["temperature", "humidity"],
        "version": "20261212_020000",
    }
    kwargs.update(save_kwargs)
    train.save_model(
        model if model is not None else _tiny_model(),
        "temp_prediction_1h_GradientBoostingRegressor",
        client=client,
        **kwargs,
    )
    return client["weather_db"]["model_registry"].writes[-1]


# ---------------------------------------------------------------------------
# Temporal split
# ---------------------------------------------------------------------------


class TestTemporalSplit:
    def test_boundaries_have_no_shared_timestamp(self):
        train_df, val_df, test_df, split = train.temporal_split(_split_frame())

        assert split["kind"] == "temporal"
        # 5 distinct timestamps, ratios 0.6/0.2/0.2 -> b1 = ts[3], b2 = ts[4].
        assert split["train_end"] == "2026-01-01T02:00:00"
        assert split["val_end"] == "2026-01-01T03:00:00"
        assert split["test_start"] == "2026-01-01T04:00:00"
        assert split["train_end"] < split["val_end"] < split["test_start"]

        assert len(train_df) == 9  # 3 cities x 3h
        assert len(val_df) == 3
        assert len(test_df) == 3

        stamps = [
            {pd.Timestamp(ts).isoformat() for ts in frame["timestamp"]}
            for frame in (train_df, val_df, test_df)
        ]
        assert stamps[0].isdisjoint(stamps[1])
        assert stamps[0].isdisjoint(stamps[2])
        assert stamps[1].isdisjoint(stamps[2])

    def test_split_is_deterministic(self):
        frame = _split_frame()
        first = train.temporal_split(frame)
        second = train.temporal_split(frame)

        assert first[3] == second[3]
        assert [len(part) for part in first[:3]] == [len(part) for part in second[:3]]

    def test_falls_back_to_seeded_split_below_three_timestamps(self):
        frame = pd.DataFrame(
            [
                {
                    "city": city,
                    "timestamp": datetime(2026, 1, 1, hour, 0, 0),
                    "temperature": float(hour),
                    "target_temp_1h": float(hour + 1),
                }
                for city in ("Madrid", "Valencia")
                for hour in (1, 2)
            ]
        )

        first = train.temporal_split(frame)
        second = train.temporal_split(frame)

        assert first[3] == {
            "kind": "random",
            "train_end": None,
            "val_end": None,
            "test_start": None,
        }
        assert sum(len(part) for part in first[:3]) == len(frame)
        assert [len(part) for part in first[:3]] == [len(part) for part in second[:3]]


# ---------------------------------------------------------------------------
# Honest-metric baselines
# ---------------------------------------------------------------------------


class TestTemperatureBaselines:
    def test_persistence_rmse(self):
        # residuals (target - temperature) = [1, 2, 2] -> rmse = sqrt(9/3)
        frame = pd.DataFrame(
            {
                "temperature": [1.0, 2.0, 3.0],
                "target_temp_1h": [2.0, 4.0, 5.0],
            }
        )
        assert train._persistence_rmse(frame, "target_temp_1h") == pytest.approx(3.0**0.5)

    def test_climatology_rmse(self):
        train_df = pd.DataFrame({"city": ["A", "A", "B"], "temperature": [10.0, 20.0, 0.0]})
        test_df = pd.DataFrame({"city": ["A", "B"], "target_temp_1h": [16.0, 2.0]})
        # city means 15 / 0, residuals [1, 2] -> sqrt(2.5)
        assert train._climatology_rmse(train_df, test_df, "target_temp_1h") == pytest.approx(
            2.5**0.5
        )

    def test_climatology_rmse_drops_city_absent_from_train(self):
        train_df = pd.DataFrame({"city": ["A", "A"], "temperature": [10.0, 20.0]})
        test_df = pd.DataFrame({"city": ["A", "B"], "target_temp_1h": [16.0, 999.0]})
        # only city A contributes: residual 16 - 15 = 1
        assert train._climatology_rmse(train_df, test_df, "target_temp_1h") == pytest.approx(1.0)


class TestRainBaselines:
    def test_brier_score(self):
        frame = pd.DataFrame({"prob": [0.1, 0.9], "target": [0.0, 1.0]})
        # (0.1-0)^2 + (0.9-1)^2 = 0.02, mean 0.01
        assert train._brier_score(frame, frame["prob"], "target") == pytest.approx(0.01)

    def test_persistence_brier(self):
        frame = pd.DataFrame({"rain": [0.0, 1.0, 1.0], "target": [0.0, 0.0, 1.0]})
        # persistence predictions [0, 1, 1] vs target [0, 0, 1] -> errors [0, 1, 0]
        assert train._persistence_brier(frame, "rain", "target") == pytest.approx(1.0 / 3.0)

    def test_prevalence(self):
        frame = pd.DataFrame({"target": [0.0, 1.0, 1.0]})
        assert train._prevalence(frame, "target") == pytest.approx(2.0 / 3.0)

    def test_climatology_brier(self):
        # constant p=2/3: (2/3)^2 * 1/3 + (1/3)^2 * 2/3 == 2/9
        assert train._climatology_brier(2.0 / 3.0) == pytest.approx(2.0 / 9.0)
        # a certain event has a zero-error constant forecast
        assert train._climatology_brier(0.0) == pytest.approx(0.0)
        assert train._climatology_brier(1.0) == pytest.approx(0.0)


class TestSkillScore:
    def test_skill_score(self):
        score, reference = train._skill_score(1.0, 2.0, "persistence_rmse")
        assert score == pytest.approx(0.5)
        assert reference == "persistence_rmse"

    def test_undefined_when_baseline_zero(self):
        score, reference = train._skill_score(1.0, 0.0, "persistence_rmse")
        assert score is None
        assert reference == "persistence_rmse"

    def test_undefined_when_baseline_nan(self):
        score, _reference = train._skill_score(1.0, float("nan"), "climatology_brier")
        assert score is None


class TestIntervalOffsets:
    def test_p10_p90_and_coverage(self):
        result = train._interval_offsets(pd.Series(np.arange(10, dtype=float)), level=0.8)

        assert result["level"] == 0.8
        # empirical (inverted-CDF) p10/p90 of [0..9] are 0.0 and 8.0
        assert result["lower_offset"] == pytest.approx(0.0)
        assert result["upper_offset"] == pytest.approx(8.0)
        # 9 of 10 residuals fall inside [0.0, 8.0]
        assert result["coverage"] == pytest.approx(0.9)


class TestReducedGrid:
    def test_long_horizon_uses_first_value_of_each_param(self):
        # horizon < long_horizon_from (12) -> full grid.
        assert train._grid_config("gradient_boosted_trees", 1)["max_depth"] == [5, 7]
        assert train._grid_config("random_forest", 6)["n_estimators"] == [40, 80]
        assert train._grid_config("linear", 6)["alpha"] == [0.01, 0.1]

        # horizon >= long_horizon_from -> one value per parameter.
        assert train._grid_config("gradient_boosted_trees", 12)["max_depth"] == [5]
        assert train._grid_config("gradient_boosted_trees", 24)["max_iter"] == [200]
        assert train._grid_config("random_forest", 12)["n_estimators"] == [40]
        assert train._grid_config("gradient_boosted_trees", 24)["learning_rate"] == [0.1]


class TestParallelSearch:
    @pytest.mark.parametrize("cpus", [1, 2, 3, 4, 8, 24])
    def test_parallelism_never_oversubscribes(self, cpus):
        workers, threads = train._search_parallelism(cpus)

        assert workers >= 1 and threads >= 1
        assert workers * threads <= cpus

    def test_parallel_and_serial_choose_the_same_candidate(self, monkeypatch):
        """The threaded search must preserve the sequential search's result."""
        rng = np.random.default_rng(7)
        frame = pd.DataFrame(rng.normal(size=(80, 4)), columns=[f"f{i}" for i in range(4)])
        target = frame["f0"].to_numpy() * 2.0 + rng.normal(scale=0.1, size=len(frame))
        candidates = (
            (
                "HistGradientBoostingRegressor",
                HistGradientBoostingRegressor,
                "gradient_boosted_trees",
            ),
        )

        def run(workers, threads):
            monkeypatch.setattr(
                train, "_search_parallelism", lambda cpu_count=None: (workers, threads)
            )
            return train._select_candidate(
                candidates,
                frame.iloc[:60],
                target[:60],
                frame.iloc[60:],
                target[60:],
                scoring="neg_root_mean_squared_error",
                score_name="RMSE",
                horizon=1,
                higher_is_better=False,
            )

        serial_name, serial = run(1, 4)
        parallel_name, parallel = run(4, 1)

        assert parallel_name == serial_name
        assert parallel.best_params_ == serial.best_params_
        # HGB is deterministic across thread counts: scores must match exactly.
        assert parallel.best_score_ == serial.best_score_
        np.testing.assert_array_equal(
            parallel.cv_results_["mean_test_score"], serial.cv_results_["mean_test_score"]
        )

        X_fit = pd.concat([frame.iloc[:60], frame.iloc[60:]])
        y_fit = np.concatenate([target[:60], target[60:]])
        serial_model = train._refit_best(serial, X_fit, y_fit)
        parallel_model = train._refit_best(parallel, X_fit, y_fit)
        # Inference joblib.loads the artifact without importing this module, so
        # the saved model must be a plain Pipeline, not the search wrapper.
        assert type(serial_model) is train.Pipeline
        assert type(parallel_model) is train.Pipeline
        np.testing.assert_array_equal(
            parallel_model.predict(frame),
            serial_model.predict(frame),
        )


# ---------------------------------------------------------------------------
# Feature selection: leakage, presence filter, no silently-dropped rows
# ---------------------------------------------------------------------------


class TestFeatureExclusionLeakage:
    def test_no_target_column_becomes_a_feature(self):
        frame = _multi_horizon_frame(null_newest_targets=True)
        for horizon in (1, 3, 6, 12, 24):
            features = train.prepare_features_for_ml(frame, f"target_temp_{horizon}h", horizon)
            assert features, "expected at least one usable feature column"
            assert not any(c.startswith("target_") for c in features)
            assert "city" not in features and "timestamp" not in features
            assert "weather_main" not in features

    def test_newest_row_with_null_targets_still_scores(self):
        """Every ``target_*`` is null on the newest feature row; the imputer must
        fill feature gaps instead of dropping the row inference needs."""
        frame = _multi_horizon_frame(null_newest_targets=True)
        features = train.prepare_features_for_ml(frame, "target_temp_1h", 1)
        labelled = frame[frame["target_temp_1h"].notna()]
        model = train._make_pipeline(GradientBoostingRegressor(random_state=0)).fit(
            labelled[features], labelled["target_temp_1h"]
        )

        prediction = model.predict(frame.tail(1)[features])
        assert np.isfinite(prediction).all()


class TestPresenceFilter:
    def test_drops_columns_below_half_presence_and_keeps_the_rest(self):
        n = 10
        frame = pd.DataFrame(
            {
                "city": ["Madrid"] * n,
                "timestamp": pd.date_range("2026-01-01", periods=n, freq="h"),
                "temperature": np.arange(n, dtype=float),
                # exactly 50% present -> kept (>= 50%)
                "humidity": [1.0] * 5 + [np.nan] * 5,
                # 40% present -> dropped
                "sparse": [1.0] * 4 + [np.nan] * 6,
                "target_temp_1h": np.arange(n, dtype=float),
                "weather_main": ["Clear"] * n,
            }
        )

        assert train.prepare_features_for_ml(frame, "target_temp_1h", 1) == [
            "temperature",
            "humidity",
        ]

    def test_raises_when_no_numeric_column_survives(self):
        frame = pd.DataFrame(
            {
                "city": ["Madrid", "Valencia"],
                "timestamp": pd.to_datetime(["2026-01-01", "2026-01-02"]),
                "weather_main": ["Clear", "Rain"],
                "target_temp_1h": [1.0, 2.0],
            }
        )
        with pytest.raises(ValueError, match="No usable feature columns"):
            train.prepare_features_for_ml(frame, "target_temp_1h", 1)


# ---------------------------------------------------------------------------
# Diagnostics: slices + drift PSI
# ---------------------------------------------------------------------------


class TestDriftPsi:
    def test_identical_distributions_yield_zero_psi(self):
        frame = pd.DataFrame({"temperature": np.arange(20, dtype=float)})
        psi = train.compute_drift_psi(frame, frame, features=["temperature"])
        assert psi["temperature"] == pytest.approx(0.0)

    def test_missing_and_few_rows_are_null(self):
        frame = pd.DataFrame({"temperature": np.arange(20, dtype=float)})
        few = pd.DataFrame({"temperature": [1.0]})

        psi = train.compute_drift_psi(frame, few, features=["temperature", "humidity"])
        assert psi["temperature"] is None
        assert psi["humidity"] is None

    def test_shifted_distribution_yields_positive_psi(self):
        frame = pd.DataFrame({"temperature": np.arange(20, dtype=float)})
        shifted = pd.DataFrame({"temperature": np.arange(50, 70, dtype=float)})

        psi = train.compute_drift_psi(frame, shifted, features=["temperature"])
        assert psi["temperature"] > 0.0

    def test_bin_index_clamps_below_train_min_to_zero(self):
        assert train._psi_bin_index(5.0, 10.0, 2.0, 10) == 0
        assert train._psi_bin_index(10.0, 10.0, 2.0, 10) == 0
        assert train._psi_bin_index(11.9, 10.0, 2.0, 10) == 0
        assert train._psi_bin_index(20.0, 10.0, 2.0, 10) == 5
        assert train._psi_bin_index(100.0, 10.0, 2.0, 10) == 9


class TestBuildDiagnostics:
    def test_temperature_diagnostics_shape(self):
        frame = _diag_temp_frame()
        diag = train.build_diagnostics(frame, frame, "target_temp_1h", "temperature")

        assert set(diag) == {"by_city", "by_hour_of_day", "by_rain_bucket", "drift_psi"}
        assert len(diag["by_hour_of_day"]) == 24
        assert [s["label"] for s in diag["by_hour_of_day"]] == [str(h) for h in range(24)]
        assert [s["label"] for s in diag["by_rain_bucket"]] == [
            "dry",
            "light",
            "moderate",
            "heavy",
        ]

        for slices in (diag["by_city"], diag["by_hour_of_day"], diag["by_rain_bucket"]):
            for slice_row in slices:
                assert set(slice_row) == {"label", "n", "rmse", "mae", "bias", "brier"}

        madrid = next(s for s in diag["by_city"] if s["label"] == "Madrid")
        assert madrid["n"] == 10
        assert madrid["rmse"] == pytest.approx(1.0)
        assert madrid["mae"] == pytest.approx(1.0)
        assert madrid["bias"] == pytest.approx(1.0)
        assert madrid["brier"] is None

        assert next(s for s in diag["by_hour_of_day"] if s["label"] == "23") == {
            "label": "23",
            "n": 0,
            "rmse": None,
            "mae": None,
            "bias": None,
            "brier": None,
        }
        assert next(s for s in diag["by_rain_bucket"] if s["label"] == "heavy") == {
            "label": "heavy",
            "n": 0,
            "rmse": None,
            "mae": None,
            "bias": None,
            "brier": None,
        }
        assert set(diag["drift_psi"]) == set(train.DRIFT_FEATURES)

    def test_rain_diagnostics_fill_brier_only(self):
        frame = pd.DataFrame(
            {
                "city": ["Madrid"] * 12,
                "hour": [6] * 12,
                "precipitation": [0.0] * 12,
                "target_will_rain_1h": [1.0] * 12,
                "probability": [0.9] * 12,  # brier = (0.9 - 1)^2 = 0.01
                "temperature": np.arange(12, dtype=float),
                "humidity": [50.0] * 12,
                "pressure": [1013.0] * 12,
                "wind_speed": [5.0] * 12,
                "specific_humidity": [0.01] * 12,
            }
        )

        diag = train.build_diagnostics(frame, frame, "target_will_rain_1h", "rain")

        madrid = next(s for s in diag["by_city"] if s["label"] == "Madrid")
        assert madrid["n"] == 12
        assert madrid["brier"] == pytest.approx(0.01)
        assert madrid["rmse"] is None
        assert madrid["mae"] is None
        assert madrid["bias"] is None

    def test_rain_bucket_edges(self):
        frame = pd.DataFrame({"precipitation": [None, 0.0, 0.1, 2.0, 7.9, 8.0]})
        buckets = train._rain_bucket_column(frame)["_rain_bucket"].tolist()
        assert buckets[0] is None  # null precipitation stays null
        assert buckets[1] == "dry"
        assert buckets[2] == "light"
        assert buckets[3] == "moderate"
        assert buckets[4] == "moderate"
        assert buckets[5] == "heavy"

    def test_unknown_kind_rejected(self):
        frame = _diag_temp_frame()
        with pytest.raises(ValueError, match="unknown diagnostics kind"):
            train.build_diagnostics(frame, frame, "target_temp_1h", "bogus")


# ---------------------------------------------------------------------------
# Trainers end to end: candidate search -> refit -> honest test metrics
# ---------------------------------------------------------------------------


def _training_frame() -> pd.DataFrame:
    rows = []
    base = datetime(2026, 1, 1)
    for city_index, city in enumerate(("Madrid", "Valencia", "Sevilla")):
        for hour in range(12):
            temperature = 10.0 + city_index + 0.5 * hour
            rows.append(
                {
                    "city": city,
                    "timestamp": base + timedelta(hours=hour),
                    "temperature": temperature,
                    "humidity": 50.0 + hour,
                    "pressure": 1013.0 + city_index,
                    "wind_speed": 5.0,
                    "precipitation": 3.0 if hour % 2 else 0.0,
                    "rain": 1.0 if hour % 2 else 0.0,
                    "hour": hour,
                    "target_temp_1h": temperature + 1.0,
                    "target_will_rain_1h": float(hour % 2),
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def split():
    frame = _training_frame()
    train_df, val_df, test_df, _ = train.temporal_split(frame)
    return frame, train_df, val_df, test_df


@pytest.fixture(scope="module")
def rain_trained(split):
    frame, train_df, val_df, test_df = split
    return train.train_rain_prediction_model(frame, train_df, val_df, test_df, 1)


class TestTrainersEndToEnd:
    def test_temperature_trainer_reports_honest_metrics(self, split):
        frame, train_df, val_df, test_df = split

        model, name, important, metrics, params, interval, features, diagnostics = (
            train.train_temperature_prediction_model(frame, train_df, val_df, test_df, 1)
        )

        assert name in {"HistGradientBoostingRegressor", "RandomForestRegressor", "ElasticNet"}
        assert features and not any(c.startswith("target_") for c in features)
        assert important and all(name in features for name, _ in important)
        assert set(metrics) == {
            # Classification-only metrics, carried as ``None`` on a regression
            # slot so the block's shape does not depend on the target.
            "auc_roc",
            "auc_pr",
            "rmse",
            "mae",
            "r2",
            "persistence_rmse",
            "climatology_rmse",
            "skill_score",
            "skill_reference",
            "coverage",
            "n_test",
        }
        assert metrics["auc_roc"] is None
        assert metrics["auc_pr"] is None
        assert metrics["skill_reference"] == "persistence_rmse"
        assert metrics["n_test"] == len(test_df)
        # The held-out split is the future of the frame; predictions must be finite.
        assert np.isfinite(model.predict(test_df[features])).all()
        assert params
        assert set(interval) == {"level", "lower_offset", "upper_offset"}
        assert interval["level"] == 0.8
        assert set(diagnostics) == {
            "by_city",
            "by_hour_of_day",
            "by_rain_bucket",
            "drift_psi",
        }

    def test_rain_trainer_reports_honest_metrics(self, split, rain_trained):
        frame, train_df, val_df, test_df = split
        model, name, _important, metrics, params, interval, features, diagnostics = rain_trained

        assert name in {"HistGradientBoostingClassifier", "RandomForestClassifier"}
        assert metrics["n_test"] == len(test_df)
        assert 0.0 <= metrics["auc_roc"] <= 1.0
        assert 0.0 <= metrics["auc_pr"] <= 1.0
        assert 0.0 <= metrics["brier"] <= 1.0
        assert metrics["prevalence"] == pytest.approx(test_df["target_will_rain_1h"].mean())
        assert interval is None
        assert params
        probability = model.predict_proba(test_df[features])[:, 1]
        assert np.all((probability >= 0.0) & (probability <= 1.0))
        assert set(diagnostics) == {
            "by_city",
            "by_hour_of_day",
            "by_rain_bucket",
            "drift_psi",
        }


class TestRainSkillDefinition:
    """Pins the rain skill's reference forecast: the climatology (base rate)."""

    def test_rain_skill_denominator_is_the_climatology_brier(self, rain_trained):
        _model, _name, _important, metrics, *_ = rain_trained

        prevalence = metrics["prevalence"]
        # The fixture's label equals the current rain state, so persistence
        # scores a perfect 0 there: a persistence denominator would leave
        # skill_score undefined, which makes the two references distinguishable.
        assert metrics["persistence_brier"] == pytest.approx(0.0)
        assert metrics["skill_score"] == pytest.approx(
            1.0 - metrics["brier"] / (prevalence * (1.0 - prevalence))
        )
        # The stored string says which denominator the number used, so a reader
        # of the registry alone cannot mistake it for a persistence score.
        assert metrics["skill_reference"] == "climatology_brier"


# ---------------------------------------------------------------------------
# load_features: observation-only dropna + dedupe
# ---------------------------------------------------------------------------


class TestLoadFeatures:
    def test_drops_incomplete_observations_and_dedupes_but_keeps_null_targets(self):
        base = datetime(2026, 1, 1, 1, 0, 0)
        docs = [
            # Duplicate (city, timestamp): an overlapping run wrote it twice.
            {
                "city": "Madrid",
                "timestamp": base,
                "temperature": 10.0,
                "target_temp_1h": 11.0,
                "target_temp_3h": 13.0,
            },
            {
                "city": "Madrid",
                "timestamp": base,
                "temperature": 10.0,
                "target_temp_1h": 11.0,
                "target_temp_3h": 13.0,
            },
            # No observation -> dropped regardless of targets.
            {
                "city": "Madrid",
                "timestamp": base + timedelta(hours=1),
                "temperature": None,
                "target_temp_1h": 12.0,
                "target_temp_3h": 14.0,
            },
            # Newest row: observation present, every target null -> kept.
            {
                "city": "Valencia",
                "timestamp": base + timedelta(hours=2),
                "temperature": 30.0,
                "target_temp_1h": None,
                "target_temp_3h": None,
            },
        ]
        db = {"weather_features": _FakeCollection(docs)}

        out = train.load_features(db).sort_values("timestamp").reset_index(drop=True)

        assert len(out) == 2
        assert "_id" not in out.columns
        assert out.loc[0, "city"] == "Madrid" and out.loc[0, "temperature"] == 10.0
        assert out.loc[1, "timestamp"] == base + timedelta(hours=2)
        assert pd.isna(out.loc[1, "target_temp_1h"])

    def test_empty_collection_raises(self):
        db = {"weather_features": _FakeCollection([])}
        with pytest.raises(ValueError, match="no documents"):
            train.load_features(db)


# ---------------------------------------------------------------------------
# save_model: artifact payload + registry document
# ---------------------------------------------------------------------------


class TestSaveModel:
    def test_registry_document_and_joblib_payload_round_trip(self, monkeypatch):
        client = _FakeClient()
        fs = _FakeGridFS()
        model = _tiny_model()
        inserted = _save_and_capture(
            monkeypatch,
            client,
            fs,
            model=model,
            metrics={"rmse": 1.5, "skill_score": np.float64(0.5), "n_test": 10},
            important_features=[("temperature", 0.9)],
            params={"max_depth": 5},
            split={"kind": "temporal"},
            interval={"level": 0.8, "lower_offset": -2.0, "upper_offset": 2.5},
            data_snapshot={"rows": 100, "features": ["temperature", "humidity"]},
            diagnostics={"drift_psi": {"temperature": 0.08}},
        )

        assert inserted["model_name"] == "temp_prediction_1h_GradientBoostingRegressor"
        assert inserted["model_type"] == "GradientBoostingRegressor"
        assert inserted["target"] == "temperature"
        assert inserted["horizon_hours"] == 1
        assert inserted["stage"] == "staging"
        assert inserted["schema_version"] == 2
        assert inserted["artifact_format"] == ARTIFACT_FORMAT
        assert inserted["version"] == "20261212_020000"
        assert inserted["commit"] == "abc123"
        assert isinstance(inserted["timestamp"], datetime)
        assert inserted["timestamp"].tzinfo is None
        assert isinstance(inserted["_id"], ObjectId)
        assert inserted["metrics"]["skill_score"] == 0.5
        assert inserted["metrics"]["n_test"] == 10
        assert inserted["feature_importance"] == [{"name": "temperature", "importance": 0.9}]
        assert inserted["params"] == {"max_depth": 5}
        assert inserted["split"] == {"kind": "temporal"}
        assert inserted["interval"] == {"level": 0.8, "lower_offset": -2.0, "upper_offset": 2.5}
        assert inserted["data_snapshot"] == {"rows": 100, "features": ["temperature", "humidity"]}
        assert inserted["diagnostics"] == {"drift_psi": {"temperature": 0.08}}

        # One artifact, uploaded under the registry's id and the model's name.
        assert len(fs.puts) == 1
        assert fs.puts[0]["id"] == inserted["gridfs_file_id"]
        assert fs.puts[0]["filename"] == artifacts.artifact_filename(
            inserted["model_name"], inserted["version"]
        )

        payload = artifacts.load_payload(fs.puts[0]["data"])
        assert payload["format"] == ARTIFACT_FORMAT
        assert payload["kind"] == "temperature"
        assert payload["horizon"] == 1
        assert payload["features"] == ["temperature", "humidity"]
        recovered = payload["pipeline"]
        assert isinstance(recovered, GradientBoostingRegressor)
        assert recovered.predict(np.array([[5.0]]))[0] == pytest.approx(5.0, abs=1.0)

    def test_commit_falls_back_to_unknown(self, monkeypatch):
        inserted = _save_and_capture(monkeypatch, _FakeClient(), _FakeGridFS(), commit=None)
        assert inserted["commit"] == "unknown"

    def test_version_defaults_to_run_timestamp_format(self, monkeypatch):
        inserted = _save_and_capture(monkeypatch, _FakeClient(), _FakeGridFS(), version=None)
        assert re.fullmatch(r"\d{8}_\d{6}", inserted["version"])

    def test_transient_upload_failure_retries_same_id(self, monkeypatch):
        client = _FakeClient()
        fs = _FakeGridFS()
        calls = {"n": 0}

        def flaky_put(handle, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise AutoReconnect("connection closed")
            fs.puts.append({"id": kwargs.get("_id"), "data": handle.read(), **kwargs})

        fs.put = flaky_put
        real_retry = train.run_with_mongo_retries
        sleeps = []
        monkeypatch.setattr(
            train,
            "run_with_mongo_retries",
            lambda fn, **kwargs: real_retry(fn, sleep=sleeps.append, **kwargs),
        )

        inserted = _save_and_capture(monkeypatch, client, fs)

        assert calls["n"] == 2
        assert sleeps == [5.0]
        # The failed attempt's half-written file is removed exactly once, and the
        # retry reuses its _id.
        assert len(fs.puts) == 1
        assert fs.deleted == [fs.puts[0]["id"]]
        assert inserted["gridfs_file_id"] == fs.puts[0]["id"]
        payload = artifacts.load_payload(fs.puts[0]["data"])
        assert payload["format"] == ARTIFACT_FORMAT


class TestModelName:
    def test_name_format(self):
        # No trailing identifier: the version lives in ``version`` and in the
        # GridFS filename suffix that prune_models strips.
        assert train.model_name("temp", 1, "ElasticNet") == "temp_prediction_1h_ElasticNet"
        assert (
            train.model_name("rain", 24, "RandomForestClassifier")
            == "rain_prediction_24h_RandomForestClassifier"
        )
        assert re.fullmatch(
            r"temp_prediction_1h_ElasticNet_\d{8}_\d{6}\.joblib",
            artifacts.artifact_filename(
                train.model_name("temp", 1, "ElasticNet"), "20261212_020000"
            ),
        )


# ---------------------------------------------------------------------------
# MLflow: opt-in and never fatal (GridFS + model_registry are canonical)
# ---------------------------------------------------------------------------


def _mlflow_log_args(**overrides):
    kwargs = {
        "run_name": "temp_GBT_20260101_000000",
        "model_type": "temperature",
        "model_name": "GBT",
        "params": {"max_depth": 3},
        "metrics": {"rmse": 1.0},
        "important_features": [("temperature", 0.5)],
        "model": MagicMock(),
        "horizon": 1,
    }
    kwargs.update(overrides)
    return kwargs


class TestMlflowIsOptIn:
    def test_no_top_level_mlflow_import(self):
        tree = ast.parse(inspect.getsource(train))
        for node in tree.body:
            if isinstance(node, ast.Import):
                assert all(alias.name != "mlflow" for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "mlflow"

    def test_skipped_when_tracking_uri_is_unset(self, monkeypatch):
        monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
        assert train._mlflow_tracking_uri() is None
        assert train._log_to_mlflow(**_mlflow_log_args()) is False

    def test_missing_mlflow_package_is_skipped_not_raised(self, monkeypatch, caplog):
        monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
        monkeypatch.setitem(sys.modules, "mlflow", None)
        monkeypatch.setitem(sys.modules, "mlflow.sklearn", None)

        with caplog.at_level(logging.WARNING, logger=train.__name__):
            assert train._log_to_mlflow(**_mlflow_log_args()) is False
        assert "MLflow logging failed" in caplog.text

    def test_mlflow_error_is_logged_as_a_warning(self, monkeypatch, caplog):
        fake_mlflow = MagicMock()
        fake_mlflow.start_run.side_effect = RuntimeError("tracking server down")
        monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
        monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
        monkeypatch.setitem(sys.modules, "mlflow.sklearn", fake_mlflow.sklearn)

        with caplog.at_level(logging.WARNING, logger=train.__name__):
            result = train._log_to_mlflow(**_mlflow_log_args())

        assert result is False
        assert "canonical" in caplog.text
        fake_mlflow.sklearn.log_model.assert_not_called()

    def test_logged_when_tracking_uri_is_set(self, monkeypatch):
        fake_mlflow = MagicMock()
        monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
        monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
        monkeypatch.setitem(sys.modules, "mlflow.sklearn", fake_mlflow.sklearn)

        assert train._log_to_mlflow(**_mlflow_log_args()) is True
        fake_mlflow.set_tracking_uri.assert_called_once_with("http://localhost:5000")
        fake_mlflow.log_param.assert_any_call("horizon_hours", 1)
        fake_mlflow.log_metric.assert_any_call("rmse", 1.0)
        fake_mlflow.sklearn.log_model.assert_called_once()


# ---------------------------------------------------------------------------
# main: per-horizon isolation + retryable feature read
# ---------------------------------------------------------------------------


def _horizon_isolation_frame() -> pd.DataFrame:
    """1h labels are null on the first 3 rows, 3h labels on the last 3, so a
    per-horizon dropna must discard exactly those rows."""
    rows = []
    base = datetime(2026, 1, 1)
    for i in range(10):
        one_missing = i < 3
        three_missing = i >= 7
        rows.append(
            {
                "city": "Madrid",
                "timestamp": base + timedelta(hours=i),
                "temperature": float(i),
                "target_temp_1h": None if one_missing else float(i + 1),
                "target_will_rain_1h": None if one_missing else float(i % 2),
                "target_temp_3h": None if three_missing else float(i + 3),
                "target_will_rain_3h": None if three_missing else float(i % 2),
            }
        )
    return pd.DataFrame(rows)


class TestMainPerHorizonIsolation:
    def _patch_training(self, monkeypatch):
        seen: dict[int, list] = {}
        saved: list[tuple] = []

        def fake_temp_train(horizon_df, _train_df, _val_df, _test_df, horizon):
            seen.setdefault(horizon, []).append(horizon_df)
            return (
                MagicMock(),
                "GradientBoostingRegressor",
                [],
                {"rmse": 1.0},
                {},
                {"level": 0.8},
                ["temperature"],
                {"drift_psi": {}},
            )

        def fake_rain_train(_df, _train_df, _val_df, _test_df, horizon):
            return (
                MagicMock(),
                "RandomForestClassifier",
                [],
                {"brier": 0.1},
                {},
                None,
                ["temperature"],
                {"drift_psi": {}},
            )

        def fake_save(_model, name, **kwargs):
            saved.append((name, kwargs["horizon"]))
            assert kwargs["features"] == ["temperature"]
            assert kwargs["data_snapshot"]["features"] == ["temperature"]

        monkeypatch.setattr(train, "train_temperature_prediction_model", fake_temp_train)
        monkeypatch.setattr(train, "train_rain_prediction_model", fake_rain_train)
        monkeypatch.setattr(train, "save_model", fake_save)
        monkeypatch.setattr(train, "_log_to_mlflow", lambda **kwargs: None)
        monkeypatch.setattr(train, "temporal_split", lambda df: (df, df, df, {"kind": "temporal"}))
        return seen, saved

    def test_each_horizon_drops_only_its_own_labels(self, monkeypatch):
        frame = _horizon_isolation_frame()
        monkeypatch.setattr(train, "FEATURES_CONFIG", {"target_horizons": [1, 3]})
        monkeypatch.setattr(train, "load_features", lambda db: frame)
        seen, saved = self._patch_training(monkeypatch)

        train.main(client=MagicMock())

        h1_frame, h3_frame = seen[1][0], seen[3][0]
        assert len(h1_frame) == 7
        assert len(h3_frame) == 7
        assert h1_frame["timestamp"].min() == datetime(2026, 1, 1, 3, 0, 0)
        assert h3_frame["timestamp"].min() == datetime(2026, 1, 1, 0, 0, 0)
        assert h1_frame["target_temp_1h"].notna().all()
        assert h1_frame["target_will_rain_1h"].notna().all()
        assert h3_frame["target_temp_3h"].notna().all()

        assert sorted(horizon for _, horizon in saved) == [1, 1, 3, 3]
        assert all(
            re.fullmatch(r"(?:temp|rain)_prediction_[13]h_[A-Za-z]+", name) for name, _ in saved
        )

    def test_feature_load_transient_error_retries_and_trains(self, monkeypatch):
        frame = _horizon_isolation_frame()
        loads = {"n": 0}

        def flaky_load(db):
            loads["n"] += 1
            if loads["n"] == 1:
                raise AutoReconnect("connection closed")
            return frame

        monkeypatch.setattr(train, "FEATURES_CONFIG", {"target_horizons": [1]})
        monkeypatch.setattr(train, "load_features", flaky_load)
        _seen, saved = self._patch_training(monkeypatch)

        real_retry = train.run_with_mongo_retries
        sleeps = []
        monkeypatch.setattr(
            train,
            "run_with_mongo_retries",
            lambda fn, **kwargs: real_retry(fn, sleep=sleeps.append, **kwargs),
        )

        train.main(client=MagicMock())

        assert loads["n"] == 2
        assert sleeps == [5.0]
        assert len(saved) == 2
