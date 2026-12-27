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
from datetime import datetime, timedelta, timezone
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

    def test_enforces_24h_purge_gap_across_boundaries(self):
        # 10 days = 240 hourly timestamps across 2 cities.
        base = datetime(2026, 1, 1)
        rows = [
            {
                "city": city,
                "timestamp": base + timedelta(hours=h),
                "temperature": 15.0 + 0.05 * h,
                "target_temp_24h": 15.0 + 0.05 * (h + 24),
            }
            for city in ("Madrid", "Valencia")
            for h in range(240)
        ]
        frame = pd.DataFrame(rows)

        train_df, val_df, test_df, split = train.temporal_split(frame)

        assert split["kind"] == "temporal"
        assert split["purge_hours"] == 24
        train_max = pd.Timestamp(train_df["timestamp"].max())
        val_min = pd.Timestamp(val_df["timestamp"].min())
        val_max = pd.Timestamp(val_df["timestamp"].max())
        test_min = pd.Timestamp(test_df["timestamp"].min())
        # Every target T(t + 24h) in train_df falls strictly before val_start,
        # and every target T(t + 24h) in val_df falls strictly before test_start.
        assert train_max + timedelta(hours=24) < val_min
        assert val_max + timedelta(hours=24) < test_min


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
        # horizon < long_horizon_from (12) -> full grid (streamlined 1-combo RF).
        assert train._grid_config("gradient_boosted_trees", 1)["max_depth"] == [5, 7]
        assert train._grid_config("random_forest", 6)["n_estimators"] == [50]
        assert train._grid_config("linear", 6)["alpha"] == [0.01, 0.1]

        # horizon >= long_horizon_from -> one value per parameter.
        assert train._grid_config("gradient_boosted_trees", 12)["max_depth"] == [5]
        assert train._grid_config("gradient_boosted_trees", 24)["max_iter"] == [200]
        assert train._grid_config("random_forest", 12)["n_estimators"] == [50]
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

    def test_float64_hour_column_populates_all_24_hour_slices(self):
        """Regression test for P0-1: float64 hours (0.0..23.0) must match '0'..'23'."""
        rows = []
        for h in range(24):
            rows.append(
                {
                    "city": "Madrid",
                    "hour": float(h),  # matches legacy Mongo float64 round-trip
                    "precipitation": 0.0,
                    "target_temp_1h": 20.0 + h * 0.2,
                    "prediction": 21.0 + h * 0.2,
                    "target_will_rain_1h": float(h % 2),
                    "probability": 0.8 if h % 2 else 0.2,
                    "temperature": float(h),
                    "humidity": 50.0,
                    "pressure": 1013.0,
                    "pressure_msl": 1015.0,
                    "wind_speed": 5.0,
                    "specific_humidity": 0.01,
                }
            )
        # Include a NaN hour row to ensure NaN is skipped cleanly without crashing.
        rows.append({**rows[0], "hour": float("nan")})
        frame = pd.DataFrame(rows)
        assert frame["hour"].dtype == np.float64

        temp_diag = train.build_diagnostics(frame, frame, "target_temp_1h", "temperature")
        assert len(temp_diag["by_hour_of_day"]) == 24
        for slot in temp_diag["by_hour_of_day"]:
            assert slot["n"] == 1
            assert slot["mae"] == pytest.approx(1.0)
            assert slot["rmse"] == pytest.approx(1.0)
            assert slot["bias"] == pytest.approx(1.0)

        rain_diag = train.build_diagnostics(frame, frame, "target_will_rain_1h", "rain")
        for slot in rain_diag["by_hour_of_day"]:
            assert slot["n"] == 1
            assert slot["brier"] == pytest.approx(0.04)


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
        assert {
            "level",
            "lower_offset",
            "upper_offset",
            "method",
            "test_coverage",
            "mean_width",
        }.issubset(interval)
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

        assert name in {
            "HistGradientBoostingClassifier",
            "RandomForestClassifier",
            "LogisticRegression",
        }
        assert metrics["n_test"] == len(test_df)
        assert 0.0 <= metrics["auc_roc"] <= 1.0
        assert 0.0 <= metrics["auc_pr"] <= 1.0
        assert 0.0 <= metrics["brier"] <= 1.0
        assert metrics["log_loss"] >= 0.0
        assert 0.0 <= metrics["ece"] <= 1.0
        assert metrics["prevalence"] == pytest.approx(test_df["target_will_rain_1h"].mean())
        assert interval is None
        assert params
        assert rain_trained.calibration is not None
        assert len(rain_trained.calibration["reliability_bins"]) == 10
        assert rain_trained.calibration["method"] in {"sigmoid", "isotonic", "uncalibrated"}
        probability = train._positive_proba(model, test_df[features])
        assert np.all((probability >= 0.0) & (probability <= 1.0))
        assert set(diagnostics) == {
            "by_city",
            "by_hour_of_day",
            "by_rain_bucket",
            "drift_psi",
        }

    def test_feature_presence_filter_runs_on_train_df_only(self, split):
        frame, train_df, val_df, test_df = split
        t_df = train_df.copy()
        v_df = val_df.copy()
        te_df = test_df.copy()
        # Feature 0% present in train_df, 100% present in val/test (>50% in combined df).
        t_df["future_only_sensor"] = np.nan
        v_df["future_only_sensor"] = 1.0
        te_df["future_only_sensor"] = 1.0
        full = pd.concat([t_df, v_df, te_df], ignore_index=True)

        res = train.train_temperature_prediction_model(full, t_df, v_df, te_df, 1)
        assert "future_only_sensor" not in res[6]

    def test_temperature_cqr_calibration_is_honestly_out_of_sample(self):
        rng = np.random.default_rng(42)
        base = datetime(2026, 1, 1)
        rows = []
        # 200 hours x 2 cities -> enough for 24h purge + CQR quantile models.
        for h in range(200):
            for idx, city in enumerate(("Madrid", "Valencia")):
                temp = 12.0 + 0.08 * h + 3.0 * np.sin(2 * np.pi * h / 24.0) + idx
                noise = rng.normal(0.0, 0.5)
                rows.append(
                    {
                        "city": city,
                        "timestamp": base + timedelta(hours=h),
                        "temperature": temp,
                        "humidity": 55.0 + rng.normal(0.0, 5.0),
                        "pressure": 1013.0,
                        "pressure_msl": 1015.0,
                        "wind_speed": 4.0 + abs(rng.normal(0.0, 1.0)),
                        "precipitation": 0.0,
                        "rain": 0.0,
                        "hour": float(h % 24),
                        "target_temp_1h": temp + 0.5 + noise,
                        "target_will_rain_1h": 0.0,
                    }
                )
        frame = pd.DataFrame(rows)
        train_df, val_df, test_df, split_meta = train.temporal_split(frame)
        assert split_meta["purge_hours"] == 24

        # Inject extreme +10C shift into test targets ONLY: if intervals were fitted
        # on test_df (in-sample), coverage would still read ~0.8; honest out-of-sample
        # calibration fitted on val_df must report near-0 coverage on the shifted test_df!
        shifted_test = test_df.copy()
        shifted_test["target_temp_1h"] = shifted_test["target_temp_1h"] + 15.0

        result = train.train_temperature_prediction_model(frame, train_df, val_df, shifted_test, 1)
        assert result.target_mode == "residual"
        assert result.calibration["method"] == "cqr"
        assert result.quantile_models is not None
        assert result.calibration["val_coverage"] >= 0.75
        assert result.calibration["test_coverage"] < 0.25
        assert result[3]["coverage"] == pytest.approx(result.calibration["test_coverage"])
        assert result.calibration["mean_width"] > 0.0

    def test_rain_single_class_dry_summer_test_split_does_not_crash(self, split):
        frame, train_df, val_df, test_df = split
        dry_test = test_df.copy()
        dry_test["target_will_rain_1h"] = 0.0

        result = train.train_rain_prediction_model(frame, train_df, val_df, dry_test, 1)
        metrics = result[3]

        assert metrics["auc_roc"] is None
        assert metrics["auc_pr"] is None
        assert np.isfinite(metrics["brier"])
        assert np.isfinite(metrics["log_loss"])
        assert metrics["prevalence"] == pytest.approx(0.0)
        assert metrics["skill_score"] is None
        assert len(result.calibration["reliability_bins"]) == 10

    def test_rain_hgb_permutation_importance_uses_roc_auc_not_accuracy(self, monkeypatch):
        rng = np.random.default_rng(11)
        X = pd.DataFrame(rng.normal(size=(40, 3)), columns=["f0", "f1", "f2"])
        y = (X["f0"].to_numpy() > 0.0).astype(float)
        model = train._make_plain_pipeline(
            train.HistGradientBoostingClassifier(max_iter=20, random_state=0)
        ).fit(X, y)

        seen_scoring: list = []
        import sklearn.inspection as sk_insp

        real_pi = sk_insp.permutation_importance

        def capture_pi(*args, **kwargs):
            seen_scoring.append(kwargs.get("scoring"))
            return real_pi(*args, **kwargs)

        monkeypatch.setattr(sk_insp, "permutation_importance", capture_pi)
        important = train._feature_importance(model, ["f0", "f1", "f2"], X, y, kind="rain")

        assert seen_scoring == ["roc_auc"]
        assert important[0][0] == "f0"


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
            calibration={"method": "cqr", "level": 0.8, "test_coverage": 0.81, "mean_width": 3.4},
            data_snapshot={"rows": 100, "features": ["temperature", "humidity"]},
            diagnostics={"drift_psi": {"temperature": 0.08}},
            target_mode="residual",
            training_duration_seconds=2.5,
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
        assert inserted["timestamp"].tzinfo == timezone.utc
        assert isinstance(inserted["_id"], ObjectId)
        assert inserted["metrics"]["skill_score"] == 0.5
        assert inserted["metrics"]["n_test"] == 10
        assert inserted["feature_importance"] == [{"name": "temperature", "importance": 0.9}]
        assert inserted["params"] == {"max_depth": 5}
        assert inserted["split"] == {"kind": "temporal"}
        assert inserted["interval"] == {"level": 0.8, "lower_offset": -2.0, "upper_offset": 2.5}
        assert inserted["calibration"]["method"] == "cqr"
        assert inserted["data_snapshot"] == {"rows": 100, "features": ["temperature", "humidity"]}
        assert inserted["diagnostics"] == {"drift_psi": {"temperature": 0.08}}

        # Lineage integrity metadata: SHA-256 matches uploaded bytes, schema hash present.
        lineage = inserted["lineage"]
        assert lineage["git_sha"] == "abc123"
        assert lineage["target_mode"] == "residual"
        assert lineage["training_duration_seconds"] == pytest.approx(2.5)
        assert lineage["feature_schema_hash"] == artifacts.feature_schema_hash(
            ["temperature", "humidity"]
        )
        assert lineage["artifact_sha256"] == artifacts.compute_sha256(fs.puts[0]["data"])
        assert lineage["artifact_bytes"] == len(fs.puts[0]["data"])
        assert "sklearn" in lineage["runtime"]

        # One artifact, uploaded under the registry's id and the model's name.
        assert len(fs.puts) == 1
        assert fs.puts[0]["id"] == inserted["gridfs_file_id"]
        assert fs.puts[0]["filename"] == artifacts.artifact_filename(
            inserted["model_name"], inserted["version"]
        )

        payload = artifacts.load_payload(
            fs.puts[0]["data"], expected_sha256=lineage["artifact_sha256"]
        )
        assert payload["format"] == ARTIFACT_FORMAT
        assert payload["kind"] == "temperature"
        assert payload["horizon"] == 1
        assert payload["features"] == ["temperature", "humidity"]
        assert payload["target_mode"] == "residual"
        assert payload["baseline_feature"] == "temperature"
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

    def test_main_passes_rain_feature_cols_to_rain_save_model(self, monkeypatch):
        frame = _horizon_isolation_frame()
        monkeypatch.setattr(train, "FEATURES_CONFIG", {"target_horizons": [1]})
        monkeypatch.setattr(train, "load_features", lambda db: frame)
        saved_features: dict[str, list[str]] = {}

        monkeypatch.setattr(
            train,
            "train_temperature_prediction_model",
            lambda *a: (
                MagicMock(),
                "ElasticNet",
                [],
                {"rmse": 1.0},
                {},
                None,
                ["temperature"],
                {},
            ),
        )
        monkeypatch.setattr(
            train,
            "train_rain_prediction_model",
            lambda *a: (
                MagicMock(),
                "RandomForestClassifier",
                [],
                {"brier": 0.1},
                {},
                None,
                ["temperature", "rain_only_feature"],
                {},
            ),
        )
        monkeypatch.setattr(
            train,
            "save_model",
            lambda _m, _n, **kw: saved_features.setdefault(kw["target"], kw["features"]),
        )
        monkeypatch.setattr(train, "_log_to_mlflow", lambda **kw: None)
        monkeypatch.setattr(train, "temporal_split", lambda df: (df, df, df, {"kind": "temporal"}))

        train.main(client=MagicMock())

        assert saved_features["temperature"] == ["temperature"]
        assert saved_features["rain"] == ["temperature", "rain_only_feature"]


# ---------------------------------------------------------------------------
# Phase 2D: Native float32 HGB, Ridge MOS blend, capped importance, compaction
# ---------------------------------------------------------------------------


class TestPhase2DModelingUpgrades:
    def test_native_hgb_pipeline_skips_redundant_imputer_and_scaler(self):
        hgb_pipe = train._make_plain_pipeline(HistGradientBoostingRegressor(random_state=0))
        assert list(hgb_pipe.named_steps) == ["model"]

        rf_pipe = train._make_plain_pipeline(train.RandomForestRegressor(random_state=0))
        assert list(rf_pipe.named_steps) == ["imputer", "scaler", "model"]

        # Native HGB handles NaN features directly on float32 matrices.
        frame = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0], "b": [10.0, 20.0, np.nan, 40.0]})
        matrix = train._numeric_matrix(frame, ["a", "b"])
        assert matrix["a"].dtype == np.float32
        assert matrix["b"].dtype == np.float32
        hgb_pipe.fit(matrix, np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
        assert np.isfinite(hgb_pipe.predict(matrix)).all()

    def test_convex_ridge_blend_prevents_tree_boundary_clipping_and_serializes(self):
        from sklearn.linear_model import Ridge

        from pipeline.blending import ResidualBlendRegressor, solve_convex_blend_weight

        # Pure optimal blend between noisy tree and linear predictions lies in [0.5, 1.0].
        y_val = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        p_hgb = np.array([1.4, 2.4, 3.4, 4.4, 5.4])
        p_lin = np.array([0.6, 1.6, 2.6, 3.6, 4.6])
        w_star = solve_convex_blend_weight(p_hgb, p_lin, y_val, min_weight=0.5)
        assert w_star == pytest.approx(0.5)

        # Extrapolation beyond train max: pure HGB clips flat, Ridge blend extrapolates!
        X_tr = pd.DataFrame({"t": np.linspace(0.0, 30.0, 120, dtype=np.float32)})
        y_tr = 2.0 * X_tr["t"].to_numpy()
        hgb = train._make_plain_pipeline(
            HistGradientBoostingRegressor(max_iter=50, max_depth=4, random_state=42)
        ).fit(X_tr, y_tr)
        ridge = train._make_plain_pipeline(Ridge(alpha=1.0)).fit(X_tr, y_tr)
        blended = ResidualBlendRegressor(primary=hgb, linear=ridge, weight=0.75)

        extreme_x = pd.DataFrame({"t": np.array([45.0], dtype=np.float32)})
        hgb_extreme = float(hgb.predict(extreme_x)[0])
        blend_extreme = float(blended.predict(extreme_x)[0])
        assert blend_extreme > hgb_extreme + 5.0  # escapes tree leaf-boundary plateau

        # Round-trip through compressed joblib payload cleanly.
        raw = artifacts.dump_payload(
            {
                "format": ARTIFACT_FORMAT,
                "kind": "temperature",
                "horizon": 1,
                "features": ["t"],
                "pipeline": blended,
            }
        )
        restored = artifacts.load_payload(raw)["pipeline"]
        assert float(restored.predict(extreme_x)[0]) == pytest.approx(blend_extreme)

    def test_permutation_importance_caps_max_samples_at_3000(self, monkeypatch):
        rng = np.random.default_rng(7)
        X = pd.DataFrame(rng.normal(size=(5000, 3)).astype(np.float32), columns=["f0", "f1", "f2"])
        y = (X["f0"].to_numpy() * 2.0).astype(np.float32)
        model = train._make_plain_pipeline(
            HistGradientBoostingRegressor(max_iter=15, random_state=0)
        ).fit(X.iloc[:200], y[:200])

        seen_max_samples: list = []
        import sklearn.inspection as sk_insp

        real_pi = sk_insp.permutation_importance

        def capture_pi(*args, **kwargs):
            seen_max_samples.append(kwargs.get("max_samples"))
            return real_pi(*args, **kwargs)

        monkeypatch.setattr(sk_insp, "permutation_importance", capture_pi)
        train._feature_importance(model, ["f0", "f1", "f2"], X, y, kind="temperature")

        assert len(seen_max_samples) == 1
        assert isinstance(seen_max_samples[0], int)
        assert seen_max_samples[0] <= 3000

    def test_load_features_materializes_compact_base_documents(self):
        base = datetime(2026, 6, 1)
        docs = []
        for city, lat, lon in (("Madrid", 40.42, -3.70), ("Valencia", 39.47, -0.38)):
            for h in range(30):
                docs.append(
                    {
                        "city": city,
                        "timestamp": base + timedelta(hours=h),
                        "hour": h % 24,
                        "temperature": 18.0 + 0.5 * h,
                        "humidity": 55,
                        "pressure": 1012.0,
                        "pressure_msl": 1015.0,
                        "wind_speed": 5.0,
                        "wind_direction": 270,
                        "rain": 0,
                        "precipitation": 0,
                        "cloud_cover": 20,
                        "latitude": lat,
                        "longitude": lon,
                    }
                )
        db = {"weather_features": _FakeCollection(docs)}
        out = train.load_features(db)

        assert len(out) == 60
        assert "solar_elev" in out.columns
        assert "vpd" in out.columns
        assert "theta_e" in out.columns
        assert "temperature_lag_1h" in out.columns
        assert "upwind_temp_diff" in out.columns
        assert "target_temp_1h" in out.columns
        assert "target_will_rain_1h" in out.columns
        assert out["temperature"].dtype == np.float32

    def test_load_features_materializes_mixed_legacy_wide_and_compact_documents(self):
        """Regression (P0-1): mixed wide+compact docs populate compact targets & features."""
        base = datetime(2026, 6, 1)
        docs = []
        for city, lat, lon in (("Madrid", 40.42, -3.70), ("Valencia", 39.47, -0.38)):
            # 120h of legacy wide docs carrying pre-existing derived & target columns
            # (including solar_elev + temperature_lag_1h + upwind_temp_diff).
            for h in range(120):
                temp = 15.0 + 0.1 * h
                rain = 1.0 if h % 6 == 0 else 0.0
                doc = {
                    "city": city,
                    "timestamp": base + timedelta(hours=h),
                    "hour": h % 24,
                    "temperature": temp,
                    "humidity": 55,
                    "pressure": 1012.0,
                    "pressure_msl": 1015.0,
                    "wind_speed": 5.0,
                    "wind_direction": 270,
                    "rain": rain,
                    "precipitation": rain,
                    "cloud_cover": 20,
                    "latitude": lat,
                    "longitude": lon,
                    "hour_sin": 0.5,
                    "vpd": 1.1,
                    "solar_elev": 25.0,
                    "temperature_lag_1h": temp - 0.1 if h > 0 else None,
                    "upwind_temp_diff": 0.2,
                }
                for horizon in train.FEATURES_CONFIG["target_horizons"]:
                    # Last `horizon` legacy docs had null targets before compact rollout;
                    # earlier legacy docs carry distinct sentinel values to verify preservation.
                    if h + horizon < 120:
                        doc[f"target_temp_{horizon}h"] = 100.0 + float(h) + float(horizon)
                        doc[f"target_will_rain_{horizon}h"] = 1.0
                    else:
                        doc[f"target_temp_{horizon}h"] = None
                        doc[f"target_will_rain_{horizon}h"] = None
                docs.append(doc)

            # 80h of new compact 26-field base docs (zero derived or target columns).
            for h in range(120, 200):
                temp = 15.0 + 0.1 * h
                rain = 2.0 if h % 5 == 0 else 0.0
                docs.append(
                    {
                        "city": city,
                        "timestamp": base + timedelta(hours=h),
                        "hour": h % 24,
                        "temperature": temp,
                        "humidity": 58,
                        "pressure": 1013.0,
                        "pressure_msl": 1016.0,
                        "wind_speed": 6.0,
                        "wind_direction": 260,
                        "rain": rain,
                        "precipitation": rain,
                        "cloud_cover": 30,
                        "latitude": lat,
                        "longitude": lon,
                    }
                )

        db = {"weather_features": _FakeCollection(docs)}
        out = train.load_features(db)

        assert len(out) == 400
        compact_cutoff = pd.Timestamp(base + timedelta(hours=120))
        compact_rows = out[out["timestamp"] >= compact_cutoff]
        assert len(compact_rows) == 160

        # Derived SOTA, lag & spatial features populated on compact rows (no all-NaN drop).
        assert compact_rows["solar_elev"].notna().all()
        assert compact_rows["temperature_lag_1h"].notna().all()
        assert compact_rows["vpd"].notna().all()
        assert compact_rows["pressure_anom"].notna().all()
        # Westerly wind (260 deg) puts Madrid upwind of Valencia -> 100% populated on Valencia.
        valencia_compact = compact_rows[compact_rows["city"] == "Valencia"]
        assert valencia_compact["upwind_temp_diff"].notna().all()

        # Non-tail compact rows have populated temp + rain targets (last 1h per city is NaN).
        non_tail_1h = compact_rows[
            compact_rows["timestamp"] < pd.Timestamp(base + timedelta(hours=199))
        ]
        assert len(non_tail_1h) == 158
        assert non_tail_1h["target_temp_1h"].notna().all()
        assert non_tail_1h["target_will_rain_1h"].notna().all()

        non_tail_24h = compact_rows[
            compact_rows["timestamp"] < pd.Timestamp(base + timedelta(hours=176))
        ]
        assert len(non_tail_24h) == 112
        assert non_tail_24h["target_temp_24h"].notna().all()
        assert non_tail_24h["target_will_rain_24h"].notna().all()

        # Pre-existing legacy targets are preserved verbatim on legacy non-boundary rows.
        madrid_h10 = out[
            (out["city"] == "Madrid")
            & (out["timestamp"] == pd.Timestamp(base + timedelta(hours=10)))
        ]
        assert float(madrid_h10["target_temp_1h"].iloc[0]) == pytest.approx(111.0)
        assert float(madrid_h10["target_will_rain_1h"].iloc[0]) == pytest.approx(1.0)

        # Boundary legacy row (h=119) gets its previously-null 1h target filled from compact h=120!
        madrid_h119 = out[
            (out["city"] == "Madrid")
            & (out["timestamp"] == pd.Timestamp(base + timedelta(hours=119)))
        ]
        assert float(madrid_h119["target_temp_1h"].iloc[0]) == pytest.approx(27.0, abs=1e-4)
