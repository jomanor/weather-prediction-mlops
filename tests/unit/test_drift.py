"""Unit tests for ``pipeline/drift.py`` -- online covariate drift monitoring."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import mongomock
import numpy as np
import pandas as pd
import pytest
from bson import BSON

from pipeline import drift, settings


def _weather_frame(
    n: int = 120,
    *,
    start: datetime = datetime(2026, 1, 1, tzinfo=timezone.utc),
    temp_offset: float = 0.0,
    pressure_offset: float = 0.0,
    rain_prob: float = 0.05,
    seed: int = 7,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rain = np.where(rng.random(n) < rain_prob, rng.uniform(0.2, 6.0, size=n), 0.0)
    return pd.DataFrame(
        {
            "timestamp": [start + timedelta(hours=i) for i in range(n)],
            "temperature": rng.normal(20.0 + temp_offset, 3.0, size=n),
            "pressure_msl": rng.normal(1015.0 + pressure_offset, 4.0, size=n),
            "humidity": np.clip(rng.normal(60.0, 10.0, size=n), 5.0, 100.0),
            "wind_speed": np.abs(rng.normal(8.0, 3.0, size=n)),
            "rain": rain,
        }
    )


class TestStatisticalMetrics:
    def test_identical_distributions_produce_zero_psi_ks_and_wasserstein(self):
        values = np.linspace(10.0, 30.0, 100)

        psi = drift.compute_quantile_psi(values, values)
        ks_stat, ks_p = drift.compute_ks_statistic(values, values)
        emd = drift.compute_wasserstein_distance(values, values)

        assert psi == pytest.approx(0.0, abs=1e-9)
        assert ks_stat == pytest.approx(0.0)
        assert ks_p == pytest.approx(1.0)
        assert emd == pytest.approx(0.0)
        assert drift.drift_status(psi) == "ok"

    def test_shifted_distribution_flags_drift_and_measures_physical_shift(self):
        ref = np.linspace(10.0, 20.0, 200)
        shifted = ref + 5.0

        psi = drift.compute_quantile_psi(ref, shifted)
        ks_stat, ks_p = drift.compute_ks_statistic(ref, shifted)
        emd = drift.compute_wasserstein_distance(ref, shifted)

        assert psi is not None and psi >= drift.PSI_DRIFT_THRESHOLD
        assert drift.drift_status(psi) == "drift"
        assert ks_stat is not None and ks_stat >= 0.45
        assert ks_p is not None and ks_p < 0.01
        assert emd == pytest.approx(5.0, rel=1e-3)

    def test_zero_inflated_rain_handles_sparse_events_without_collapsing(self):
        rng = np.random.default_rng(1)
        dry_ref = np.where(rng.random(200) < 0.04, rng.uniform(0.5, 5.0, size=200), 0.0)
        wet_cur = np.where(rng.random(200) < 0.55, rng.uniform(0.5, 8.0, size=200), 0.0)

        psi_same = drift.compute_quantile_psi(dry_ref, dry_ref, feature_name="rain")
        psi_wet = drift.compute_quantile_psi(dry_ref, wet_cur, feature_name="rain")

        assert psi_same == pytest.approx(0.0, abs=1e-9)
        assert psi_wet is not None and psi_wet > drift.PSI_DRIFT_THRESHOLD

    def test_sparse_or_constant_features_return_none(self):
        constant = np.full(50, 1013.0)
        sparse = np.array([1.0, 2.0, 3.0])
        normal = np.arange(50, dtype=float)

        assert drift.compute_quantile_psi(constant, normal) is None
        assert drift.compute_quantile_psi(normal, sparse) is None
        assert drift.drift_status(None) == "insufficient_data"
        assert drift.compute_ks_statistic([1.0], [2.0]) == (None, None)
        assert drift.compute_wasserstein_distance([], [1.0, 2.0]) is None


class TestReferenceDistribution:
    def test_reference_distribution_is_compact_finite_and_matches_live_psi(self):
        ref_df = _weather_frame(200, seed=10)
        cur_df = _weather_frame(120, temp_offset=4.0, seed=20)

        ref_dist = drift.build_reference_distribution(ref_df)
        assert set(ref_dist) == set(drift.CORE_DRIFT_FEATURES)
        BSON.encode(ref_dist)  # all inner edges and probs must be finite BSON primitives

        for col, spec in ref_dist.items():
            assert sum(spec["bin_probs"]) == pytest.approx(1.0)
            assert all(np.isfinite(spec["inner_edges"]))
            assert set(spec["quantiles"]) == {"p10", "p25", "p50", "p75", "p90"}

        from_ref = drift.compute_drift_from_reference(ref_dist, cur_df)
        direct = drift.compute_feature_drift(ref_df, cur_df)
        for col in drift.CORE_DRIFT_FEATURES:
            assert from_ref[col]["psi"] == pytest.approx(direct[col]["psi"], rel=1e-6)


class TestDriftReportAndPersistence:
    def test_build_drift_report_is_bson_encodable_and_utc_aware(self):
        ref_df = _weather_frame(180, temp_offset=0.0, seed=1)
        cur_df = _weather_frame(100, temp_offset=6.0, pressure_offset=-8.0, seed=2)
        now = datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc)

        report = drift.build_drift_report(ref_df, cur_df, now=now)
        BSON.encode(report)

        assert report["generated_at"] == now
        assert report["generated_at"].tzinfo == timezone.utc
        assert set(report["features"]) == set(drift.CORE_DRIFT_FEATURES)
        assert set(report["drift_psi"]) == set(drift.CORE_DRIFT_FEATURES)
        assert report["overall_status"] == "drift"
        assert report["max_psi"] >= drift.PSI_DRIFT_THRESHOLD
        assert report["features"]["temperature"]["wasserstein"] == pytest.approx(6.0, abs=1.5)
        assert report["features"]["pressure_msl"]["ks_stat"] > 0.5

    def test_run_drift_check_persists_to_drift_reports_and_prunes_old_docs(self):
        db = mongomock.MongoClient()[settings.DB_NAME]
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        # 20 days reference + 7 days shifted serving window
        ref = _weather_frame(20 * 24, start=start, temp_offset=0.0, seed=3)
        srv = _weather_frame(
            7 * 24,
            start=start + timedelta(days=20),
            temp_offset=5.0,
            seed=4,
        )
        combined = pd.concat([ref, srv], ignore_index=True)
        db[settings.FEATURES_COLLECTION].insert_many(combined.to_dict("records"))

        # Dry run computes report without touching drift_reports.
        dry = drift.run_drift_check(db, dry_run=True)
        assert dry["overall_status"] == "drift"
        assert db[settings.DRIFT_REPORTS_COLLECTION].count_documents({}) == 0

        # Persist 3 reports with keep_reports=2 -> oldest pruned.
        for idx in range(3):
            moment = datetime(2026, 1, 28, idx, 0, tzinfo=timezone.utc)
            rep = drift.build_drift_report(ref, srv, now=moment)
            drift.persist_drift_report(db, rep, keep_reports=2)

        assert db[settings.DRIFT_REPORTS_COLLECTION].count_documents({}) == 2
        stored_ids = {doc["_id"] for doc in db[settings.DRIFT_REPORTS_COLLECTION].find({})}
        assert "drift_20260128_000000" not in stored_ids

        # End-to-end run_drift_check persists cleanly.
        live_report = drift.run_drift_check(
            db, now=datetime(2026, 1, 28, 12, 0, tzinfo=timezone.utc), dry_run=False
        )
        assert (
            db[settings.DRIFT_REPORTS_COLLECTION].find_one({"_id": live_report["_id"]}) is not None
        )

    def test_empty_features_collection_returns_insufficient_data(self):
        db = mongomock.MongoClient()[settings.DB_NAME]
        report = drift.run_drift_check(db, dry_run=True)

        assert report["overall_status"] == "insufficient_data"
        assert report["max_psi"] is None
        assert report["n_reference"] == 0
        assert report["n_serving"] == 0
