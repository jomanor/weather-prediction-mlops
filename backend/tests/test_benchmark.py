"""Benchmark math, series joining and the service contract shape."""

from datetime import datetime, timedelta, timezone

import pytest

from app.repositories.weather_repo import WeatherRepository
from app.schemas.city import City
from app.schemas.predictions import Prediction
from app.schemas.weather import CurrentWeather
from app.services.aemet import AEMET_INE_CODES, AemetForecast, AemetService
from app.services.benchmark import (
    AEMET_SUMMARY_COLD_LIMIT,
    PRIMARY_AEMET_CITIES,
    BenchmarkService,
    CityDataNotFound,
    build_series,
    compute_metrics,
    compute_rain_metrics,
)
from tests.fakes import (
    FakeAemetService,
    FakeCityRepository,
    FakeMongoCollection,
    FakeMongoDb,
    FakePredictionRepository,
    FakeWeatherRepository,
)

UTC = timezone.utc


# ---------------------------------------------------------------------------
# Metric math
# ---------------------------------------------------------------------------


def test_metrics_on_empty_input_are_null():
    metrics = compute_metrics([])
    assert metrics.mae is None
    assert metrics.rmse is None
    assert metrics.bias is None
    assert metrics.n == 0


def test_metrics_ignore_pairs_with_missing_values():
    pairs = [
        (20.0, None),
        (None, 21.0),
        (None, None),
    ]
    metrics = compute_metrics(pairs)
    assert metrics.n == 0
    assert metrics.mae is None


def test_metrics_use_only_complete_pairs():
    pairs = [
        (10.0, 12.0),  # +2
        (20.0, 18.0),  # -2
        (None, 99.0),  # dropped
        (30.0, None),  # dropped
    ]
    metrics = compute_metrics(pairs)

    assert metrics.n == 2
    assert metrics.mae == 2.0
    assert metrics.rmse == 2.0
    assert metrics.bias == 0.0


def test_metrics_known_values():
    pairs = [(21.0, 21.5), (20.0, 20.4)]
    metrics = compute_metrics(pairs)

    assert metrics.n == 2
    assert metrics.mae == 0.45
    assert metrics.rmse == 0.45  # sqrt((0.25 + 0.16) / 2) = 0.4528 -> 0.45
    assert metrics.bias == 0.45


def test_bias_keeps_its_sign():
    metrics = compute_metrics([(10.0, 9.0)])
    assert metrics.bias == -1.0
    assert metrics.mae == 1.0


# ---------------------------------------------------------------------------
# Series joining
# ---------------------------------------------------------------------------


def test_series_joins_on_timestamp_and_nulls_missing_side():
    t0 = datetime(2026, 9, 23, 10, 0, tzinfo=UTC)
    t1 = t0 + timedelta(hours=1)
    t2 = t0 + timedelta(hours=2)

    series = build_series(
        observed={t0: 20.0, t1: 21.0},
        model={t1: 21.5, t2: 22.5},
        aemet={t0: 20.2},
    )

    assert [point.timestamp for point in series] == [t0, t1, t2]

    assert series[0].observed == 20.0
    assert series[0].model is None
    assert series[0].aemet == 20.2
    assert series[0].residual_model is None
    assert series[0].residual_aemet == 0.2

    assert series[1].residual_model == 0.5
    assert series[1].residual_aemet is None

    assert series[2].observed is None
    assert series[2].model == 22.5
    assert series[2].residual_model is None


def test_series_is_empty_when_everything_is_missing():
    assert build_series({}, {}, {}) == []


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


@pytest.fixture
def service(weather_repo, prediction_repo, aemet):
    return BenchmarkService(weather_repo, prediction_repo, aemet)


async def test_city_benchmark_shape(service, now, aemet_temps):
    response = await service.city_benchmark("Madrid", hours=24, now=now)

    assert response.city == "Madrid"
    assert response.hours == 24
    assert response.generated_at == now
    assert response.aemet.available is True
    assert response.aemet.error is None
    assert len(response.series) == 3

    # Valid-time alignment for horizon=1:
    # - now-2h: observed 20.0, model None (no source=now-3h), aemet 20.2 (+0.2)
    # - now-1h: observed 21.0, model 20.4 (source=now-2h + 1h, residual -0.6), aemet 21.8 (+0.8)
    # - now:    observed 22.0, model 21.5 (source=now-1h + 1h, residual -0.5), aemet None
    oldest, middle, newest = response.series
    assert oldest.observed == 20.0
    assert oldest.model is None
    assert oldest.aemet == 20.2
    assert oldest.residual_model is None
    assert oldest.residual_aemet == 0.2

    assert middle.observed == 21.0
    assert middle.model == 20.4
    assert middle.aemet == 21.8
    assert middle.residual_model == -0.6
    assert middle.residual_aemet == 0.8

    assert newest.observed == 22.0
    assert newest.model == 21.5
    assert newest.residual_model == -0.5

    assert response.metrics.model.n == 2
    assert response.metrics.model.mae == 0.55
    assert response.metrics.model.bias == -0.55
    assert response.metrics.aemet.n == 2
    assert response.metrics.aemet.mae == 0.5


async def test_city_benchmark_marks_aemet_unavailable(weather_repo, prediction_repo, now):
    aemet = FakeAemetService(error="AEMET request failed: boom")
    service = BenchmarkService(weather_repo, prediction_repo, aemet)

    response = await service.city_benchmark("Madrid", hours=24, now=now)

    assert response.aemet.available is False
    assert response.aemet.error == "AEMET request failed: boom"
    assert all(point.aemet is None for point in response.series)
    assert response.metrics.aemet.n == 0
    assert response.metrics.aemet.mae is None
    # observed vs model is unaffected
    assert response.metrics.model.n == 2


async def test_city_benchmark_without_data_raises(now):
    service = BenchmarkService(
        FakeWeatherRepository([]), FakePredictionRepository([]), FakeAemetService()
    )
    with pytest.raises(CityDataNotFound):
        await service.city_benchmark("Madrid", hours=24, now=now)


async def test_city_benchmark_ignores_data_outside_the_window(service, now):
    # A 1h window [now-1h, now] excludes the observation at now-2h (leaving 2
    # observed points: now-1h and now); both h=1 predictions issued at now-2h
    # and now-1h have valid times inside [now-1h, now].
    response = await service.city_benchmark("Madrid", hours=1, now=now)
    assert len(response.series) == 2
    assert response.series[0].timestamp == now - timedelta(hours=1)
    assert response.metrics.model.n == 2
    assert response.metrics.aemet.n == 1


async def test_summary_lists_each_city(service, now):
    summary = await service.summary(hours=24, now=now)

    assert summary.generated_at == now
    assert summary.aemet_configured is True
    assert [entry.city for entry in summary.cities] == ["Madrid"]
    assert summary.cities[0].n == 3
    assert summary.cities[0].model.mae == 0.55
    assert summary.cities[0].aemet.mae == 0.5


async def test_summary_skips_cities_without_data(now):
    service = BenchmarkService(
        FakeWeatherRepository([]), FakePredictionRepository([]), FakeAemetService()
    )
    summary = await service.summary(hours=24, now=now)
    assert summary.cities == []


async def test_summary_reports_unconfigured_aemet(weather_repo, prediction_repo, now):
    aemet = FakeAemetService(configured=False)
    service = BenchmarkService(weather_repo, prediction_repo, aemet)
    summary = await service.summary(hours=24, now=now)
    assert summary.aemet_configured is False


# ---------------------------------------------------------------------------
# Rain benchmark math & alignment
# ---------------------------------------------------------------------------


def test_rain_metrics_empty_and_invalid_inputs():
    empty = compute_rain_metrics([])
    assert empty.n_samples == 0
    assert empty.rain_events == 0
    assert empty.prevalence is None
    assert empty.model_brier is None
    assert empty.climatology_brier is None
    assert empty.persistence_brier is None
    assert empty.brier_skill is None
    assert empty.hit_rate is None
    assert empty.recall is None
    assert empty.false_alarm_rate is None
    assert empty.mean_predicted_prob is None
    assert empty.auc_roc is None

    invalid = compute_rain_metrics(
        [
            (None, 0.4, False),
            (True, None, True),
            (True, -0.1, True),
            (False, 1.2, False),
            (True, float("nan"), True),
        ]
    )
    assert invalid.n_samples == 0
    assert invalid.model_brier is None


def test_rain_metrics_single_class_dry_and_wet():
    all_dry = compute_rain_metrics([(False, 0.1, False), (False, 0.2, True)])
    assert all_dry.n_samples == 2
    assert all_dry.rain_events == 0
    assert all_dry.prevalence == 0.0
    assert all_dry.model_brier == 0.025  # (0.01 + 0.04) / 2
    assert all_dry.climatology_brier == 0.0
    assert all_dry.persistence_brier == 0.5  # (0 + 1) / 2
    assert all_dry.brier_skill is None
    assert all_dry.hit_rate == 1.0
    assert all_dry.recall is None
    assert all_dry.false_alarm_rate == 0.0
    assert all_dry.mean_predicted_prob == 0.15
    assert all_dry.auc_roc is None

    all_wet = compute_rain_metrics([(True, 0.8, None), (True, 0.3, None)])
    assert all_wet.n_samples == 2
    assert all_wet.rain_events == 2
    assert all_wet.prevalence == 1.0
    assert all_wet.climatology_brier == 0.0
    assert all_wet.persistence_brier is None
    assert all_wet.brier_skill is None
    assert all_wet.hit_rate == 0.5
    assert all_wet.recall == 0.5
    assert all_wet.false_alarm_rate is None
    assert all_wet.auc_roc is None


def test_rain_metrics_known_values_and_auc_ties():
    # Perfect separation
    perfect = compute_rain_metrics(
        [
            (False, 0.1, False),
            (False, 0.2, True),
            (True, 0.8, False),
            (True, 0.9, True),
        ]
    )
    assert perfect.n_samples == 4
    assert perfect.rain_events == 2
    assert perfect.prevalence == 0.5
    assert perfect.model_brier == 0.025
    assert perfect.climatology_brier == 0.25
    assert perfect.persistence_brier == 0.5
    assert perfect.brier_skill == 0.9
    assert perfect.hit_rate == 1.0
    assert perfect.recall == 1.0
    assert perfect.false_alarm_rate == 0.0
    assert perfect.mean_predicted_prob == 0.5
    assert perfect.auc_roc == 1.0

    # Partial tie: (0.2, 0), (0.5, 0), (0.5, 1), (0.8, 1) -> AUC = 0.875
    tied = compute_rain_metrics(
        [
            (False, 0.2, None),
            (False, 0.5, None),
            (True, 0.5, None),
            (True, 0.8, None),
        ]
    )
    assert tied.auc_roc == 0.875
    assert tied.hit_rate == 0.75  # 0.5 >= 0.5 -> 1 FP, 2 TP, 1 TN
    assert tied.recall == 1.0
    assert tied.false_alarm_rate == 0.5

    # All equal probabilities -> AUC = 0.5
    all_tied = compute_rain_metrics([(False, 0.4, None), (True, 0.4, None)])
    assert all_tied.auc_roc == 0.5

    # Inverted ranking -> AUC = 0.0
    inverted = compute_rain_metrics([(True, 0.1, None), (False, 0.9, None)])
    assert inverted.auc_roc == 0.0


def test_build_series_populates_rain_threshold_fields():
    t0 = datetime(2026, 9, 23, 10, 0, tzinfo=UTC)
    t1 = t0 + timedelta(hours=1)
    t2 = t0 + timedelta(hours=2)

    series = build_series(
        observed={t0: 15.0, t1: 14.0},
        model={t1: 14.2},
        aemet={},
        observed_rain={t0: 0.1, t1: 0.11},  # threshold is strictly > 0.1 mm
        model_rain={t1: 0.75, t2: 0.3},
    )

    assert [p.timestamp for p in series] == [t0, t1, t2]
    assert series[0].observed_rain_mm == 0.1
    assert series[0].observed_will_rain is False
    assert series[0].model_rain_prob is None

    assert series[1].observed_rain_mm == 0.11
    assert series[1].observed_will_rain is True
    assert series[1].model_rain_prob == 0.75

    assert series[2].observed_rain_mm is None
    assert series[2].observed_will_rain is None
    assert series[2].model_rain_prob == 0.3


async def test_city_benchmark_rain_alignment_horizon_and_persistence():
    now = datetime(2026, 12, 17, 12, 0, tzinfo=UTC)
    # 2h window [10:00, 12:00] with horizon=3 -> predictions issued at [07:00, 09:00].
    # Observation at 07:00 (outside [10:00, 12:00]) supplies persistence for 10:00 target,
    # without leaking into response.series!
    observations = [
        CurrentWeather(
            city="Bilbao", temperature=12.0, precipitation=0.0, observed_at=now - timedelta(hours=5)
        ),  # 07:00 dry (persistence source for 10:00)
        CurrentWeather(
            city="Bilbao", temperature=12.5, precipitation=1.4, observed_at=now - timedelta(hours=3)
        ),  # 09:00 wet (persistence source for 12:00)
        CurrentWeather(
            city="Bilbao", temperature=13.0, precipitation=2.5, observed_at=now - timedelta(hours=2)
        ),  # 10:00 wet (in window)
        CurrentWeather(
            city="Bilbao", temperature=14.0, precipitation=0.05, observed_at=now
        ),  # 12:00 dry <= 0.1 (in window)
    ]
    predictions = [
        Prediction(
            city="Bilbao",
            source_timestamp=now - timedelta(hours=5),  # 07:00 + 3h -> 10:00 (wet)
            prediction_timestamp=now - timedelta(hours=5),
            horizon_hours=3,
            predicted_temperature=13.2,
            predicted_rain=0.85,
        ),
        Prediction(
            city="Bilbao",
            source_timestamp=now - timedelta(hours=3),  # 09:00 + 3h -> 12:00 (dry)
            prediction_timestamp=now - timedelta(hours=3),
            horizon_hours=3,
            predicted_temperature=14.1,
            predicted_rain=0.15,
        ),
        # Wrong horizon must be ignored
        Prediction(
            city="Bilbao",
            source_timestamp=now - timedelta(hours=1),
            prediction_timestamp=now - timedelta(hours=1),
            horizon_hours=1,
            predicted_temperature=14.0,
            predicted_rain=0.99,
        ),
    ]
    service = BenchmarkService(
        FakeWeatherRepository(observations),
        FakePredictionRepository(predictions),
        FakeAemetService(configured=False),
    )

    res = await service.city_benchmark("Bilbao", hours=2, now=now, horizon=3)

    assert [p.timestamp for p in res.series] == [now - timedelta(hours=2), now]
    assert res.series[0].observed_rain_mm == 2.5
    assert res.series[0].observed_will_rain is True
    assert res.series[0].model_rain_prob == 0.85
    assert res.series[1].observed_rain_mm == 0.05
    assert res.series[1].observed_will_rain is False
    assert res.series[1].model_rain_prob == 0.15

    assert res.rain is not None
    assert res.rain.n_samples == 2
    assert res.rain.rain_events == 1
    assert res.rain.prevalence == 0.5
    assert res.rain.model_brier == 0.0225  # (0.15^2 + 0.15^2) / 2
    assert res.rain.climatology_brier == 0.25
    # Persistence flipped on both: 07:00 dry -> 10:00 wet (1.0), 09:00 wet -> 12:00 dry (1.0)
    assert res.rain.persistence_brier == 1.0
    assert res.rain.brier_skill == 0.91
    assert res.rain.hit_rate == 1.0
    assert res.rain.recall == 1.0
    assert res.rain.false_alarm_rate == 0.0
    assert res.rain.mean_predicted_prob == 0.5
    assert res.rain.auc_roc == 1.0


async def test_summary_pools_rain_metrics_across_cities_and_reads_raw_rain_fallback():
    now = datetime(2026, 12, 17, 12, 0, tzinfo=UTC)
    raw = FakeMongoCollection(
        [
            # Madrid: dry (single class -> per-city auc_roc is None)
            {
                "city": "Madrid",
                "timestamp": now - timedelta(hours=1),
                "payload": {
                    "latitude": 40.4,
                    "longitude": -3.7,
                    "current": {"temperature_2m": 15.0, "precipitation": 0.0},
                },
            },
            {
                "city": "Madrid",
                "timestamp": now,
                "payload": {
                    "latitude": 40.4,
                    "longitude": -3.7,
                    "current": {"temperature_2m": 16.0, "precipitation": 0.0},
                },
            },
            # Bilbao: wet using `rain` fallback when `precipitation` is absent
            {
                "city": "Bilbao",
                "timestamp": now - timedelta(hours=1),
                "payload": {
                    "latitude": 43.2,
                    "longitude": -2.9,
                    "current": {"temperature_2m": 12.0, "rain": 0.5},
                },
            },
            {
                "city": "Bilbao",
                "timestamp": now,
                "payload": {
                    "latitude": 43.2,
                    "longitude": -2.9,
                    "current": {"temperature_2m": 12.5, "rain": 1.8},
                },
            },
        ]
    )
    weather_repo = WeatherRepository(FakeMongoDb(raw_weather=raw))
    predictions = [
        Prediction(
            city="Madrid",
            source_timestamp=now - timedelta(hours=1),
            prediction_timestamp=now,
            horizon_hours=1,
            predicted_temperature=16.2,
            predicted_rain=0.1,
        ),
        Prediction(
            city="Bilbao",
            source_timestamp=now - timedelta(hours=1),
            prediction_timestamp=now,
            horizon_hours=1,
            predicted_temperature=12.4,
            predicted_rain=0.9,
        ),
    ]
    city_repo = FakeCityRepository(
        [
            City(name="Bilbao", country="ES", latitude=43.2, longitude=-2.9),
            City(name="Madrid", country="ES", latitude=40.4, longitude=-3.7),
        ]
    )
    service = BenchmarkService(
        weather_repo,
        FakePredictionRepository(predictions),
        FakeAemetService(configured=False),
        city_repo,
    )

    summary = await service.summary(hours=24, now=now, horizon=1)
    by_city = {entry.city: entry for entry in summary.cities}

    # Each individual city is single-class -> per-city AUC is None
    assert by_city["Madrid"].rain is not None
    assert by_city["Madrid"].rain.n_samples == 1
    assert by_city["Madrid"].rain.rain_events == 0
    assert by_city["Madrid"].rain.auc_roc is None

    assert by_city["Bilbao"].rain is not None
    assert by_city["Bilbao"].rain.n_samples == 1
    assert by_city["Bilbao"].rain.rain_events == 1
    assert by_city["Bilbao"].rain.auc_roc is None

    # Pooled summary spans both classes -> network-wide AUC & Brier skill are defined!
    assert summary.rain is not None
    assert summary.rain.n_samples == 2
    assert summary.rain.rain_events == 1
    assert summary.rain.prevalence == 0.5
    assert summary.rain.model_brier == 0.01
    assert summary.rain.climatology_brier == 0.25
    assert summary.rain.persistence_brier == 0.0
    assert summary.rain.brier_skill == 0.96
    assert summary.rain.hit_rate == 1.0
    assert summary.rain.recall == 1.0
    assert summary.rain.false_alarm_rate == 0.0
    assert summary.rain.auc_roc == 1.0


# ---------------------------------------------------------------------------
# 54-city AEMET cold fan-out cap in BenchmarkService.summary()
# ---------------------------------------------------------------------------


async def test_summary_caps_cold_aemet_fanout_to_14_and_prioritizes_primary_cities():
    now = datetime(2026, 12, 17, 12, 0, tzinfo=UTC)
    all_54_cities = sorted(AEMET_INE_CODES)
    assert len(all_54_cities) == 54

    observations = [
        CurrentWeather(city=name, temperature=15.0, precipitation=0.0, observed_at=now)
        for name in all_54_cities
    ]
    predictions = [
        Prediction(
            city=name,
            source_timestamp=now - timedelta(hours=1),
            prediction_timestamp=now,
            horizon_hours=1,
            predicted_temperature=15.5,
            predicted_rain=0.1,
        )
        for name in all_54_cities
    ]
    city_repo = FakeCityRepository(
        [City(name=name, country="ES", latitude=40.0, longitude=-3.0) for name in all_54_cities]
    )
    aemet = FakeAemetService(temps={now: 15.2}, issued_at=now - timedelta(hours=2))
    service = BenchmarkService(
        FakeWeatherRepository(observations),
        FakePredictionRepository(predictions),
        aemet,
        city_repo,
    )

    summary = await service.summary(hours=24, now=now, horizon=1)

    # All 54 cities receive model & rain metrics from the 2 bulk Mongo queries.
    assert len(summary.cities) == 54
    assert all(entry.model.n == 1 for entry in summary.cities)

    # Uncached cold AEMET fan-out is strictly capped at <= 14 and prioritizes primary hubs.
    assert AEMET_SUMMARY_COLD_LIMIT == 14
    assert len(aemet.calls) == 14
    assert set(aemet.calls) == set(PRIMARY_AEMET_CITIES)

    by_city = {entry.city: entry for entry in summary.cities}
    for primary in PRIMARY_AEMET_CITIES:
        assert by_city[primary].aemet.n == 1
    for tail in set(all_54_cities) - set(PRIMARY_AEMET_CITIES):
        assert by_city[tail].aemet.n == 0


async def test_summary_serves_cached_aemet_cities_outside_cold_budget():
    import time

    from app.core.config import Settings

    now = datetime(2026, 12, 17, 12, 0, tzinfo=UTC)
    cities_20 = sorted(AEMET_INE_CODES)[:20]

    observations = [
        CurrentWeather(city=name, temperature=16.0, precipitation=0.0, observed_at=now)
        for name in cities_20
    ]
    predictions = [
        Prediction(
            city=name,
            source_timestamp=now - timedelta(hours=1),
            prediction_timestamp=now,
            horizon_hours=1,
            predicted_temperature=16.4,
            predicted_rain=0.0,
        )
        for name in cities_20
    ]
    city_repo = FakeCityRepository(
        [City(name=name, country="ES", latitude=40.0, longitude=-3.0) for name in cities_20]
    )

    class _CachingAemet(AemetService):
        def __init__(self) -> None:
            super().__init__(
                Settings(_env_file=None, aemet_api_key="test-key", aemet_cache_ttl_seconds=3600)
            )
            self.cold_fetches: list[str] = []

        async def forecast(self, city: str) -> AemetForecast:
            cached = self.get_cached_forecast(city)
            if cached is not None:
                return cached
            self.cold_fetches.append(city)
            res = AemetForecast(available=True, issued_at=now, temps={now: 16.2})
            self._cache[city] = (time.monotonic(), res)
            return res

    aemet = _CachingAemet()
    try:
        # Pre-warm 2 non-primary tail cities before calling summary().
        for warm_city in (cities_20[0], cities_20[1]):
            aemet._cache[warm_city] = (
                time.monotonic(),
                AemetForecast(available=True, issued_at=now, temps={now: 16.1}),
            )

        service = BenchmarkService(
            FakeWeatherRepository(observations),
            FakePredictionRepository(predictions),
            aemet,
            city_repo,
            max_cold_aemet_fetches=5,
        )

        # Pass 1: 2 already-cached cities + 5 cold fetches = 7 cities with AEMET metrics.
        first = await service.summary(hours=24, now=now, horizon=1)
        assert len(aemet.cold_fetches) == 5
        assert sum(1 for entry in first.cities if entry.aemet.n == 1) == 7

        # Pass 2: 7 already-cached cities + next 5 cold fetches = 12 cities with AEMET metrics.
        second = await service.summary(hours=24, now=now, horizon=1)
        assert len(aemet.cold_fetches) == 10
        assert sum(1 for entry in second.cities if entry.aemet.n == 1) == 12
    finally:
        await aemet.aclose()
