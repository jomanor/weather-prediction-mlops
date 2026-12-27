"""Benchmark service: our model vs AEMET vs observed, joined on valid target time.

A model forecast issued at ``source_timestamp`` for ``horizon_hours = h`` predicts
the temperature at valid time ``target_ts = source_timestamp + timedelta(hours=h)``.
All three curves (``observed``, ``model``, ``aemet``) are aligned on that exact
verification instant ``T`` inside ``[now - hours, now]``.
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Iterable
from datetime import datetime, timedelta, timezone
from typing import Final

from fastapi import Depends

from app.repositories.city_repo import CityRepository, get_city_repo, registry_names
from app.repositories.prediction_repo import PredictionRepository, get_prediction_repo
from app.repositories.weather_repo import WeatherRepository, get_weather_repo
from app.schemas.benchmark import (
    AemetStatus,
    BenchmarkResponse,
    BenchmarkSummary,
    CityBenchmark,
    Metrics,
    MetricsPair,
    RainBenchmarkMetrics,
    SeriesPoint,
)
from app.schemas.predictions import Prediction
from app.schemas.weather import CurrentWeather
from app.services.aemet import AemetForecast, AemetService, get_aemet_service

logger = logging.getLogger(__name__)

#: Concurrent AEMET requests when summarising every city (the API rate limits).
AEMET_CONCURRENCY = 4

#: Maximum uncached cold AEMET fetches per ``BenchmarkService.summary()`` call.
#: Bounds upstream fan-out when the registry scales to 54 cities so a cold
#: summary never triggers AEMET OpenData HTTP 429 storms. Already-cached cities
#: are always included at zero cold budget cost.
AEMET_SUMMARY_COLD_LIMIT = 14

#: Primary Spanish hubs prioritized first when cold AEMET fan-out is capped.
PRIMARY_AEMET_CITIES: Final[tuple[str, ...]] = (
    "Madrid",
    "Barcelona",
    "Valencia",
    "Sevilla",
    "Zaragoza",
    "Malaga",
    "Murcia",
    "Palma",
    "Bilbao",
    "Alicante",
    "Granada",
    "Almería",
    "El Ejido",
    "Paterna",
)
_PRIMARY_CITY_RANK: Final[dict[str, int]] = {
    name: idx for idx, name in enumerate(PRIMARY_AEMET_CITIES)
}

#: Observed precipitation threshold (mm) defining a rain event (``rain > 0.1``).
RAIN_EVENT_THRESHOLD_MM = 0.1

#: Probability threshold for binary rain classification metrics.
RAIN_DECISION_THRESHOLD = 0.5


class CityDataNotFound(Exception):
    """Raised when a city has neither observations nor predictions in the window."""


def compute_metrics(pairs: Iterable[tuple[float | None, float | None]]) -> Metrics:
    """MAE / RMSE / bias over the pairs where both sides are non-null.

    ``n`` is the number of such pairs; all metrics are null when there are none.
    """
    errors = [pred - obs for obs, pred in pairs if obs is not None and pred is not None]
    if not errors:
        return Metrics(mae=None, rmse=None, bias=None, n=0)

    count = len(errors)
    mae = sum(abs(error) for error in errors) / count
    rmse = math.sqrt(sum(error * error for error in errors) / count)
    bias = sum(errors) / count
    return Metrics(mae=round(mae, 2), rmse=round(rmse, 2), bias=round(bias, 2), n=count)


def _compute_auc_roc(labels: list[bool], probs: list[float]) -> float | None:
    """Pure-Python rank-based Mann-Whitney U AUC-ROC with average-rank tie handling.

    Returns ``None`` on single-class inputs (all dry or all wet).
    """
    n_total = len(labels)
    n_pos = sum(1 for label in labels if label)
    n_neg = n_total - n_pos
    if n_pos == 0 or n_neg == 0:
        return None

    ordered: list[tuple[float, bool]] = sorted(zip(probs, labels), key=lambda pair: pair[0])
    rank_sum_pos = 0.0
    index = 0
    while index < n_total:
        end = index + 1
        score = ordered[index][0]
        while end < n_total and ordered[end][0] == score:
            end += 1
        avg_rank = (index + 1 + end) / 2.0
        pos_in_group = sum(1 for idx in range(index, end) if ordered[idx][1])
        rank_sum_pos += pos_in_group * avg_rank
        index = end

    u_stat = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    return min(1.0, max(0.0, u_stat / (n_pos * n_neg)))


def compute_rain_metrics(
    samples: Iterable[tuple[bool | None, float | None, bool | None]],
) -> RainBenchmarkMetrics:
    """Probabilistic & binary rain verification over ``(obs_rain, prob, persist_rain)`` tuples.

    Samples with missing observed label or invalid probability outside ``[0, 1]`` are
    ignored. Single-class subsets leave ``brier_skill`` and ``auc_roc`` as ``None``.
    """
    valid: list[tuple[bool, float, bool | None]] = [
        (obs, prob, pers)
        for obs, prob, pers in samples
        if obs is not None and prob is not None and math.isfinite(prob) and 0.0 <= prob <= 1.0
    ]
    if not valid:
        return RainBenchmarkMetrics()

    n_samples = len(valid)
    rain_events = sum(1 for obs, _, _ in valid if obs)
    dry_events = n_samples - rain_events
    prevalence = rain_events / n_samples

    model_brier = sum((prob - (1.0 if obs else 0.0)) ** 2 for obs, prob, _ in valid) / n_samples
    climatology_brier = prevalence * (1.0 - prevalence)

    pers_errors = [
        ((1.0 if pers else 0.0) - (1.0 if obs else 0.0)) ** 2
        for obs, _, pers in valid
        if pers is not None
    ]
    persistence_brier = sum(pers_errors) / len(pers_errors) if pers_errors else None

    brier_skill = 1.0 - (model_brier / climatology_brier) if climatology_brier > 0.0 else None

    tp = sum(1 for obs, prob, _ in valid if obs and prob >= RAIN_DECISION_THRESHOLD)
    tn = sum(1 for obs, prob, _ in valid if not obs and prob < RAIN_DECISION_THRESHOLD)
    fp = sum(1 for obs, prob, _ in valid if not obs and prob >= RAIN_DECISION_THRESHOLD)

    hit_rate = (tp + tn) / n_samples
    recall = tp / rain_events if rain_events > 0 else None
    false_alarm_rate = fp / dry_events if dry_events > 0 else None
    mean_predicted_prob = sum(prob for _, prob, _ in valid) / n_samples
    auc_roc = _compute_auc_roc(
        [obs for obs, _, _ in valid],
        [prob for _, prob, _ in valid],
    )

    return RainBenchmarkMetrics(
        n_samples=n_samples,
        rain_events=rain_events,
        prevalence=round(prevalence, 4),
        model_brier=round(model_brier, 4),
        climatology_brier=round(climatology_brier, 4),
        persistence_brier=None if persistence_brier is None else round(persistence_brier, 4),
        brier_skill=None if brier_skill is None else round(brier_skill, 4),
        hit_rate=round(hit_rate, 4),
        recall=None if recall is None else round(recall, 4),
        false_alarm_rate=None if false_alarm_rate is None else round(false_alarm_rate, 4),
        mean_predicted_prob=round(mean_predicted_prob, 4),
        auc_roc=None if auc_roc is None else round(auc_roc, 4),
    )


def build_series(
    observed: dict[datetime, float],
    model: dict[datetime, float],
    aemet: dict[datetime, float],
    observed_rain: dict[datetime, float] | None = None,
    model_rain: dict[datetime, float] | None = None,
) -> list[SeriesPoint]:
    """Timestamp-joined series, ascending. Residuals are null unless observed is known."""
    rain_obs = observed_rain or {}
    rain_pred = model_rain or {}
    timestamps = sorted(set(observed) | set(model) | set(aemet) | set(rain_obs) | set(rain_pred))
    series: list[SeriesPoint] = []
    for timestamp in timestamps:
        observed_value = observed.get(timestamp)
        model_value = model.get(timestamp)
        aemet_value = aemet.get(timestamp)
        rain_mm = rain_obs.get(timestamp)
        rain_prob = rain_pred.get(timestamp)
        series.append(
            SeriesPoint(
                timestamp=timestamp,
                observed=observed_value,
                model=model_value,
                aemet=aemet_value,
                residual_model=(
                    None
                    if observed_value is None or model_value is None
                    else round(model_value - observed_value, 2)
                ),
                residual_aemet=(
                    None
                    if observed_value is None or aemet_value is None
                    else round(aemet_value - observed_value, 2)
                ),
                observed_rain_mm=rain_mm,
                observed_will_rain=(None if rain_mm is None else rain_mm > RAIN_EVENT_THRESHOLD_MM),
                model_rain_prob=rain_prob,
            )
        )
    return series


def _model_by_valid_time(
    predictions: Iterable[Prediction],
    *,
    horizon: int,
    start: datetime,
    end: datetime,
) -> dict[datetime, float]:
    """Map horizon predictions onto valid time ``source + horizon`` inside ``[start, end]``."""
    by_valid_time: dict[datetime, float] = {}
    for prediction in predictions:
        if prediction.horizon_hours != horizon or prediction.predicted_temperature is None:
            continue
        target_ts = prediction.source_timestamp + timedelta(hours=prediction.horizon_hours)
        if start <= target_ts <= end:
            by_valid_time[target_ts] = prediction.predicted_temperature
    return by_valid_time


def _rain_model_by_valid_time(
    predictions: Iterable[Prediction],
    *,
    horizon: int,
    start: datetime,
    end: datetime,
) -> dict[datetime, float]:
    """Map horizon rain probabilities onto valid time ``source + horizon`` in ``[start, end]``."""
    by_valid_time: dict[datetime, float] = {}
    for prediction in predictions:
        prob = prediction.predicted_rain
        if (
            prediction.horizon_hours != horizon
            or prob is None
            or not math.isfinite(prob)
            or not 0.0 <= prob <= 1.0
        ):
            continue
        target_ts = prediction.source_timestamp + timedelta(hours=prediction.horizon_hours)
        if start <= target_ts <= end:
            by_valid_time[target_ts] = prob
    return by_valid_time


def _collect_rain_samples(
    series: Iterable[SeriesPoint],
    all_rain_by_ts: dict[datetime, float],
    horizon: int,
) -> list[tuple[bool, float, bool | None]]:
    """Pair aligned rain observations & probabilities with persistence at ``source_timestamp``."""
    samples: list[tuple[bool, float, bool | None]] = []
    offset = timedelta(hours=horizon)
    for point in series:
        if point.observed_will_rain is None or point.model_rain_prob is None:
            continue
        source_rain = all_rain_by_ts.get(point.timestamp - offset)
        persistence_will_rain = (
            None if source_rain is None else source_rain > RAIN_EVENT_THRESHOLD_MM
        )
        samples.append((point.observed_will_rain, point.model_rain_prob, persistence_will_rain))
    return samples


class BenchmarkService:
    def __init__(
        self,
        weather_repo: WeatherRepository,
        prediction_repo: PredictionRepository,
        aemet: AemetService,
        city_repo: CityRepository | None = None,
        *,
        max_cold_aemet_fetches: int = AEMET_SUMMARY_COLD_LIMIT,
    ) -> None:
        self._weather = weather_repo
        self._predictions = prediction_repo
        self._aemet = aemet
        self._cities = city_repo
        self._max_cold_aemet_fetches = max(0, max_cold_aemet_fetches)

    async def _active_cities(self) -> list[str]:
        """Resolve active stations from the registry so deleted stations never leak."""
        if self._cities is not None:
            cities = await self._cities.list()
            names = sorted({city.name for city in cities if city.name})
            if names:
                return names
        db = getattr(self._weather, "_db", None)
        if db is not None:
            return await registry_names(db)
        return await self._weather.list_cities()

    async def city_benchmark(
        self,
        city: str,
        hours: int = 24,
        now: datetime | None = None,
        *,
        horizon: int = 1,
    ) -> BenchmarkResponse:
        now = now or datetime.now(timezone.utc)
        start = now - timedelta(hours=hours)
        pred_start = start - timedelta(hours=horizon)
        pred_end = now - timedelta(hours=horizon)

        # Fetch observations starting at ``pred_start`` so persistence rain state
        # at ``source_timestamp`` is known for the earliest target hour in ``[start, now]``.
        observations, predictions = await asyncio.gather(
            self._weather.find_range(city, pred_start, now, limit=1000, newest_first=False),
            self._predictions.find_range(city, pred_start, pred_end, horizon=horizon),
        )

        all_rain_by_ts = {
            point.observed_at: point.precipitation
            for point in observations
            if point.precipitation is not None
        }
        target_observations = [point for point in observations if start <= point.observed_at <= now]
        observed = {
            point.observed_at: point.temperature
            for point in target_observations
            if point.temperature is not None
        }
        observed_rain = {
            point.observed_at: point.precipitation
            for point in target_observations
            if point.precipitation is not None
        }
        model = _model_by_valid_time(predictions, horizon=horizon, start=start, end=now)
        model_rain = _rain_model_by_valid_time(predictions, horizon=horizon, start=start, end=now)
        if not observed and not model and not observed_rain and not model_rain:
            raise CityDataNotFound(city)

        aemet_temps: dict[datetime, float] = {}
        forecast = await self._aemet.forecast(city)
        if forecast.available:
            aemet_temps = {
                timestamp: value
                for timestamp, value in forecast.temps.items()
                if start <= timestamp <= now
            }
        aemet_status = AemetStatus(
            available=forecast.available,
            error=forecast.error,
            issued_at=forecast.issued_at,
        )

        series = build_series(
            observed,
            model,
            aemet_temps,
            observed_rain=observed_rain,
            model_rain=model_rain,
        )
        rain_samples = _collect_rain_samples(series, all_rain_by_ts, horizon)
        return BenchmarkResponse(
            city=city,
            hours=hours,
            generated_at=now,
            aemet=aemet_status,
            series=series,
            metrics=MetricsPair(
                model=compute_metrics((point.observed, point.model) for point in series),
                aemet=compute_metrics((point.observed, point.aemet) for point in series),
            ),
            rain=compute_rain_metrics(rain_samples),
        )

    async def summary(
        self,
        hours: int = 24,
        now: datetime | None = None,
        *,
        horizon: int = 1,
    ) -> BenchmarkSummary:
        now = now or datetime.now(timezone.utc)
        start = now - timedelta(hours=hours)
        pred_start = start - timedelta(hours=horizon)
        pred_end = now - timedelta(hours=horizon)

        cities = await self._active_cities()
        if not cities:
            return BenchmarkSummary(
                generated_at=now,
                aemet_configured=self._aemet.configured,
                cities=[],
                rain=RainBenchmarkMetrics(),
            )

        # Two bulk range queries instead of 28+ sequential per-city queries.
        # Widen observation start to ``pred_start`` so persistence rain state at
        # ``source_timestamp`` is available without a third query.
        all_observations, all_predictions = await asyncio.gather(
            self._weather.find_many_in_range(
                cities, pred_start, now, fields=["temperature", "precipitation"]
            ),
            self._predictions.find_many_in_range(cities, pred_start, pred_end, horizon=horizon),
        )

        obs_by_city: dict[str, list[CurrentWeather]] = {}
        for point in all_observations:
            obs_by_city.setdefault(point.city, []).append(point)

        preds_by_city: dict[str, list[Prediction]] = {}
        for prediction in all_predictions:
            preds_by_city.setdefault(prediction.city, []).append(prediction)

        # Pre-partition per-city bulk observations & predictions so we never
        # spend cold AEMET budget on cities with no local data in the window.
        city_slices: list[
            tuple[
                str,
                dict[datetime, float],
                dict[datetime, float],
                dict[datetime, float],
                dict[datetime, float],
                dict[datetime, float],
            ]
        ] = []
        for city in cities:
            city_observations = obs_by_city.get(city, ())
            all_rain_by_ts = {
                point.observed_at: point.precipitation
                for point in city_observations
                if point.precipitation is not None
            }
            target_observations = [
                point for point in city_observations if start <= point.observed_at <= now
            ]
            observed = {
                point.observed_at: point.temperature
                for point in target_observations
                if point.temperature is not None
            }
            observed_rain = {
                point.observed_at: point.precipitation
                for point in target_observations
                if point.precipitation is not None
            }
            city_predictions = preds_by_city.get(city, ())
            model = _model_by_valid_time(city_predictions, horizon=horizon, start=start, end=now)
            model_rain = _rain_model_by_valid_time(
                city_predictions, horizon=horizon, start=start, end=now
            )
            if not observed and not model and not observed_rain and not model_rain:
                continue
            city_slices.append((city, all_rain_by_ts, observed, observed_rain, model, model_rain))

        cached_lookup = getattr(self._aemet, "get_cached_forecast", None)
        has_code_fn = getattr(self._aemet, "has_code", None)
        cached_forecasts: dict[str, AemetForecast] = {}
        cold_candidates: list[str] = []
        for city, *_ in city_slices:
            cached = cached_lookup(city) if callable(cached_lookup) else None
            if cached is not None:
                cached_forecasts[city] = cached
            elif not callable(has_code_fn) or has_code_fn(city):
                cold_candidates.append(city)

        # Prioritize primary Spanish cities first, then alphabetical, capped at
        # ``self._max_cold_aemet_fetches`` (<= 14) uncached fetches per cold summary.
        cold_candidates.sort(
            key=lambda name: (_PRIMARY_CITY_RANK.get(name, len(PRIMARY_AEMET_CITIES)), name)
        )
        allowed_cold_fetches = set(cold_candidates[: self._max_cold_aemet_fetches])

        semaphore = asyncio.Semaphore(AEMET_CONCURRENCY)

        async def build_city(
            city: str,
            all_rain_by_ts: dict[datetime, float],
            observed: dict[datetime, float],
            observed_rain: dict[datetime, float],
            model: dict[datetime, float],
            model_rain: dict[datetime, float],
        ) -> tuple[CityBenchmark, list[tuple[bool, float, bool | None]]]:
            aemet_temps: dict[datetime, float] = {}
            forecast = cached_forecasts.get(city)
            if forecast is None and city in allowed_cold_fetches:
                async with semaphore:
                    forecast = await self._aemet.forecast(city)
            if forecast is not None and forecast.available:
                aemet_temps = {
                    timestamp: value
                    for timestamp, value in forecast.temps.items()
                    if start <= timestamp <= now
                }
            series = build_series(
                observed,
                model,
                aemet_temps,
                observed_rain=observed_rain,
                model_rain=model_rain,
            )
            rain_samples = _collect_rain_samples(series, all_rain_by_ts, horizon)
            entry = CityBenchmark(
                city=city,
                n=len(series),
                model=compute_metrics((point.observed, point.model) for point in series),
                aemet=compute_metrics((point.observed, point.aemet) for point in series),
                rain=compute_rain_metrics(rain_samples),
            )
            return entry, rain_samples

        results = await asyncio.gather(*(build_city(*item) for item in city_slices))
        city_entries: list[CityBenchmark] = []
        pooled_rain_samples: list[tuple[bool, float, bool | None]] = []
        for entry, rain_samples in results:
            city_entries.append(entry)
            pooled_rain_samples.extend(rain_samples)

        return BenchmarkSummary(
            generated_at=now,
            aemet_configured=self._aemet.configured,
            cities=city_entries,
            rain=compute_rain_metrics(pooled_rain_samples),
        )


def get_benchmark_service(
    weather_repo: WeatherRepository = Depends(get_weather_repo),
    prediction_repo: PredictionRepository = Depends(get_prediction_repo),
    aemet: AemetService = Depends(get_aemet_service),
    city_repo: CityRepository = Depends(get_city_repo),
) -> BenchmarkService:
    return BenchmarkService(weather_repo, prediction_repo, aemet, city_repo)
