import { describe, expect, it, vi } from 'vitest'

import { apiGet } from '@/api/client'
import {
  benchmarkQuery,
  benchmarkSummaryQuery,
  horizonBenchmarkSchema,
  horizonBenchmarkSummarySchema,
  metricsQuery,
  modelsDriftQuery,
  modelsDriftSchema,
  modelsShadowQuery,
  modelsShadowSchema,
  modelsVerificationQuery,
  modelsVerificationSchema,
  serviceMetricsSchema,
  systemModelSchema,
  systemQueryKeys,
} from '@/features/system/queries'

vi.mock('@/api/client', () => ({
  apiGet: vi.fn(),
}))

const mockedGet = vi.mocked(apiGet)

describe('system query schemas', () => {
  it('accepts legacy slim ModelInfo payloads without any additive fields', () => {
    const parsed = systemModelSchema.parse({
      name: 'temp_prediction_1h_ElasticNet',
      version: '20261216_023500',
      target: 'temperature',
      horizon_hours: 1,
      stage: 'production',
      metrics: { rmse: 1.2, mae: 0.9, skill_score: 0.44 },
      drift_psi_max: 0.08,
    })

    expect(parsed.feature_importance).toEqual([])
    expect(parsed.params).toBeNull()
    expect(parsed.data_snapshot).toBeNull()
    expect(parsed.lineage).toBeNull()
    expect(parsed.promotion).toBeNull()
    expect(parsed.calibration).toBeNull()
  })

  it('normalizes both dict and array feature_importance and top-level promotion fields', () => {
    const fromRecord = systemModelSchema.parse({
      name: 'temp_prediction_3h_HistGradientBoostingRegressor',
      feature_importance: { humidity: 0.12, temperature: 0.48 },
      promoted_at: '2026-12-16T08:00:00Z',
      promoted_by: 'ops',
      data_snapshot: { rows: 58400, from_ts: '2026-06-01T00:00:00Z', cities: ['Madrid', 'Vigo'] },
    })

    expect(fromRecord.feature_importance).toEqual([
      { name: 'temperature', importance: 0.48 },
      { name: 'humidity', importance: 0.12 },
    ])
    expect(fromRecord.promotion).toEqual({
      promoted_at: '2026-12-16T08:00:00Z',
      promoted_by: 'ops',
      superseded_at: null,
      superseded_via: null,
      reason: null,
    })
    expect(fromRecord.data_snapshot).toEqual({
      rows: 58400,
      from: '2026-06-01T00:00:00Z',
      to: null,
      cities: 2,
      feature_count: null,
    })

    const fromArray = systemModelSchema.parse({
      name: 'rain_prediction_1h_RandomForest',
      feature_importance: [
        { name: 'dew_point_depression', importance: 0.2 },
        { name: 'pressure_change_3h', importance: 0.35 },
      ],
    })
    expect(fromArray.feature_importance[0].name).toBe('pressure_change_3h')
  })

  it('parses GET /metrics safely including empty payloads', () => {
    const parsed = serviceMetricsSchema.parse({
      started_at: '2026-12-17T08:00:00Z',
      uptime_seconds: 7200,
      requests: { total: 420, errors_5xx: 0, cache_hits: 350, cache_hit_rate: 0.8333 },
      routes: [
        {
          method: 'GET',
          route: '/api/v1/models',
          count: 100,
          error_count: 0,
          cache_hit_rate: 0.9,
          p50_ms: 25,
          p95_ms: 100,
          p99_ms: 250,
          max_ms: 310,
        },
      ],
      slo: { latency_p95_ms_target: 2000, p95_ms: 100, met: true },
      database: { indexes: { ok: true, error: null } },
    })

    expect(parsed.slo.met).toBe(true)
    expect(parsed.requests.cache_hit_rate).toBe(0.8333)
    expect(parsed.database.indexes.ok).toBe(true)
  })

  it('parses both windowed and flat verification payloads', () => {
    const windowed = modelsVerificationSchema.parse({
      generated_at: '2026-12-17T10:00:00Z',
      horizons: [
        {
          horizon_hours: 6,
          windows: { '7d': { n: 500, mae: 1.21, skill: 0.29, coverage: 0.81 } },
        },
        {
          horizon_hours: 1,
          windows: { '7d': { n: 600, mae: 0.88, skill: 0.36, coverage: 0.82 } },
        },
      ],
    })
    expect(windowed.horizons.map((row) => row.horizon_hours)).toEqual([1, 6])
    expect(windowed.horizons[0].mae).toBe(0.88)

    const flat = modelsVerificationSchema.parse({
      days: 30,
      by_horizon: [{ horizon_hours: 3, n_samples: 400, mae: 1.05, skill_score: 0.31 }],
    })
    expect(flat.horizons[0].n).toBe(400)
    expect(flat.horizons[0].skill).toBe(0.31)
  })

  it('parses both pairs and comparisons shadow shapes and live/registry drift', () => {
    const shadow = modelsShadowSchema.parse({
      comparisons: [
        {
          target: 'temperature',
          horizon_hours: 1,
          production_model_name: 'temp_prediction_1h_ElasticNet',
          shadow_model_name: 'temp_prediction_1h_HistGradientBoosting',
          n_samples: 28,
          temp_abs_delta_mean: 0.24,
          temp_abs_delta_max: 0.61,
        },
      ],
    })
    expect(shadow.pairs).toHaveLength(1)
    expect(shadow.pairs[0].temp_abs_delta_mean).toBe(0.24)

    const drift = modelsDriftSchema.parse({
      window_days: 7,
      features: {
        temperature: { psi: 0.14, ks_stat: 0.08, wasserstein: 1.1 },
        pressure_msl: { psi: 0.28, ks_stat: 0.19, wasserstein: 3.4 },
      },
      production_psi: { humidity: 0.06 },
    })
    expect(drift.has_live_report).toBe(true)
    expect(drift.features.map((f) => f.feature)).toEqual([
      'pressure_msl',
      'temperature',
      'humidity',
    ])
  })

  it('deserializes exact Wave 2 backend payloads with zero dropped fields', () => {
    const metrics = serviceMetricsSchema.parse({
      started_at: '2026-12-17T08:00:00Z',
      uptime_seconds: 3600,
      requests: {
        total: 250,
        by_status_class: { '2xx': 248, '5xx': 2 },
        errors_5xx: 2,
        cache_hits: 180,
        cache_misses: 70,
        cache_hit_rate: 0.72,
      },
      routes: [],
      slo: { latency_p95_ms_target: 2000, p95_ms: 95, met: true },
      database: { indexes: { ok: true, error: null } },
      cache: {
        core: { entries: 18, max_entries: 128, hits: 160, misses: 50, evictions: 0 },
        proxy: { entries: 6, max_entries: 128, hits: 20, misses: 20, evictions: 1 },
        total_hits: 180,
        total_misses: 70,
        hit_rate: 0.72,
      },
      upstreams: {
        aemet: { state: 'closed', consecutive_failures: 0, retry_after_seconds: 0 },
      },
    })
    expect(metrics.requests.cache_misses).toBe(70)
    expect(metrics.cache?.entries).toBe(24)
    expect(metrics.cache?.max_entries).toBe(256)
    expect(metrics.cache?.hits).toBe(180)
    expect(metrics.cache?.hit_rate).toBe(0.72)

    const model = systemModelSchema.parse({
      name: 'temp_prediction_1h_ElasticNet',
      version: '20261217_030000',
      target: 'temperature',
      horizon_hours: 1,
      stage: 'production',
      params: { alpha: 0.1, quantiles: [0.1, 0.9] },
      data_snapshot: { rows: 60000, from_ts: '2026-06-17T00:00:00Z', city_count: 14, feature_count: 42 },
      calibration: { method: 'cqr', level: 0.8, coverage: 0.81, avg_width: 3.1, log_loss: 0.21 },
      lineage: {
        artifact_sha256: 'abc123def456',
        artifact_bytes: 51200,
        commit: 'deadbeef',
        runtime: { sklearn: '1.10.0', python: '3.13.9' },
      },
    })
    expect(model.data_snapshot?.cities).toBe(14)
    expect(model.calibration?.mean_width).toBe(3.1)
    expect(model.calibration?.log_loss).toBe(0.21)
    expect(model.params?.quantiles).toEqual([0.1, 0.9])

    const verification = modelsVerificationSchema.parse({
      generated_at: '2026-12-17T10:00:00Z',
      days: 30,
      horizon_hours: null,
      city: null,
      overall: {
        n_samples: 420,
        mae: 1.02,
        rmse: 1.31,
        bias: -0.05,
        persistence_mae: 1.65,
        skill_score: 0.3818,
        interval_n: 420,
        interval_coverage: 0.812,
        interval_level: 0.8,
        mean_interval_width: 2.9,
        rain_n: 420,
        rain_brier: 0.084,
      },
      by_horizon: [
        {
          horizon_hours: 1,
          latest_target_at: '2026-12-17T09:00:00Z',
          n_samples: 140,
          mae: 0.78,
          rmse: 1.01,
          bias: 0.02,
          persistence_mae: 1.25,
          skill_score: 0.376,
          interval_n: 140,
          interval_coverage: 0.82,
          interval_level: 0.8,
          mean_interval_width: 2.4,
          rain_n: 140,
          rain_brier: 0.071,
        },
      ],
      by_city: [
        {
          city: 'Madrid',
          latest_target_at: '2026-12-17T09:00:00Z',
          n_samples: 30,
          mae: 0.91,
          bias: -0.1,
          skill_score: 0.4,
          interval_coverage: 0.83,
        },
      ],
      recent_trend: [
        { date: '2026-12-16', n_samples: 120, mae: 0.95, rmse: 1.2, bias: 0.0, interval_coverage: 0.8 },
      ],
    })
    expect(verification.overall?.interval_n).toBe(420)
    expect(verification.overall?.rain_n).toBe(420)
    expect(verification.horizons[0].latest_target_at).toBe('2026-12-17T09:00:00Z')
    expect(verification.recent_trend).toHaveLength(1)

    const shadow = modelsShadowSchema.parse({
      generated_at: '2026-12-17T10:00:00Z',
      count: 1,
      summary: {
        total_pairs: 1,
        total_samples: 28,
        temperature_pairs: 1,
        rain_pairs: 0,
        mean_temp_abs_delta: 0.22,
        max_temp_abs_delta: 0.54,
        mean_rain_prob_delta: null,
        mean_rain_disagreement_rate: null,
      },
      comparisons: [
        {
          target: 'temperature',
          horizon_hours: 1,
          production_model_name: 'temp_prediction_1h_ElasticNet',
          shadow_model_name: 'temp_prediction_1h_RandomForest',
          n_samples: 28,
          temp_abs_delta_mean: 0.22,
          temp_abs_delta_max: 0.54,
        },
      ],
    })
    expect(shadow.summary?.total_samples).toBe(28)

    const liveDrift = modelsDriftSchema.parse({
      generated_at: '2026-12-17T10:00:00Z',
      status: 'warn',
      max_psi: 0.16,
      has_live_report: true,
      live_report: {
        generated_at: '2026-12-17T09:45:00Z',
        window_days: 7,
        status: 'warn',
        features: [
          {
            feature: 'temperature',
            psi: 0.16,
            ks_stat: 0.12,
            ks_pvalue: 0.02,
            wasserstein: 1.4,
            status: 'warn',
            source: 'live_report',
          },
        ],
      },
      features: [
        {
          feature: 'temperature',
          psi: 0.16,
          ks_stat: 0.12,
          ks_pvalue: 0.02,
          wasserstein: 1.4,
          status: 'warn',
          source: 'live_report',
        },
        {
          feature: 'humidity',
          psi: 0.05,
          ks_stat: null,
          ks_pvalue: null,
          wasserstein: null,
          status: 'ok',
          source: 'production_registry',
        },
      ],
      production_models: [
        {
          model_name: 'temp_prediction_1h_ElasticNet',
          version: '20261217_030000',
          target: 'temperature',
          horizon_hours: 1,
          drift_psi_max: 0.08,
          status: 'ok',
          drift_psi: { humidity: 0.05 },
        },
      ],
    })
    expect(liveDrift.has_live_report).toBe(true)
    expect(liveDrift.window_days).toBe(7)
    expect(liveDrift.max_psi).toBe(0.16)
    expect(liveDrift.features[0].source).toBe('live')
    expect(liveDrift.features[1].source).toBe('registry')
    expect(liveDrift.production_models).toHaveLength(1)

    const fallbackDrift = modelsDriftSchema.parse({
      generated_at: '2026-12-17T10:00:00Z',
      status: 'ok',
      max_psi: 0.05,
      has_live_report: false,
      live_report: null,
      features: [
        {
          feature: 'humidity',
          psi: 0.05,
          status: 'ok',
          source: 'production_registry',
        },
      ],
      production_models: [],
    })
    expect(fallbackDrift.has_live_report).toBe(false)
    expect(fallbackDrift.features[0].source).toBe('registry')
  })

  it('parses additive RainBenchmarkMetrics and SeriesPoint rain fields while tolerating legacy benchmark payloads', () => {
    const withRain = horizonBenchmarkSchema.parse({
      city: 'Madrid',
      hours: 24,
      horizon_hours: 6,
      generated_at: '2026-12-17T10:00:00Z',
      aemet: { available: true, error: null, issued_at: null },
      metrics: {
        model: { mae: 1.1, rmse: 1.4, bias: 0, n: 24 },
        aemet: { mae: 1.3, rmse: 1.6, bias: 0.1, n: 24 },
      },
      rain: {
        n_samples: 24,
        rain_events: 4,
        prevalence: 0.166,
        model_brier: 0.051,
        climatology_brier: 0.088,
        persistence_brier: 0.095,
        brier_skill: 0.42,
        hit_rate: 0.92,
        recall: 0.75,
        false_alarm_rate: 0.05,
        mean_predicted_prob: 0.17,
        auc_roc: 0.91,
      },
      series: [
        {
          timestamp: '2026-12-17T09:00:00Z',
          observed: 12.1,
          model: 12.0,
          aemet: 11.8,
          residual_model: -0.1,
          residual_aemet: -0.3,
          observed_rain_mm: 1.6,
          observed_will_rain: true,
          model_rain_prob: 0.78,
        },
      ],
    })
    expect(withRain.rain?.brier_skill).toBe(0.42)
    expect(withRain.series[0].observed_rain_mm).toBe(1.6)
    expect(withRain.series[0].observed_will_rain).toBe(true)
    expect(withRain.series[0].model_rain_prob).toBe(0.78)

    const legacySummary = horizonBenchmarkSummarySchema.parse({
      generated_at: '2026-12-17T10:00:00Z',
      aemet_configured: true,
      cities: [
        {
          city: 'Madrid',
          n: 24,
          model: { mae: 1.1, rmse: null, bias: null, n: 24 },
          aemet: { mae: 1.4, rmse: null, bias: null, n: 24 },
        },
      ],
    })
    expect(legacySummary.rain).toBeNull()
    expect(legacySummary.cities[0].rain).toBeNull()
  })
})

describe('system query builders', () => {
  it('keeps default horizon=1 benchmark cache keys compatible and scopes higher horizons', () => {
    expect(systemQueryKeys.benchmark('Madrid', 24, 1)).toEqual(['benchmark', 'Madrid', 24])
    expect(systemQueryKeys.benchmark('Madrid', 24, 6)).toEqual(['benchmark', 'Madrid', 24, 6])
    expect(systemQueryKeys.benchmarkSummary(1)).toEqual(['benchmark', 'summary'])
    expect(systemQueryKeys.benchmarkSummary(12)).toEqual(['benchmark', 'summary', 12])
  })

  it('passes allowNotFound: true on optional telemetry endpoints so 404 degrades to null', async () => {
    mockedGet.mockReset()
    mockedGet.mockResolvedValue(null)
    const ctx = {
      queryKey: [] as readonly unknown[],
      signal: new AbortController().signal,
      meta: undefined,
      client: {} as never,
    }

    await (metricsQuery().queryFn as (c: typeof ctx) => Promise<unknown>)(ctx)
    await (modelsVerificationQuery(30).queryFn as (c: typeof ctx) => Promise<unknown>)(ctx)
    await (modelsShadowQuery(20).queryFn as (c: typeof ctx) => Promise<unknown>)(ctx)
    await (modelsDriftQuery().queryFn as (c: typeof ctx) => Promise<unknown>)(ctx)

    expect(mockedGet).toHaveBeenCalledWith(
      '/metrics',
      expect.anything(),
      expect.objectContaining({ allowNotFound: true }),
    )
    expect(mockedGet).toHaveBeenCalledWith(
      '/models/verification?days=30',
      expect.anything(),
      expect.objectContaining({ allowNotFound: true }),
    )
    expect(mockedGet).toHaveBeenCalledWith(
      '/models/shadow?limit=20',
      expect.anything(),
      expect.objectContaining({ allowNotFound: true }),
    )
    expect(mockedGet).toHaveBeenCalledWith(
      '/models/drift',
      expect.anything(),
      expect.objectContaining({ allowNotFound: true }),
    )

    await (benchmarkQuery('Madrid', 48, 6).queryFn as (c: typeof ctx) => Promise<unknown>)(ctx)
    await (benchmarkSummaryQuery(6).queryFn as (c: typeof ctx) => Promise<unknown>)(ctx)
    expect(mockedGet).toHaveBeenCalledWith(
      '/benchmark/Madrid?hours=48&horizon=6',
      expect.anything(),
      expect.anything(),
    )
    expect(mockedGet).toHaveBeenCalledWith(
      '/benchmark?horizon=6',
      expect.anything(),
      expect.anything(),
    )
  })
})
