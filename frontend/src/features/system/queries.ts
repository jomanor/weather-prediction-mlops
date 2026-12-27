import { useQuery, type UseQueryOptions } from '@tanstack/react-query'
import { z } from 'zod'

import { CACHE_RETENTION, FRESHNESS } from '@/api/cache'
import { ApiError, apiGet } from '@/api/client'
import { queryKeys } from '@/api/queries'
import {
  benchmarkSchema,
  benchmarkSummarySchema,
  metricsSchema,
  modelDiagnosticsSchema,
  registryModelSchema,
  seriesPointSchema,
} from '@/api/schemas'

/**
 * Sistema-scoped schemas and query builders.
 *
 * All Wave 2 MLOps telemetry endpoints (`/metrics`, `/models/verification`,
 * `/models/shadow`, `/models/drift`) and additive `ModelInfo` / `/benchmark`
 * fields are parsed here defensively:
 * - Every additive field is optional/nullable so older backends still parse.
 * - Optional telemetry routes pass `allowNotFound: true`, turning a 404 from an
 *   older backend into `null` instead of an error screen.
 * - Existing query keys (`queryKeys.models`, `queryKeys.benchmark(city, hours)`)
 *   and stale windows stay intact for cache-contract tests.
 */

const nullableNumber = z
  .number()
  .finite()
  .nullish()
  .transform((value) => (typeof value === 'number' && Number.isFinite(value) ? value : null))

const nullableString = z
  .string()
  .nullish()
  .transform((value) => value ?? null)

const nullableBoolean = z
  .boolean()
  .nullish()
  .transform((value) => value ?? null)

/* ------------------------------------------------------------------------- *
 * Enriched Model Registry (`GET /models` & `GET /models?slim=1`)
 * ------------------------------------------------------------------------- */

export interface FeatureImportanceItem {
  name: string
  importance: number
}

const featureImportanceEntrySchema = z.object({
  name: z.string(),
  importance: z.number().finite(),
})

const featureImportanceSchema = z
  .union([
    z.array(featureImportanceEntrySchema),
    z.record(z.string(), z.number().finite()),
  ])
  .nullish()
  .transform((value): FeatureImportanceItem[] => {
    if (!value) return []
    const items = Array.isArray(value)
      ? value
      : Object.entries(value).map(([name, importance]) => ({ name, importance }))
    return items
      .filter((item) => Number.isFinite(item.importance))
      .sort((a, b) => Math.abs(b.importance) - Math.abs(a.importance))
  })

const paramsSchema = z
  .record(z.string(), z.unknown())
  .nullish()
  .transform((value) => value ?? null)

const dataSnapshotSchema = z
  .object({
    rows: nullableNumber,
    from: nullableString,
    from_ts: nullableString,
    to: nullableString,
    to_ts: nullableString,
    cities: z.union([z.number(), z.array(z.string())]).nullish(),
    city_count: nullableNumber,
    feature_count: nullableNumber,
    features: z.array(z.string()).nullish(),
  })
  .partial()
  .nullish()
  .transform((value) => {
    if (!value) return null
    const citiesCount =
      value.city_count ??
      (typeof value.cities === 'number'
        ? value.cities
        : Array.isArray(value.cities)
          ? value.cities.length
          : null)
    const featureCount =
      value.feature_count ?? (Array.isArray(value.features) ? value.features.length : null)
    const from = value.from ?? value.from_ts ?? null
    const to = value.to ?? value.to_ts ?? null
    if (
      value.rows === null &&
      from === null &&
      to === null &&
      citiesCount === null &&
      featureCount === null
    ) {
      return null
    }
    return {
      rows: value.rows ?? null,
      from,
      to,
      cities: citiesCount,
      feature_count: featureCount,
    }
  })

const lineageSchema = z
  .object({
    artifact_sha256: nullableString,
    artifact_bytes: nullableNumber,
    feature_schema_hash: nullableString,
    git_sha: nullableString,
    commit: nullableString,
    target_mode: nullableString,
    training_duration_seconds: nullableNumber,
    train_window_days: nullableNumber,
    seed: nullableNumber,
    sklearn: nullableString,
    runtime: z.record(z.string(), z.unknown()).nullish(),
  })
  .partial()
  .nullish()
  .transform((value) => (value ? { ...value } : null))

const promotionAuditSchema = z
  .object({
    promoted_at: nullableString,
    promoted_by: nullableString,
    superseded_at: nullableString,
    superseded_via: nullableString,
    reason: nullableString,
  })
  .partial()
  .nullish()
  .transform((value) => (value ? { ...value } : null))

const reliabilityBinSchema = z
  .object({
    bin_mid: nullableNumber,
    mean_pred: nullableNumber,
    frac_pos: nullableNumber,
    n: z
      .number()
      .nullish()
      .transform((value) => value ?? 0),
  })
  .partial()

const calibrationSchema = z
  .object({
    method: nullableString,
    level: nullableNumber,
    coverage: nullableNumber,
    test_coverage: nullableNumber,
    val_coverage: nullableNumber,
    avg_width: nullableNumber,
    mean_width: nullableNumber,
    ece: nullableNumber,
    log_loss: nullableNumber,
    brier_uncalibrated: nullableNumber,
    reliability_bins: z
      .array(reliabilityBinSchema)
      .nullish()
      .transform((value) => value ?? []),
  })
  .partial()
  .nullish()
  .transform((value) =>
    value
      ? {
          ...value,
          mean_width: value.mean_width ?? value.avg_width ?? null,
          reliability_bins: value.reliability_bins ?? [],
        }
      : null,
  )

const systemModelMetricsSchema = z
  .object({
    rmse: nullableNumber,
    mae: nullableNumber,
    r2: nullableNumber,
    auc_roc: nullableNumber,
    auc_pr: nullableNumber,
    persistence_rmse: nullableNumber,
    climatology_rmse: nullableNumber,
    skill_score: nullableNumber,
    skill_reference: nullableString,
    brier: nullableNumber,
    persistence_brier: nullableNumber,
    prevalence: nullableNumber,
    coverage: nullableNumber,
    n_test: nullableNumber,
    ece: nullableNumber,
    log_loss: nullableNumber,
    cv_score_mean: nullableNumber,
    cv_score_std: nullableNumber,
  })
  .partial()
  .nullish()
  .transform((value) => value ?? {})

const systemIntervalSchema = z
  .object({
    method: nullableString,
    level: nullableNumber,
    q_cal: nullableNumber,
    lower_offset: nullableNumber,
    upper_offset: nullableNumber,
    val_coverage: nullableNumber,
    test_coverage: nullableNumber,
    mean_width: nullableNumber,
  })
  .partial()
  .nullish()
  .transform((value) => value ?? null)

const driftDetailItemSchema = z
  .object({
    psi: nullableNumber,
    ks_stat: nullableNumber,
    ks_pvalue: nullableNumber,
    wasserstein: nullableNumber,
    status: nullableString,
  })
  .partial()

const systemDiagnosticsSchema = modelDiagnosticsSchema.transform((base) => base)

export const systemModelSchema = registryModelSchema
  .extend({
    metrics: systemModelMetricsSchema,
    interval: systemIntervalSchema,
    diagnostics: z
      .object({
        by_city: z
          .array(
            z.object({
              label: z.string(),
              n: z
                .number()
                .nullish()
                .transform((v) => v ?? 0),
              rmse: nullableNumber,
              mae: nullableNumber,
              bias: nullableNumber,
              brier: nullableNumber,
            }),
          )
          .nullish()
          .transform((v) => v ?? []),
        by_hour_of_day: z
          .array(
            z.object({
              label: z.string(),
              n: z
                .number()
                .nullish()
                .transform((v) => v ?? 0),
              rmse: nullableNumber,
              mae: nullableNumber,
              bias: nullableNumber,
              brier: nullableNumber,
            }),
          )
          .nullish()
          .transform((v) => v ?? []),
        by_rain_bucket: z
          .array(
            z.object({
              label: z.string(),
              n: z
                .number()
                .nullish()
                .transform((v) => v ?? 0),
              rmse: nullableNumber,
              mae: nullableNumber,
              bias: nullableNumber,
              brier: nullableNumber,
            }),
          )
          .nullish()
          .transform((v) => v ?? []),
        drift_psi: z
          .record(z.string(), nullableNumber)
          .nullish()
          .transform((v) => v ?? {}),
        drift_details: z
          .record(z.string(), driftDetailItemSchema)
          .nullish()
          .transform((v) => v ?? {}),
        calibration_curve: z
          .array(reliabilityBinSchema)
          .nullish()
          .transform((v) => v ?? []),
      })
      .partial()
      .nullish()
      .transform((value) => ({
        ...systemDiagnosticsSchema.parse(value),
        drift_details: value?.drift_details ?? {},
        calibration_curve: value?.calibration_curve ?? [],
      })),
    model_type: nullableString,
    artifact_format: nullableString,
    feature_importance: featureImportanceSchema,
    importance_method: nullableString,
    params: paramsSchema,
    data_snapshot: dataSnapshotSchema,
    lineage: lineageSchema,
    promotion: promotionAuditSchema,
    promoted_at: nullableString,
    promoted_by: nullableString,
    superseded_at: nullableString,
    superseded_via: nullableString,
    calibration: calibrationSchema,
  })
  .transform((model) => {
    const promotion =
      model.promotion ??
      (model.promoted_at || model.promoted_by || model.superseded_at || model.superseded_via
        ? {
            promoted_at: model.promoted_at,
            promoted_by: model.promoted_by,
            superseded_at: model.superseded_at,
            superseded_via: model.superseded_via,
            reason: null,
          }
        : null)
    return {
      ...model,
      promotion,
    }
  })

export type SystemModel = z.infer<typeof systemModelSchema>

export const systemModelsResponseSchema = z.object({
  count: z.number(),
  models: z.array(systemModelSchema),
})
export type SystemModelsResponse = z.infer<typeof systemModelsResponseSchema>

/* ------------------------------------------------------------------------- *
 * Horizon-aware Benchmark (`GET /benchmark/{city}` & `GET /benchmark`)
 * Includes additive Rain Benchmark metrics and per-hour rain series fields.
 * ------------------------------------------------------------------------- */

export const BENCHMARK_HORIZONS = [1, 3, 6, 12, 24] as const
export type BenchmarkHorizon = (typeof BENCHMARK_HORIZONS)[number]

export const rainBenchmarkMetricsSchema = z
  .object({
    n_samples: z
      .number()
      .nullish()
      .transform((value) => value ?? 0),
    rain_events: z
      .number()
      .nullish()
      .transform((value) => value ?? 0),
    prevalence: nullableNumber,
    model_brier: nullableNumber,
    climatology_brier: nullableNumber,
    persistence_brier: nullableNumber,
    brier_skill: nullableNumber,
    hit_rate: nullableNumber,
    recall: nullableNumber,
    false_alarm_rate: nullableNumber,
    mean_predicted_prob: nullableNumber,
    auc_roc: nullableNumber,
  })
  .partial()
  .transform((value) => ({
    n_samples: value.n_samples ?? 0,
    rain_events: value.rain_events ?? 0,
    prevalence: value.prevalence ?? null,
    model_brier: value.model_brier ?? null,
    climatology_brier: value.climatology_brier ?? null,
    persistence_brier: value.persistence_brier ?? null,
    brier_skill: value.brier_skill ?? null,
    hit_rate: value.hit_rate ?? null,
    recall: value.recall ?? null,
    false_alarm_rate: value.false_alarm_rate ?? null,
    mean_predicted_prob: value.mean_predicted_prob ?? null,
    auc_roc: value.auc_roc ?? null,
  }))
export type RainBenchmarkMetrics = z.infer<typeof rainBenchmarkMetricsSchema>

export const horizonSeriesPointSchema = seriesPointSchema.extend({
  observed_rain_mm: nullableNumber,
  observed_will_rain: nullableBoolean,
  model_rain_prob: nullableNumber,
})
export type HorizonSeriesPoint = z.infer<typeof horizonSeriesPointSchema>

export const horizonBenchmarkSchema = benchmarkSchema.extend({
  horizon_hours: nullableNumber,
  series: z.array(horizonSeriesPointSchema),
  rain: rainBenchmarkMetricsSchema
    .nullish()
    .transform((value) => value ?? null),
})
export type HorizonBenchmark = z.infer<typeof horizonBenchmarkSchema>

export const horizonBenchmarkCitySchema = z.object({
  city: z.string(),
  n: z.number(),
  model: metricsSchema,
  aemet: metricsSchema,
  rain: rainBenchmarkMetricsSchema
    .nullish()
    .transform((value) => value ?? null),
})
export type HorizonBenchmarkCity = z.infer<typeof horizonBenchmarkCitySchema>

export const horizonBenchmarkSummarySchema = benchmarkSummarySchema.extend({
  horizon_hours: nullableNumber,
  cities: z.array(horizonBenchmarkCitySchema),
  rain: rainBenchmarkMetricsSchema
    .nullish()
    .transform((value) => value ?? null),
})
export type HorizonBenchmarkSummary = z.infer<typeof horizonBenchmarkSummarySchema>

/* ------------------------------------------------------------------------- *
 * Service Performance & Observability (`GET /metrics`)
 * ------------------------------------------------------------------------- */

const routeMetricSchema = z.object({
  method: z.string(),
  route: z.string(),
  count: z
    .number()
    .nullish()
    .transform((v) => v ?? 0),
  error_count: z
    .number()
    .nullish()
    .transform((v) => v ?? 0),
  cache_hit_rate: nullableNumber,
  p50_ms: nullableNumber,
  p95_ms: nullableNumber,
  p99_ms: nullableNumber,
  max_ms: nullableNumber,
})

const upstreamStateSchema = z
  .object({
    state: nullableString,
    consecutive_failures: nullableNumber,
    retry_after_seconds: nullableNumber,
  })
  .partial()

const cachePoolMetricsSchema = z
  .object({
    entries: nullableNumber,
    max_entries: nullableNumber,
    hits: nullableNumber,
    misses: nullableNumber,
    evictions: nullableNumber,
  })
  .partial()

export const serviceMetricsSchema = z.object({
  started_at: nullableString,
  uptime_seconds: nullableNumber,
  requests: z
    .object({
      total: z
        .number()
        .nullish()
        .transform((v) => v ?? 0),
      by_status_class: z
        .record(z.string(), z.number())
        .nullish()
        .transform((v) => v ?? {}),
      errors_5xx: z
        .number()
        .nullish()
        .transform((v) => v ?? 0),
      cache_hits: z
        .number()
        .nullish()
        .transform((v) => v ?? 0),
      cache_misses: z
        .number()
        .nullish()
        .transform((v) => v ?? 0),
      cache_hit_rate: nullableNumber,
    })
    .partial()
    .nullish()
    .transform((v) => ({
      total: v?.total ?? 0,
      by_status_class: v?.by_status_class ?? {},
      errors_5xx: v?.errors_5xx ?? 0,
      cache_hits: v?.cache_hits ?? 0,
      cache_misses: v?.cache_misses ?? 0,
      cache_hit_rate: v?.cache_hit_rate ?? null,
    })),
  routes: z
    .array(routeMetricSchema)
    .nullish()
    .transform((v) => v ?? []),
  slo: z
    .object({
      latency_p95_ms_target: z
        .number()
        .nullish()
        .transform((v) => v ?? 2000),
      p95_ms: nullableNumber,
      p50_ms: nullableNumber,
      p99_ms: nullableNumber,
      met: z
        .boolean()
        .nullish()
        .transform((v) => v ?? true),
    })
    .partial()
    .nullish()
    .transform((v) => ({
      latency_p95_ms_target: v?.latency_p95_ms_target ?? 2000,
      p95_ms: v?.p95_ms ?? null,
      p50_ms: v?.p50_ms ?? null,
      p99_ms: v?.p99_ms ?? null,
      met: v?.met ?? true,
    })),
  database: z
    .object({
      indexes: z
        .object({
          ok: nullableBoolean,
          error: nullableString,
        })
        .partial()
        .nullish()
        .transform((v) => ({
          ok: v?.ok ?? null,
          error: v?.error ?? null,
        })),
    })
    .partial()
    .nullish()
    .transform((v) => ({
      indexes: v?.indexes ?? { ok: null, error: null },
    })),
  cache: z
    .object({
      core: cachePoolMetricsSchema.nullish(),
      proxy: cachePoolMetricsSchema.nullish(),
      total_hits: nullableNumber,
      total_misses: nullableNumber,
      entries: nullableNumber,
      max_entries: nullableNumber,
      hits: nullableNumber,
      misses: nullableNumber,
      hit_rate: nullableNumber,
    })
    .partial()
    .nullish()
    .transform((v) => {
      if (!v) return null
      const coreEntries = v.core?.entries ?? null
      const proxyEntries = v.proxy?.entries ?? null
      const coreMax = v.core?.max_entries ?? null
      const proxyMax = v.proxy?.max_entries ?? null
      const entries =
        v.entries ??
        (coreEntries !== null || proxyEntries !== null
          ? (coreEntries ?? 0) + (proxyEntries ?? 0)
          : null)
      const maxEntries =
        v.max_entries ??
        (coreMax !== null || proxyMax !== null ? (coreMax ?? 0) + (proxyMax ?? 0) : null)
      return {
        core: v.core ?? null,
        proxy: v.proxy ?? null,
        entries,
        max_entries: maxEntries,
        hits: v.hits ?? v.total_hits ?? null,
        misses: v.misses ?? v.total_misses ?? null,
        hit_rate: v.hit_rate ?? null,
      }
    }),
  upstreams: z
    .record(z.string(), upstreamStateSchema)
    .nullish()
    .transform((v) => v ?? null),
})
export type ServiceMetrics = z.infer<typeof serviceMetricsSchema>

/* ------------------------------------------------------------------------- *
 * Closed-Loop Production Verification (`GET /models/verification`)
 * ------------------------------------------------------------------------- */

const verificationWindowSchema = z
  .object({
    n: z.number().nullish(),
    n_samples: z.number().nullish(),
    mae: nullableNumber,
    rmse: nullableNumber,
    bias: nullableNumber,
    persistence_mae: nullableNumber,
    skill: nullableNumber,
    skill_score: nullableNumber,
    interval_n: z.number().nullish(),
    coverage: nullableNumber,
    interval_coverage: nullableNumber,
    interval_level: nullableNumber,
    mean_width: nullableNumber,
    mean_interval_width: nullableNumber,
    rain_n: z.number().nullish(),
    rain_brier: nullableNumber,
    rain_skill: nullableNumber,
    latest_target_at: nullableString,
  })
  .partial()

const dailyVerificationPointSchema = z.object({
  date: z.string(),
  n_samples: z
    .number()
    .nullish()
    .transform((value) => value ?? 0),
  mae: nullableNumber,
  rmse: nullableNumber,
  bias: nullableNumber,
  interval_coverage: nullableNumber,
})
export type DailyVerificationPoint = z.infer<typeof dailyVerificationPointSchema>

export interface VerificationHorizonRow {
  horizon_hours: number
  window_label: string
  n: number
  mae: number | null
  rmse: number | null
  bias: number | null
  persistence_mae: number | null
  skill: number | null
  interval_n: number
  coverage: number | null
  interval_level: number | null
  mean_width: number | null
  rain_n: number
  rain_brier: number | null
  rain_skill: number | null
  latest_target_at: string | null
}

export interface VerificationCityRow {
  city: string
  horizon_hours: number | null
  n: number
  mae: number | null
  bias: number | null
  skill: number | null
  coverage: number | null
  latest_target_at: string | null
}

const rawVerificationHorizonSchema = verificationWindowSchema.extend({
  horizon_hours: z.number().optional(),
  horizon: z.number().optional(),
  windows: z.record(z.string(), verificationWindowSchema).nullish(),
})

const rawVerificationCitySchema = verificationWindowSchema.extend({
  city: z.string(),
  horizon_hours: nullableNumber,
})

function normalizeVerificationRow(
  horizonHours: number,
  windowLabel: string,
  raw: z.infer<typeof verificationWindowSchema>,
): VerificationHorizonRow {
  return {
    horizon_hours: horizonHours,
    window_label: windowLabel,
    n: raw.n ?? raw.n_samples ?? 0,
    mae: raw.mae ?? null,
    rmse: raw.rmse ?? null,
    bias: raw.bias ?? null,
    persistence_mae: raw.persistence_mae ?? null,
    skill: raw.skill ?? raw.skill_score ?? null,
    interval_n: raw.interval_n ?? 0,
    coverage: raw.coverage ?? raw.interval_coverage ?? null,
    interval_level: raw.interval_level ?? null,
    mean_width: raw.mean_width ?? raw.mean_interval_width ?? null,
    rain_n: raw.rain_n ?? 0,
    rain_brier: raw.rain_brier ?? null,
    rain_skill: raw.rain_skill ?? null,
    latest_target_at: raw.latest_target_at ?? null,
  }
}

export const modelsVerificationSchema = z
  .object({
    generated_at: nullableString,
    window_end: nullableString,
    days: nullableNumber,
    horizon_hours: nullableNumber,
    city: nullableString,
    overall: verificationWindowSchema.nullish(),
    summary: verificationWindowSchema.nullish(),
    horizons: z.array(rawVerificationHorizonSchema).nullish(),
    by_horizon: z.array(rawVerificationHorizonSchema).nullish(),
    by_city_7d: z.array(rawVerificationCitySchema).nullish(),
    by_city: z.array(rawVerificationCitySchema).nullish(),
    recent_trend: z.array(dailyVerificationPointSchema).nullish(),
  })
  .partial()
  .transform((payload) => {
    const sourceHorizons = payload.horizons ?? payload.by_horizon ?? []
    const rows: VerificationHorizonRow[] = []
    for (const item of sourceHorizons) {
      const h = item.horizon_hours ?? item.horizon
      if (typeof h !== 'number') continue
      if (item.windows && Object.keys(item.windows).length > 0) {
        const preferred = item.windows['7d']
          ? (['7d', item.windows['7d']] as const)
          : item.windows['30d']
            ? (['30d', item.windows['30d']] as const)
            : (Object.entries(item.windows)[0] as readonly [
                string,
                z.infer<typeof verificationWindowSchema>,
              ])
        if (preferred) {
          rows.push(normalizeVerificationRow(h, preferred[0], preferred[1]))
        }
      } else {
        const label = payload.days ? `${payload.days}d` : '30d'
        rows.push(normalizeVerificationRow(h, label, item))
      }
    }
    rows.sort((a, b) => a.horizon_hours - b.horizon_hours)

    const sourceCities = payload.by_city_7d ?? payload.by_city ?? []
    const byCity: VerificationCityRow[] = sourceCities.map((entry) => ({
      city: entry.city,
      horizon_hours: entry.horizon_hours ?? null,
      n: entry.n ?? entry.n_samples ?? 0,
      mae: entry.mae ?? null,
      bias: entry.bias ?? null,
      skill: entry.skill ?? entry.skill_score ?? null,
      coverage: entry.coverage ?? entry.interval_coverage ?? null,
      latest_target_at: entry.latest_target_at ?? null,
    }))

    const overallRaw = payload.overall ?? payload.summary ?? null
    const overall = overallRaw
      ? normalizeVerificationRow(0, payload.days ? `${payload.days}d` : '30d', overallRaw)
      : null

    return {
      generated_at: payload.generated_at ?? null,
      window_end: payload.window_end ?? null,
      days: payload.days ?? null,
      horizon_hours: payload.horizon_hours ?? null,
      city: payload.city ?? null,
      overall,
      horizons: rows,
      by_city: byCity,
      recent_trend: payload.recent_trend ?? [],
    }
  })

export type ModelsVerification = z.infer<typeof modelsVerificationSchema>

/* ------------------------------------------------------------------------- *
 * Shadow A/B Champion vs Challenger (`GET /models/shadow`)
 * ------------------------------------------------------------------------- */

const shadowRecordSchema = z
  .object({
    target: z.string().nullish().transform((v) => v ?? ''),
    horizon_hours: z.number().nullish().transform((v) => v ?? 0),
    production_model_name: nullableString,
    production_model_version: nullableString,
    shadow_model_name: nullableString,
    shadow_model_version: nullableString,
    challenger_model_name: nullableString,
    challenger_model_version: nullableString,
    n_samples: z.number().nullish(),
    n: z.number().nullish(),
    temp_abs_delta_mean: nullableNumber,
    temp_abs_delta_max: nullableNumber,
    rain_prob_delta_mean: nullableNumber,
    rain_disagreement_rate: nullableNumber,
    last_source_timestamp: nullableString,
    updated_at: nullableString,
  })
  .partial()
  .transform((row) => ({
    target: row.target ?? '',
    horizon_hours: row.horizon_hours ?? 0,
    production_model_name: row.production_model_name ?? null,
    production_model_version: row.production_model_version ?? null,
    shadow_model_name: row.shadow_model_name ?? row.challenger_model_name ?? null,
    shadow_model_version: row.shadow_model_version ?? row.challenger_model_version ?? null,
    n_samples: row.n_samples ?? row.n ?? 0,
    temp_abs_delta_mean: row.temp_abs_delta_mean ?? null,
    temp_abs_delta_max: row.temp_abs_delta_max ?? null,
    rain_prob_delta_mean: row.rain_prob_delta_mean ?? null,
    rain_disagreement_rate: row.rain_disagreement_rate ?? null,
    last_source_timestamp: row.last_source_timestamp ?? null,
    updated_at: row.updated_at ?? null,
  }))

export type ShadowPair = z.infer<typeof shadowRecordSchema>

const shadowSummarySchema = z
  .object({
    total_pairs: z
      .number()
      .nullish()
      .transform((v) => v ?? 0),
    total_samples: z
      .number()
      .nullish()
      .transform((v) => v ?? 0),
    temperature_pairs: z
      .number()
      .nullish()
      .transform((v) => v ?? 0),
    rain_pairs: z
      .number()
      .nullish()
      .transform((v) => v ?? 0),
    mean_temp_abs_delta: nullableNumber,
    max_temp_abs_delta: nullableNumber,
    mean_rain_prob_delta: nullableNumber,
    mean_rain_disagreement_rate: nullableNumber,
  })
  .partial()

export const modelsShadowSchema = z
  .object({
    count: nullableNumber,
    generated_at: nullableString,
    updated_at: nullableString,
    summary: shadowSummarySchema.nullish(),
    pairs: z.array(shadowRecordSchema).nullish(),
    comparisons: z.array(shadowRecordSchema).nullish(),
    records: z.array(shadowRecordSchema).nullish(),
  })
  .partial()
  .transform((payload) => {
    const pairs = payload.pairs ?? payload.comparisons ?? payload.records ?? []
    return {
      count: payload.count ?? pairs.length,
      updated_at: payload.updated_at ?? payload.generated_at ?? null,
      summary: payload.summary ?? null,
      pairs: [...pairs].sort(
        (a, b) => a.target.localeCompare(b.target) || a.horizon_hours - b.horizon_hours,
      ),
    }
  })

export type ModelsShadow = z.infer<typeof modelsShadowSchema>

/* ------------------------------------------------------------------------- *
 * Live Online Feature Drift (`GET /models/drift`)
 * ------------------------------------------------------------------------- */

export interface FeatureDriftEntry {
  feature: string
  psi: number | null
  ks_stat: number | null
  ks_pvalue: number | null
  wasserstein: number | null
  status: string | null
  source: 'live' | 'registry'
}

const rawDriftFeatureObj = z
  .object({
    feature: nullableString,
    name: nullableString,
    psi: nullableNumber,
    ks_stat: nullableNumber,
    ks_pvalue: nullableNumber,
    wasserstein: nullableNumber,
    status: nullableString,
    source: nullableString,
  })
  .partial()

const driftFeatureMapOrList = z.union([
  z.array(rawDriftFeatureObj),
  z.record(z.string(), z.union([nullableNumber, rawDriftFeatureObj])),
])

const modelDriftEntrySchema = z
  .object({
    model_name: z.string(),
    version: nullableString,
    target: nullableString,
    horizon_hours: nullableNumber,
    drift_psi_max: nullableNumber,
    status: nullableString,
    drift_psi: z
      .record(z.string(), nullableNumber)
      .nullish()
      .transform((v) => v ?? {}),
  })
  .partial()

function resolveDriftSource(
  rawSource: string | null | undefined,
  fallback: 'live' | 'registry',
): 'live' | 'registry' {
  if (rawSource === 'live_report' || rawSource === 'live') return 'live'
  if (rawSource === 'production_registry' || rawSource === 'registry') return 'registry'
  return fallback
}

function extractDriftEntries(
  raw: z.infer<typeof driftFeatureMapOrList> | null | undefined,
  defaultSource: 'live' | 'registry',
): FeatureDriftEntry[] {
  if (!raw) return []
  const entries: FeatureDriftEntry[] = []
  if (Array.isArray(raw)) {
    for (const item of raw) {
      const feature = item.feature ?? item.name
      if (!feature) continue
      entries.push({
        feature,
        psi: item.psi ?? null,
        ks_stat: item.ks_stat ?? null,
        ks_pvalue: item.ks_pvalue ?? null,
        wasserstein: item.wasserstein ?? null,
        status: item.status ?? null,
        source: resolveDriftSource(item.source, defaultSource),
      })
    }
  } else {
    for (const [feature, value] of Object.entries(raw)) {
      if (typeof value === 'number' || value === null) {
        entries.push({
          feature,
          psi: typeof value === 'number' && Number.isFinite(value) ? value : null,
          ks_stat: null,
          ks_pvalue: null,
          wasserstein: null,
          status: null,
          source: defaultSource,
        })
      } else if (value && typeof value === 'object') {
        entries.push({
          feature: value.feature ?? value.name ?? feature,
          psi: value.psi ?? null,
          ks_stat: value.ks_stat ?? null,
          ks_pvalue: value.ks_pvalue ?? null,
          wasserstein: value.wasserstein ?? null,
          status: value.status ?? null,
          source: resolveDriftSource(value.source, defaultSource),
        })
      }
    }
  }
  return entries.filter((entry) => entry.psi !== null)
}

export const modelsDriftSchema = z
  .object({
    generated_at: nullableString,
    computed_at: nullableString,
    window_days: nullableNumber,
    status: nullableString,
    overall_status: nullableString,
    max_psi: nullableNumber,
    has_live_report: nullableBoolean,
    live_report: z
      .object({
        generated_at: nullableString,
        window_days: nullableNumber,
        status: nullableString,
        features: driftFeatureMapOrList.nullish(),
      })
      .partial()
      .nullish(),
    live: z
      .object({
        computed_at: nullableString,
        window_days: nullableNumber,
        features: driftFeatureMapOrList.nullish(),
        covariate_drift: driftFeatureMapOrList.nullish(),
      })
      .partial()
      .nullish(),
    features: driftFeatureMapOrList.nullish(),
    covariate_drift: driftFeatureMapOrList.nullish(),
    per_feature: driftFeatureMapOrList.nullish(),
    production_psi: z.record(z.string(), nullableNumber).nullish(),
    drift_psi: z.record(z.string(), nullableNumber).nullish(),
    production_models: z.array(modelDriftEntrySchema).nullish(),
  })
  .partial()
  .transform((payload) => {
    const liveReportEntries = extractDriftEntries(
      payload.live_report?.features ?? payload.live?.features ?? payload.live?.covariate_drift,
      'live',
    )
    const unifiedEntries = extractDriftEntries(
      payload.features ?? payload.covariate_drift ?? payload.per_feature,
      payload.has_live_report === false ? 'registry' : 'live',
    )
    const registryEntries = extractDriftEntries(
      payload.production_psi ?? payload.drift_psi,
      'registry',
    )

    const merged = new Map<string, FeatureDriftEntry>()
    for (const item of registryEntries) merged.set(item.feature, item)
    for (const item of unifiedEntries) merged.set(item.feature, item)
    for (const item of liveReportEntries) merged.set(item.feature, item)

    const features = [...merged.values()].sort((a, b) => (b.psi ?? -1) - (a.psi ?? -1))
    const hasLiveReport =
      typeof payload.has_live_report === 'boolean'
        ? payload.has_live_report
        : features.some((item) => item.source === 'live')
    const computedMaxPsi =
      payload.max_psi ?? (features.length > 0 ? (features[0].psi ?? null) : null)

    return {
      generated_at:
        payload.live_report?.generated_at ??
        payload.live?.computed_at ??
        payload.computed_at ??
        payload.generated_at ??
        null,
      window_days: payload.live_report?.window_days ?? payload.live?.window_days ?? payload.window_days ?? null,
      status: payload.overall_status ?? payload.status ?? null,
      max_psi: computedMaxPsi,
      has_live_report: hasLiveReport,
      features,
      production_models: payload.production_models ?? [],
    }
  })

export type ModelsDrift = z.infer<typeof modelsDriftSchema>

/* ------------------------------------------------------------------------- *
 * Query Builders & Hooks
 * ------------------------------------------------------------------------- */

export const systemQueryKeys = {
  metrics: ['system', 'metrics'] as const,
  modelsFull: [...queryKeys.models, 'full'] as const,
  modelsVerification: (days: number) => ['models', 'verification', days] as const,
  modelsShadow: (limit: number) => ['models', 'shadow', limit] as const,
  modelsDrift: ['models', 'drift'] as const,
  benchmark: (city: string, hours: number, horizon: number) =>
    horizon === 1
      ? queryKeys.benchmark(city, hours)
      : ([...queryKeys.benchmark(city, hours), horizon] as const),
  benchmarkSummary: (horizon: number) =>
    horizon === 1
      ? queryKeys.benchmarkSummary
      : ([...queryKeys.benchmarkSummary, horizon] as const),
}

/** Optional telemetry endpoints already map 404 -> null; retry transient cold-start blips twice. */
function retryOptionalTransient(failureCount: number, error: unknown): boolean {
  if (failureCount >= 2) return false
  if (typeof ApiError === 'function' && error instanceof ApiError) {
    return error.isTransient
  }
  return true
}

export function benchmarkQuery(
  city: string,
  hours = 24,
  horizon = 1,
): UseQueryOptions<HorizonBenchmark, Error, HorizonBenchmark, readonly unknown[]> {
  const path =
    horizon === 1
      ? `/benchmark/${encodeURIComponent(city)}?hours=${hours}`
      : `/benchmark/${encodeURIComponent(city)}?hours=${hours}&horizon=${horizon}`
  return {
    queryKey: systemQueryKeys.benchmark(city, hours, horizon),
    queryFn: ({ signal }) => apiGet(path, horizonBenchmarkSchema, { signal }),
    enabled: Boolean(city),
    staleTime: FRESHNESS.pipeline,
    gcTime: CACHE_RETENTION,
  }
}

export function benchmarkSummaryQuery(
  horizon = 1,
): UseQueryOptions<HorizonBenchmarkSummary, Error, HorizonBenchmarkSummary, readonly unknown[]> {
  const path = horizon === 1 ? '/benchmark' : `/benchmark?horizon=${horizon}`
  return {
    queryKey: systemQueryKeys.benchmarkSummary(horizon),
    queryFn: ({ signal }) => apiGet(path, horizonBenchmarkSummarySchema, { signal }),
    staleTime: FRESHNESS.pipeline,
    gcTime: CACHE_RETENTION,
  }
}

export function metricsQuery(): UseQueryOptions<
  ServiceMetrics | null,
  Error,
  ServiceMetrics | null,
  readonly unknown[]
> {
  return {
    queryKey: systemQueryKeys.metrics,
    queryFn: ({ signal }) =>
      apiGet('/metrics', serviceMetricsSchema.nullable(), {
        signal,
        allowNotFound: true,
      }),
    staleTime: 60_000,
    gcTime: CACHE_RETENTION,
    retry: retryOptionalTransient,
  }
}

export function modelsVerificationQuery(
  days = 30,
): UseQueryOptions<
  ModelsVerification | null,
  Error,
  ModelsVerification | null,
  readonly unknown[]
> {
  return {
    queryKey: systemQueryKeys.modelsVerification(days),
    queryFn: ({ signal }) =>
      apiGet(`/models/verification?days=${days}`, modelsVerificationSchema.nullable(), {
        signal,
        allowNotFound: true,
      }),
    staleTime: FRESHNESS.pipeline,
    gcTime: CACHE_RETENTION,
    retry: retryOptionalTransient,
  }
}

export function modelsShadowQuery(
  limit = 50,
): UseQueryOptions<ModelsShadow | null, Error, ModelsShadow | null, readonly unknown[]> {
  return {
    queryKey: systemQueryKeys.modelsShadow(limit),
    queryFn: ({ signal }) =>
      apiGet(`/models/shadow?limit=${limit}`, modelsShadowSchema.nullable(), {
        signal,
        allowNotFound: true,
      }),
    staleTime: FRESHNESS.pipeline,
    gcTime: CACHE_RETENTION,
    retry: retryOptionalTransient,
  }
}

export function modelsDriftQuery(): UseQueryOptions<
  ModelsDrift | null,
  Error,
  ModelsDrift | null,
  readonly unknown[]
> {
  return {
    queryKey: systemQueryKeys.modelsDrift,
    queryFn: ({ signal }) =>
      apiGet('/models/drift', modelsDriftSchema.nullable(), {
        signal,
        allowNotFound: true,
      }),
    staleTime: FRESHNESS.pipeline,
    gcTime: CACHE_RETENTION,
    retry: retryOptionalTransient,
  }
}

/** Slim registry listing (`?slim=1`) for fast initial render of `/sistema?tab=modelos`. */
export const useModels = () =>
  useQuery<SystemModelsResponse, Error, SystemModelsResponse, readonly unknown[]>({
    queryKey: queryKeys.models,
    queryFn: ({ signal }) => apiGet('/models?slim=1', systemModelsResponseSchema, { signal }),
    staleTime: FRESHNESS.pipeline,
    gcTime: CACHE_RETENTION,
  })

/** Full registry listing with slice diagnostics, feature importance, params & lineage. */
export const useModelsFull = (options: { enabled?: boolean } = {}) =>
  useQuery<SystemModelsResponse, Error, SystemModelsResponse, readonly unknown[]>({
    queryKey: systemQueryKeys.modelsFull,
    queryFn: ({ signal }) => apiGet('/models', systemModelsResponseSchema, { signal }),
    staleTime: FRESHNESS.pipeline,
    gcTime: CACHE_RETENTION,
    enabled: options.enabled ?? true,
  })

/** Per-city observed/model/AEMET series and metrics, horizon-aware. */
export const useBenchmark = (city: string, hours = 24, horizon = 1) =>
  useQuery(benchmarkQuery(city, hours, horizon))

/** National benchmark summary, horizon-aware. */
export const useBenchmarkSummaryByHorizon = (horizon = 1) =>
  useQuery(benchmarkSummaryQuery(horizon))

/** Process-local API response-time & observability counters (`GET /metrics`). */
export const useServiceMetrics = () => useQuery(metricsQuery())

/** Closed-loop realized forecast verification (`GET /models/verification`). */
export const useModelsVerification = (days = 30, options: { enabled?: boolean } = {}) =>
  useQuery({
    ...modelsVerificationQuery(days),
    enabled: options.enabled ?? true,
  })

/** Champion vs Challenger live Shadow A/B telemetry (`GET /models/shadow`). */
export const useModelsShadow = (limit = 50, options: { enabled?: boolean } = {}) =>
  useQuery({
    ...modelsShadowQuery(limit),
    enabled: options.enabled ?? true,
  })

/** Live online feature drift & production PSI summary (`GET /models/drift`). */
export const useModelsDrift = (options: { enabled?: boolean } = {}) =>
  useQuery({
    ...modelsDriftQuery(),
    enabled: options.enabled ?? true,
  })
