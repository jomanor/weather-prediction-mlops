import { useMemo } from 'react'
import { useQuery } from '@tanstack/react-query'
import { z } from 'zod'

import { CACHE_RETENTION, FRESHNESS } from '@/api/cache'
import { apiGet } from '../../api/client'
import { queryKeys, STATION_SERIES_FIELDS } from '@/api/queries'
import {
  diurnalSchema,
  predictionSchema,
  seriesResponseSchema,
  stationCollectionSchema,
  type City,
  type DiurnalCell,
  type WeatherPoint,
} from '@/api/schemas'
import {
  buildEnhancedWindRose,
  buildWindRoseFromPoints,
  type EnhancedWindRoseModel,
} from '@/lib/meteogram'
import { buildDiurnalCellsFromSeries } from '@/lib/regions'

/**
 * Shared React Query hooks for the fresh meteorological views.
 *
 * Kept inside `components/charts/` so neither `ClimateViewsDialog` nor
 * `features/dashboard` reaches across feature boundaries, and `src/api/queries.ts`
 * stays untouched.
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

const sampleCount = z
  .number()
  .nullish()
  .transform((value) => value ?? 0)

const windSpeedBandsObjectSchema = z
  .object({
    calm: sampleCount,
    light: sampleCount,
    moderate: sampleCount,
    strong: sampleCount,
    gale: sampleCount,
  })
  .partial()

/** Additive wind-rose payload schema (accepts legacy, object-bands and tuple-bands payloads). */
export const extendedWindRoseSectorSchema = z.object({
  sector: z.number(),
  count: sampleCount,
  mean_speed: nullableNumber,
  avg_speed: nullableNumber.optional(),
  max_speed: nullableNumber.optional(),
  bands: z.union([z.array(z.number()), windSpeedBandsObjectSchema]).nullish(),
})

export const extendedWindRoseSchema = z.object({
  city: z.string(),
  days: z.number(),
  generated_at: nullableString,
  sectors: z.array(extendedWindRoseSectorSchema),
  calm_count: nullableNumber.optional(),
  total_observations: nullableNumber.optional(),
  vector_direction: nullableNumber.optional(),
  vector_speed: nullableNumber.optional(),
})

export type ExtendedWindRoseResponse = z.infer<typeof extendedWindRoseSchema>

/* ------------------------------------------------------------------------- *
 * Closed-loop verification schema (`GET /api/v1/models/verification`)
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
    rain_hit_rate: nullableNumber,
    latest_target_at: nullableString,
  })
  .partial()

export interface ModelAccuracyHorizonRow {
  horizon_hours: number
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
  rain_hit_rate: number | null
}

const rawHorizonSchema = verificationWindowSchema.extend({
  horizon_hours: z.number().optional(),
  horizon: z.number().optional(),
  windows: z.record(z.string(), verificationWindowSchema).nullish(),
})

function normalizeAccuracyRow(
  horizonHours: number,
  raw: z.infer<typeof verificationWindowSchema>,
): ModelAccuracyHorizonRow {
  return {
    horizon_hours: horizonHours,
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
    rain_hit_rate: raw.rain_hit_rate ?? null,
  }
}

export const modelAccuracyVerificationSchema = z
  .object({
    generated_at: nullableString,
    days: nullableNumber,
    overall: verificationWindowSchema.nullish(),
    summary: verificationWindowSchema.nullish(),
    horizons: z.array(rawHorizonSchema).nullish(),
    by_horizon: z.array(rawHorizonSchema).nullish(),
  })
  .partial()
  .transform((payload) => {
    const sourceHorizons = payload.horizons ?? payload.by_horizon ?? []
    const preferredKey = payload.days === 7 ? '7d' : '30d'
    const horizons: ModelAccuracyHorizonRow[] = []

    for (const item of sourceHorizons) {
      const h = item.horizon_hours ?? item.horizon
      if (typeof h !== 'number') continue
      if (item.windows && Object.keys(item.windows).length > 0) {
        const picked =
          item.windows[preferredKey] ??
          item.windows['30d'] ??
          item.windows['7d'] ??
          Object.values(item.windows)[0]
        if (picked) horizons.push(normalizeAccuracyRow(h, picked))
      } else {
        horizons.push(normalizeAccuracyRow(h, item))
      }
    }
    horizons.sort((a, b) => a.horizon_hours - b.horizon_hours)

    const overallRaw = payload.overall ?? payload.summary ?? null
    const overall = overallRaw ? normalizeAccuracyRow(0, overallRaw) : null

    return {
      generated_at: payload.generated_at ?? null,
      days: payload.days ?? null,
      overall,
      horizons,
    }
  })

export type ModelAccuracyVerification = z.infer<typeof modelAccuracyVerificationSchema>

/* ------------------------------------------------------------------------- *
 * Extended Benchmark Summary (with additive RainBenchmarkMetrics from #71)
 * ------------------------------------------------------------------------- */

const rainBenchmarkMetricsSchema = z
  .object({
    n_samples: sampleCount,
    rain_events: sampleCount,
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

export type RainBenchmarkSummary = z.infer<typeof rainBenchmarkMetricsSchema>

const benchmarkCityMetricsSchema = z.object({
  mae: nullableNumber,
  rmse: nullableNumber,
  bias: nullableNumber,
  n: sampleCount,
})

export const extendedBenchmarkSummarySchema = z.object({
  generated_at: nullableString,
  aemet_configured: z.boolean().optional().transform((v) => v ?? false),
  rain: rainBenchmarkMetricsSchema.nullish(),
  cities: z.array(
    z.object({
      city: z.string(),
      n: sampleCount,
      model: benchmarkCityMetricsSchema,
      aemet: benchmarkCityMetricsSchema,
      rain: rainBenchmarkMetricsSchema.nullish(),
    }),
  ),
})
export type ExtendedBenchmarkSummary = z.infer<typeof extendedBenchmarkSummarySchema>

/** National Temp + Rain benchmark roll-up (shared cache key with `useBenchmarkSummary`). */
export function useBenchmarkAccuracySummary(enabled = true) {
  return useQuery({
    queryKey: queryKeys.benchmarkSummary,
    queryFn: ({ signal }) =>
      apiGet('/benchmark', extendedBenchmarkSummarySchema, { signal, allowNotFound: true }),
    enabled,
    staleTime: FRESHNESS.pipeline,
    gcTime: CACHE_RETENTION,
    retry: 1,
  })
}

/* ------------------------------------------------------------------------- *
 * Shared Query Hooks
 * ------------------------------------------------------------------------- */

/** Prediction history for one city (shared by MeteogramChart in panel & modal). */
export function useStationPredictions(city: string, limit = 200) {
  return useQuery({
    queryKey: queryKeys.predictions(city, limit),
    queryFn: ({ signal }) =>
      apiGet(
        `/predictions/${encodeURIComponent(city)}?limit=${limit}`,
        z.array(predictionSchema),
        { signal, allowNotFound: true },
      ),
    enabled: Boolean(city),
    staleTime: FRESHNESS.pipeline,
    gcTime: CACHE_RETENTION,
    retry: 1,
  })
}

/** Bulk map GeoJSON (shared by RangeCompareChart to show live rain prob %). */
export function useMapStationsLive(enabled = true) {
  return useQuery({
    queryKey: queryKeys.mapStations,
    queryFn: ({ signal }) =>
      apiGet('/map/stations', stationCollectionSchema, { signal, allowNotFound: true }),
    enabled,
    staleTime: FRESHNESS.currentWeather,
    gcTime: CACHE_RETENTION,
    retry: 1,
  })
}

const MAX_BULK_CHUNK = 15
const MAX_MULTI_CITIES = 60

/**
 * Bulk observation series for 1–60 stations (auto-chunked in safe 15-city slices).
 * Powers `RangeCompareChart` and short-window (`24 h` / `72 h`) `DiurnalHeatmap`.
 */
export function useMultiStationSeries(
  cities: readonly string[],
  hours = 24,
  fields?: readonly string[],
  enabled = true,
) {
  const uniqueCities = useMemo(() => {
    const out: string[] = []
    const seen = new Set<string>()
    for (const raw of cities) {
      const name = raw.trim()
      if (name && !seen.has(name)) {
        seen.add(name)
        out.push(name)
        if (out.length >= MAX_MULTI_CITIES) break
      }
    }
    return out
  }, [cities])

  const clampedHours = Math.min(168, Math.max(1, Math.trunc(hours)))
  const fieldKey = fields && fields.length > 0 ? fields.join(',') : 'all'
  const fieldsSuffix = fields && fields.length > 0 ? `&fields=${fields.join(',')}` : ''

  return useQuery({
    queryKey: ['series', 'multi', uniqueCities.join('|'), clampedHours, fieldKey] as const,
    queryFn: async ({ signal }) => {
      if (uniqueCities.length <= MAX_BULK_CHUNK) {
        const path =
          `/weather/series?cities=${uniqueCities.map(encodeURIComponent).join(',')}` +
          `&hours=${clampedHours}${fieldsSuffix}`
        return apiGet(path, seriesResponseSchema, { signal })
      }
      const chunks: string[][] = []
      for (let i = 0; i < uniqueCities.length; i += MAX_BULK_CHUNK) {
        chunks.push(uniqueCities.slice(i, i + MAX_BULK_CHUNK))
      }
      const responses = await Promise.all(
        chunks.map((chunk) =>
          apiGet(
            `/weather/series?cities=${chunk.map(encodeURIComponent).join(',')}&hours=${clampedHours}${fieldsSuffix}`,
            seriesResponseSchema,
            { signal },
          ),
        ),
      )
      const mergedCities = responses.flatMap((res) => res.cities)
      return {
        hours: clampedHours,
        count: mergedCities.reduce((sum, entry) => sum + entry.count, 0),
        cities: mergedCities,
      }
    },
    enabled: enabled && uniqueCities.length > 0,
    staleTime: FRESHNESS.series,
    gcTime: CACHE_RETENTION,
    retry: 1,
  })
}

/** Closed-loop verification metrics (`GET /api/v1/models/verification?days=N`). */
export function useModelsVerificationSummary(days = 30, city?: string) {
  const clampedDays = Math.min(365, Math.max(1, Math.trunc(days)))
  const params = new URLSearchParams({ days: String(clampedDays) })
  if (city) params.set('city', city)
  return useQuery({
    queryKey: ['models', 'verification', clampedDays, city ?? 'all'] as const,
    queryFn: ({ signal }) =>
      apiGet(`/models/verification?${params.toString()}`, modelAccuracyVerificationSchema, {
        signal,
        allowNotFound: true,
      }),
    staleTime: FRESHNESS.pipeline,
    gcTime: CACHE_RETENTION,
    retry: 1,
  })
}

/**
 * Dual-source Diurnal hook:
 * - For `days <= 3` (`24 h` / `72 h`), computes exact local-hour means from
 *   `/weather/series?hours=days*24` (fast, zero 422 on backend `ge=7`).
 * - For `days >= 7` (`7 d | 14 d | 30 d | 90 d | 180 d`), queries
 *   `/analytics/diurnal?days=N`, falling back seamlessly to `/weather/series`
 *   if `days === 7` ever errors.
 */
export function useDiurnalView(
  days: number,
  selectedCities: readonly string[],
  cityRegistry?: readonly City[],
) {
  const useSeriesDirectly = days <= 3
  const targetCities = useMemo(() => {
    if (selectedCities.length > 0) return selectedCities.slice(0, MAX_MULTI_CITIES)
    return (cityRegistry ?? []).map((c) => c.name).slice(0, MAX_MULTI_CITIES)
  }, [selectedCities, cityRegistry])

  const analyticsQuery = useQuery({
    queryKey: queryKeys.analyticsDiurnal(days),
    queryFn: ({ signal }) =>
      apiGet(`/analytics/diurnal?days=${days}`, diurnalSchema, { signal }),
    enabled: !useSeriesDirectly,
    staleTime: FRESHNESS.pipeline,
    gcTime: CACHE_RETENTION,
    retry: 1,
  })

  const allowFallbackSeries = !useSeriesDirectly && days <= 7 && analyticsQuery.isError
  const seriesQuery = useMultiStationSeries(
    targetCities,
    Math.min(168, days * 24),
    ['temperature'],
    useSeriesDirectly || allowFallbackSeries,
  )

  const cells: DiurnalCell[] = useMemo(() => {
    if (useSeriesDirectly || (allowFallbackSeries && seriesQuery.data)) {
      return buildDiurnalCellsFromSeries(seriesQuery.data?.cities ?? [], cityRegistry)
    }
    return analyticsQuery.data?.cells ?? []
  }, [useSeriesDirectly, allowFallbackSeries, seriesQuery.data, analyticsQuery.data, cityRegistry])

  const activeQuery = useSeriesDirectly || allowFallbackSeries ? seriesQuery : analyticsQuery

  return {
    cells,
    source: useSeriesDirectly || allowFallbackSeries ? ('series' as const) : ('analytics' as const),
    isLoading: activeQuery.isLoading,
    isError: activeQuery.isError,
    error: activeQuery.error,
    refetch: activeQuery.refetch,
  }
}

const NO_POINTS: WeatherPoint[] = []

/**
 * Dual-source Wind Rose hook:
 * - For `days <= 7` (`24 h | 72 h | 7 d`), reads hourly `(wind_speed, wind_direction)`
 *   from `/weather/series?cities=...&hours=days*24`, yielding exact 5-band Beaufort
 *   stacks, Calm % donut, max hourly speed, and resultant vector with zero backend changes.
 * - For `days > 7` (`30 d | 90 d | 180 d`), reads `/analytics/wind-rose?city=...&days=N`.
 */
export function useWindRoseView(city: string, days: number) {
  const useSeries = days <= 7
  const hours = Math.min(168, Math.max(24, days * 24))

  const seriesQuery = useQuery({
    queryKey: queryKeys.series(city, hours),
    queryFn: ({ signal }) =>
      apiGet(
        `/weather/series?cities=${encodeURIComponent(city)}&hours=${hours}&fields=${STATION_SERIES_FIELDS.join(',')}`,
        seriesResponseSchema,
        { signal },
      ),
    enabled: Boolean(city) && useSeries,
    staleTime: FRESHNESS.series,
    gcTime: CACHE_RETENTION,
    retry: 1,
  })

  const analyticsQuery = useQuery({
    queryKey: queryKeys.analyticsWindRose(city, days),
    queryFn: ({ signal }) =>
      apiGet(
        `/analytics/wind-rose?city=${encodeURIComponent(city)}&days=${days}`,
        extendedWindRoseSchema,
        { signal },
      ),
    enabled: Boolean(city) && !useSeries,
    staleTime: FRESHNESS.pipeline,
    gcTime: CACHE_RETENTION,
    retry: 1,
  })

  const points = useMemo(
    () => seriesQuery.data?.cities.find((entry) => entry.city === city)?.points ?? NO_POINTS,
    [seriesQuery.data, city],
  )

  const model: EnhancedWindRoseModel | null = useMemo(() => {
    if (useSeries) {
      return seriesQuery.data ? buildWindRoseFromPoints(points) : null
    }
    if (!analyticsQuery.data) return null
    return buildEnhancedWindRose(analyticsQuery.data.sectors, {
      calm_count: analyticsQuery.data.calm_count,
      total_observations: analyticsQuery.data.total_observations,
      vector_direction: analyticsQuery.data.vector_direction,
      vector_speed: analyticsQuery.data.vector_speed,
    })
  }, [useSeries, seriesQuery.data, points, analyticsQuery.data])

  const activeQuery = useSeries ? seriesQuery : analyticsQuery

  return {
    model,
    points: useSeries ? points : undefined,
    sectors: !useSeries ? analyticsQuery.data?.sectors : undefined,
    meta:
      !useSeries && analyticsQuery.data
        ? {
            calm_count: analyticsQuery.data.calm_count,
            total_observations: analyticsQuery.data.total_observations,
            vector_direction: analyticsQuery.data.vector_direction,
            vector_speed: analyticsQuery.data.vector_speed,
          }
        : undefined,
    isLoading: activeQuery.isLoading,
    isError: activeQuery.isError,
    error: activeQuery.error,
    refetch: activeQuery.refetch,
  }
}
