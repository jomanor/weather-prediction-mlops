import { useEffect, useMemo, useState } from 'react'
import { z } from 'zod'

import { apiGet } from '@/api/client'
import {
  benchmarkSummarySchema,
  predictionSchema,
  seriesResponseSchema,
  stationsResponseSchema,
  type BenchmarkSummary,
  type Prediction,
  type StationCollection,
} from '@/api/schemas'

import type { StationEnrichment, StationEnrichmentMap } from './station-geojson'

/**
 * Spatial MLOps & synoptic pressure data loader for `StationMap`.
 *
 * Strategy:
 * 1. Zero extra requests when `/map/stations` already carries enriched
 *    `pressure` and `+1h` prediction fields (Wave 2 backend).
 * 2. Seamless standalone fallback: lazily fetches `/predictions/latest?horizon=H`,
 *    `/benchmark`, and `/weather/current` (when pressure is absent) via `apiGet`,
 *    caching in memory per horizon so rapid horizon scrubbing is instantaneous.
 */

export const ML_HORIZONS = [1, 3, 6, 12, 24] as const
export type MlHorizon = (typeof ML_HORIZONS)[number]
export type MlMapMode = 'residual' | 'mae'
export type MlDataStatus = 'idle' | 'loading' | 'ready' | 'empty' | 'unavailable'

export const latestPredictionsResponseSchema = z.object({
  count: z.number(),
  generated_at: z.string().nullish().transform((v) => v ?? null),
  predictions: z.array(predictionSchema),
})
export type LatestPredictionsResponse = z.infer<typeof latestPredictionsResponseSchema>

const PREDICTION_TTL_MS = 60_000
const AUX_TTL_MS = 300_000
const BAROMETRIC_TTL_MS = 600_000
const SERIES_MAX_CITIES = 15

const predictionCache = new Map<number, { fetchedAt: number; rows: Prediction[] }>()
const benchmarkCache = new Map<number, { fetchedAt: number; data: BenchmarkSummary }>()
let auxWeatherCache: {
  fetchedAt: number
  pressures: Map<string, number>
  clouds: Map<string, number>
} | null = null
let barometricCache: { fetchedAt: number; byCity: Map<string, number> } | null = null

/** Clear module caches (used in unit tests). */
export function resetMapMlCaches(): void {
  predictionCache.clear()
  benchmarkCache.clear()
  auxWeatherCache = null
  barometricCache = null
}

/**
 * Humanises a serving model registry name without hardcoding `"GBT"`:
 * e.g. `temp_prediction_1h_ElasticNet` -> `ElasticNet`,
 * `temp_prediction_6h_GradientBoostedTrees` -> `HistGBT`.
 */
export function humanizeModelName(name: string | null | undefined): string {
  if (!name) return 'Modelo ML'
  const lower = name.toLowerCase()
  if (lower.includes('elasticnet')) return 'ElasticNet'
  if (lower.includes('randomforest')) return 'RandomForest'
  if (lower.includes('histgradient') || lower.includes('histgbt') || lower.includes('gradientboosted')) {
    return 'HistGBT'
  }
  if (lower.includes('xgboost')) return 'XGBoost'
  if (lower.includes('lightgbm')) return 'LightGBM'
  if (lower.includes('ridge')) return 'Ridge'
  const parts = name.split('_').filter(Boolean)
  return parts.at(-1) ?? name
}

function readInlinePrediction(
  raw: Record<string, unknown>,
  horizon: MlHorizon,
): StationEnrichment | null {
  const pred = typeof raw.predicted_temperature === 'number' ? raw.predicted_temperature : null
  if (pred === null) return null
  const rawHorizon =
    typeof raw.prediction_horizon === 'number' ? raw.prediction_horizon : 1
  if (rawHorizon !== horizon) return null

  return {
    predicted_temperature: pred,
    predicted_rain: typeof raw.predicted_rain === 'number' ? raw.predicted_rain : null,
    temp_lower: typeof raw.temp_lower === 'number' ? raw.temp_lower : null,
    temp_upper: typeof raw.temp_upper === 'number' ? raw.temp_upper : null,
    prediction_delta:
      typeof raw.prediction_delta === 'number' ? raw.prediction_delta : null,
    prediction_horizon: rawHorizon,
    prediction_stale: raw.prediction_stale === true,
    model_name: typeof raw.model_name === 'string' ? raw.model_name : null,
    model_version: typeof raw.model_version === 'string' ? raw.model_version : null,
  }
}

export function extractInlinePredictions(
  collection: StationCollection | null,
  horizon: MlHorizon,
): Map<string, StationEnrichment> {
  const map = new Map<string, StationEnrichment>()
  for (const feature of collection?.features ?? []) {
    const raw = feature.properties as unknown as Record<string, unknown>
    const parsed = readInlinePrediction(raw, horizon)
    if (parsed) map.set(feature.properties.city, parsed)
  }
  return map
}

export function extractInlinePressures(
  collection: StationCollection | null,
): Map<string, number> {
  const map = new Map<string, number>()
  for (const feature of collection?.features ?? []) {
    const raw = feature.properties as unknown as Record<string, unknown>
    if (typeof raw.pressure === 'number' && Number.isFinite(raw.pressure)) {
      map.set(feature.properties.city, raw.pressure)
    }
  }
  return map
}

export interface MapMlDataResult {
  enrichment: StationEnrichmentMap
  status: MlDataStatus
  anyStale: boolean
  activeModelLabel: string | null
  predictionCount: number
  benchmarkCount: number
}

export interface UseMapMlDataParams {
  collection: StationCollection | null
  horizon: MlHorizon
  /** Fetch predictions (e.g. ML layer enabled, ML rain enabled, or station popup inspected). */
  fetchPredictions: boolean
  /** Fetch benchmark MAE summary (e.g. MAE mode active or popup inspected). */
  fetchBenchmark: boolean
  /** Fetch `/weather/current` fallback pressure when absent inline. */
  fetchPressure: boolean
  /** Fetch `/weather/current` fallback cloud_cover when absent inline. */
  fetchCloudCover?: boolean
  /** Lazily fetch 3h barometric tendency (`ΔP`) via chunked `/weather/series?hours=6&fields=pressure`. */
  fetchBarometric?: boolean
}

export function extractInlineCloudCover(
  collection: StationCollection | null,
): Map<string, number> {
  const map = new Map<string, number>()
  for (const feature of collection?.features ?? []) {
    const raw = feature.properties as unknown as Record<string, unknown>
    if (typeof raw.cloud_cover === 'number' && Number.isFinite(raw.cloud_cover)) {
      map.set(feature.properties.city, raw.cloud_cover)
    }
  }
  return map
}

export function useMapMlData({
  collection,
  horizon,
  fetchPredictions,
  fetchBenchmark,
  fetchPressure,
  fetchCloudCover = false,
  fetchBarometric = false,
}: UseMapMlDataParams): MapMlDataResult {
  const inlinePredictions = useMemo(
    () => extractInlinePredictions(collection, horizon),
    [collection, horizon],
  )
  const inlinePressures = useMemo(() => extractInlinePressures(collection), [collection])
  const inlineClouds = useMemo(() => extractInlineCloudCover(collection), [collection])
  const cityList = useMemo(
    () => (collection?.features ?? []).map((f) => f.properties.city).filter(Boolean),
    [collection],
  )

  const [fetchedRows, setFetchedRows] = useState<Prediction[] | null>(null)
  const [predStatus, setPredStatus] = useState<MlDataStatus>('idle')
  const [benchmark, setBenchmark] = useState<BenchmarkSummary | null>(
    () => benchmarkCache.get(horizon)?.data ?? null,
  )
  const [fallbackPressures, setFallbackPressures] = useState<Map<string, number>>(
    () => auxWeatherCache?.pressures ?? new Map(),
  )
  const [fallbackClouds, setFallbackClouds] = useState<Map<string, number>>(
    () => auxWeatherCache?.clouds ?? new Map(),
  )
  const [barometricDeltas, setBarometricDeltas] = useState<Map<string, number>>(
    () => barometricCache?.byCity ?? new Map(),
  )

  /* 1. Predictions for the requested horizon (skip network if inline already satisfies it). */
  useEffect(() => {
    if (inlinePredictions.size > 0) {
      setPredStatus('ready')
      return
    }
    if (!fetchPredictions) return

    const cached = predictionCache.get(horizon)
    if (cached && Date.now() - cached.fetchedAt < PREDICTION_TTL_MS) {
      setFetchedRows(cached.rows)
      setPredStatus(cached.rows.length > 0 ? 'ready' : 'empty')
      return
    }

    const controller = new AbortController()
    let active = true
    setPredStatus('loading')

    void apiGet(`/predictions/latest?horizon=${horizon}`, latestPredictionsResponseSchema, {
      signal: controller.signal,
      allowNotFound: true,
    })
      .then((response) => {
        if (!active) return
        const rows = response?.predictions ?? []
        predictionCache.set(horizon, { fetchedAt: Date.now(), rows })
        setFetchedRows(rows)
        setPredStatus(rows.length > 0 ? 'ready' : 'empty')
      })
      .catch(() => {
        if (!active || controller.signal.aborted) return
        setPredStatus('unavailable')
      })

    return () => {
      active = false
      controller.abort()
    }
  }, [fetchPredictions, horizon, inlinePredictions.size])

  /* 2. Horizon-aware benchmark summary (lazy, cached 5 min per horizon). */
  useEffect(() => {
    if (!fetchBenchmark) return
    const cached = benchmarkCache.get(horizon)
    if (cached && Date.now() - cached.fetchedAt < AUX_TTL_MS) {
      setBenchmark(cached.data)
      return
    }

    const controller = new AbortController()
    let active = true
    const path = horizon === 1 ? '/benchmark' : `/benchmark?horizon=${horizon}`

    void apiGet(path, benchmarkSummarySchema, {
      signal: controller.signal,
      allowNotFound: true,
    })
      .then((data) => {
        if (!active || !data) return
        benchmarkCache.set(horizon, { fetchedAt: Date.now(), data })
        setBenchmark(data)
      })
      .catch(() => {
        /* Benchmark enrichment is optional; stay silent if unavailable. */
      })

    return () => {
      active = false
      controller.abort()
    }
  }, [fetchBenchmark, horizon])

  /* 3. Pressure & cloud_cover fallback from `/weather/current` when absent inline. */
  useEffect(() => {
    const needsPressure = fetchPressure && inlinePressures.size === 0
    const needsClouds = fetchCloudCover && inlineClouds.size === 0
    if (!needsPressure && !needsClouds) return
    if (auxWeatherCache && Date.now() - auxWeatherCache.fetchedAt < AUX_TTL_MS) {
      setFallbackPressures(auxWeatherCache.pressures)
      setFallbackClouds(auxWeatherCache.clouds)
      return
    }

    const controller = new AbortController()
    let active = true

    void apiGet('/weather/current', stationsResponseSchema, {
      signal: controller.signal,
      allowNotFound: true,
    })
      .then((response) => {
        if (!active || !response) return
        const nextP = new Map<string, number>()
        const nextC = new Map<string, number>()
        for (const station of response.stations) {
          if (station.pressure !== null && Number.isFinite(station.pressure)) {
            nextP.set(station.city, station.pressure)
          }
          if (station.cloud_cover !== null && Number.isFinite(station.cloud_cover)) {
            nextC.set(station.city, station.cloud_cover)
          }
        }
        auxWeatherCache = { fetchedAt: Date.now(), pressures: nextP, clouds: nextC }
        setFallbackPressures(nextP)
        setFallbackClouds(nextC)
      })
      .catch(() => {
        /* Isobars & clouds degrade gracefully when aux telemetry is absent. */
      })

    return () => {
      active = false
      controller.abort()
    }
  }, [fetchPressure, fetchCloudCover, inlinePressures.size, inlineClouds.size])

  /* 4. Lazy 3h barometric tendency (`ΔP_3h`) via chunked `/weather/series` (<= 15 cities/call, cached 10 min). */
  useEffect(() => {
    if (!fetchBarometric || cityList.length === 0) return
    if (barometricCache && Date.now() - barometricCache.fetchedAt < BAROMETRIC_TTL_MS) {
      setBarometricDeltas(barometricCache.byCity)
      return
    }

    const controller = new AbortController()
    let active = true
    const chunks: string[][] = []
    for (let i = 0; i < cityList.length; i += SERIES_MAX_CITIES) {
      chunks.push(cityList.slice(i, i + SERIES_MAX_CITIES))
    }

    void Promise.all(
      chunks.map((chunk) => {
        const query = encodeURIComponent(chunk.join(','))
        return apiGet(`/weather/series?cities=${query}&hours=6&fields=pressure`, seriesResponseSchema, {
          signal: controller.signal,
          allowNotFound: true,
        })
      }),
    )
      .then((responses) => {
        if (!active) return
        const next = new Map<string, number>()
        for (const resp of responses) {
          if (!resp) continue
          for (const series of resp.cities) {
            const pts = series.points.filter(
              (pt) => pt.pressure !== null && Number.isFinite(pt.pressure),
            )
            if (pts.length < 2) continue
            const latest = pts[pts.length - 1]
            const latestMs = new Date(latest.observed_at).getTime()
            const targetMs = Number.isFinite(latestMs) ? latestMs - 3 * 3_600_000 : NaN
            /* Choose the observation closest to 3 hours before latest (falling back to earliest). */
            let refPt = pts[0]
            if (Number.isFinite(targetMs)) {
              let bestDiff = Infinity
              for (let k = 0; k < pts.length - 1; k += 1) {
                const ms = new Date(pts[k].observed_at).getTime()
                if (!Number.isFinite(ms)) continue
                const diff = Math.abs(ms - targetMs)
                if (diff < bestDiff) {
                  bestDiff = diff
                  refPt = pts[k]
                }
              }
            }
            if (latest.pressure !== null && refPt.pressure !== null) {
              next.set(series.city, latest.pressure - refPt.pressure)
            }
          }
        }
        barometricCache = { fetchedAt: Date.now(), byCity: next }
        setBarometricDeltas(next)
      })
      .catch(() => {
        /* Barometric tendency degrades cleanly if series endpoint is offline. */
      })

    return () => {
      active = false
      controller.abort()
    }
  }, [fetchBarometric, cityList])

  /* Merge inline + fetched predictions, benchmark MAE, pressure, cloud cover and ΔP_3h. */
  return useMemo(() => {
    const merged = new Map<string, StationEnrichment>()
    const getOrCreate = (city: string): StationEnrichment => {
      let entry = merged.get(city)
      if (!entry) {
        entry = {}
        merged.set(city, entry)
      }
      return entry
    }

    const pressures = inlinePressures.size > 0 ? inlinePressures : fallbackPressures
    for (const [city, value] of pressures) {
      getOrCreate(city).pressure = value
    }
    const clouds = inlineClouds.size > 0 ? inlineClouds : fallbackClouds
    for (const [city, value] of clouds) {
      getOrCreate(city).cloud_cover = value
    }
    for (const [city, delta] of barometricDeltas) {
      getOrCreate(city).pressure_delta_3h = delta
    }

    let anyStale = false
    let activeModelName: string | null = null
    let predictionCount = 0

    if (inlinePredictions.size > 0) {
      for (const [city, pred] of inlinePredictions) {
        Object.assign(getOrCreate(city), pred)
        predictionCount += 1
        if (pred.prediction_stale) anyStale = true
        if (!activeModelName && pred.model_name) activeModelName = pred.model_name
      }
    } else if (fetchedRows) {
      for (const row of fetchedRows) {
        if (row.horizon_hours !== horizon) continue
        const target = getOrCreate(row.city)
        target.predicted_temperature = row.predicted_temperature
        target.predicted_rain = row.predicted_rain
        target.temp_lower = row.temp_lower
        target.temp_upper = row.temp_upper
        target.prediction_horizon = row.horizon_hours
        target.prediction_stale = row.stale
        target.model_name = row.temp_model_name
        target.model_version = row.temp_model_version
        if (row.predicted_temperature !== null && row.observed_temperature !== null) {
          target.prediction_delta = row.predicted_temperature - row.observed_temperature
        }
        if (row.predicted_temperature !== null) predictionCount += 1
        if (row.stale) anyStale = true
        if (!activeModelName && row.temp_model_name) activeModelName = row.temp_model_name
      }
    }

    let benchmarkCount = 0
    if (benchmark) {
      for (const row of benchmark.cities) {
        const target = getOrCreate(row.city)
        target.model_mae = row.model.mae
        target.aemet_mae = row.aemet.mae
        if (row.model.mae !== null && row.aemet.mae !== null) benchmarkCount += 1
      }
    }

    const status: MlDataStatus =
      inlinePredictions.size > 0
        ? 'ready'
        : predStatus === 'idle' && predictionCount > 0
          ? 'ready'
          : predStatus

    return {
      enrichment: merged,
      status,
      anyStale,
      activeModelLabel: activeModelName ? humanizeModelName(activeModelName) : null,
      predictionCount,
      benchmarkCount,
    }
  }, [
    barometricDeltas,
    benchmark,
    fallbackClouds,
    fallbackPressures,
    fetchedRows,
    horizon,
    inlineClouds,
    inlinePredictions,
    inlinePressures,
    predStatus,
  ])
}
