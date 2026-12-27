import { useEffect, useState } from 'react'
import { z } from 'zod'

import { apiGet } from '@/api/client'
import { formatTemperature, isNum, type UnitSystem } from '@/lib/format'

import type { ScalarStation } from './spatial-field'
import type { StationFeatureCollection } from './station-geojson'
import type { WeatherStationSample } from './weather-field'
import type { WindStation } from './wind-field'

const optionalNullableNumber = z
  .number()
  .nullish()
  .transform((value) => (typeof value === 'number' && Number.isFinite(value) ? value : null))

const optionalNullableString = z
  .string()
  .nullish()
  .transform((value) => value ?? null)

export const spainLivePropertiesSchema = z.object({
  name: z.string(),
  province: z.string(),
  community: z.string(),
  elevation: optionalNullableNumber,
  temperature: optionalNullableNumber,
  apparent_temperature: optionalNullableNumber,
  humidity: optionalNullableNumber,
  rain: optionalNullableNumber,
  precipitation: optionalNullableNumber,
  weather_code: optionalNullableNumber,
  cloud_cover: optionalNullableNumber,
  pressure: optionalNullableNumber,
  wind_speed: optionalNullableNumber,
  wind_direction: optionalNullableNumber,
  wind_gusts: optionalNullableNumber,
  observed_at: optionalNullableString,
})

export const spainLiveFeatureSchema = z.object({
  type: z.literal('Feature'),
  geometry: z.object({
    type: z.literal('Point'),
    coordinates: z.tuple([z.number(), z.number()]),
  }),
  properties: spainLivePropertiesSchema,
})

export const spainLiveFeatureCollectionSchema = z.object({
  type: z.literal('FeatureCollection'),
  count: z.number(),
  fetched_at: z.string(),
  degraded: z.boolean(),
  source: z.enum(['open-meteo', 'stale-cache', 'persisted-stations', 'unavailable']),
  features: z.array(spainLiveFeatureSchema),
})

export type SpainLiveProperties = z.infer<typeof spainLivePropertiesSchema>
export type SpainLiveFeature = z.infer<typeof spainLiveFeatureSchema>
export type SpainLiveCollection = z.infer<typeof spainLiveFeatureCollectionSchema>

export type SpainLiveStatus = 'idle' | 'loading' | 'ready' | 'error'

export interface SpainLiveDisplayProperties extends SpainLiveProperties {
  temp_label: string
  is_primary: boolean
}

export interface SpainLiveDisplayCollection {
  type: 'FeatureCollection'
  features: Array<{
    type: 'Feature'
    id: string
    geometry: { type: 'Point'; coordinates: [number, number] }
    properties: SpainLiveDisplayProperties
  }>
}

export interface MergedSpatialSamples {
  wind: WindStation[]
  temperature: ScalarStation[]
  apparent: ScalarStation[]
  humidity: ScalarStation[]
  pressure: ScalarStation[]
  weather: WeatherStationSample[]
}

export const SPAIN_LIVE_SNAPSHOT_KEY = 'meteoml.spain-live.v1'
export const SPAIN_LIVE_TIMEOUT_MS = 28_000
const CACHE_TTL_MS = 10 * 60 * 1000
const WARM_SNAPSHOT_MAX_AGE_MS = 24 * 60 * 60 * 1000
const DEFAULT_RETRY_DELAYS_MS: readonly number[] = [2_000, 4_000]

let cachedCollection: { data: SpainLiveCollection; fetchedAtMs: number } | null = null
let inflightRequest: Promise<SpainLiveCollection> | null = null

export interface FetchSpainLiveOptions {
  timeoutMs?: number
  retryDelaysMs?: readonly number[]
}

function readWarmSnapshot(nowMs = Date.now()): SpainLiveCollection | null {
  try {
    const raw = localStorage.getItem(SPAIN_LIVE_SNAPSHOT_KEY)
    if (!raw) return null
    const parsed: unknown = JSON.parse(raw)
    if (!parsed || typeof parsed !== 'object') return null
    const record = parsed as Record<string, unknown>
    if (
      typeof record.savedAtMs !== 'number' ||
      !Number.isFinite(record.savedAtMs) ||
      nowMs - record.savedAtMs > WARM_SNAPSHOT_MAX_AGE_MS
    ) {
      return null
    }
    const validated = spainLiveFeatureCollectionSchema.safeParse(record.data)
    if (!validated.success) return null
    if (validated.data.degraded && validated.data.features.length === 0) return null
    return validated.data
  } catch {
    return null
  }
}

function writeWarmSnapshot(data: SpainLiveCollection, nowMs = Date.now()): void {
  if (data.degraded && data.features.length === 0) return
  try {
    localStorage.setItem(
      SPAIN_LIVE_SNAPSHOT_KEY,
      JSON.stringify({ savedAtMs: nowMs, data }),
    )
  } catch {
    /* Private browsing / storage quota exceeded: continue cleanly in memory. */
  }
}

function isTransientSpainLiveError(error: unknown): boolean {
  if (!error || typeof error !== 'object') return true
  const rec = error as { name?: unknown; status?: unknown; isTransient?: unknown }
  if (rec.name === 'AbortError') return false
  if (rec.name === 'TimeoutError') return true
  if (typeof rec.isTransient === 'boolean') return rec.isTransient
  if (typeof rec.status === 'number') {
    return (
      rec.status === 0 ||
      rec.status === 408 ||
      rec.status === 502 ||
      rec.status === 503 ||
      rec.status === 504
    )
  }
  return true
}

function waitMs(ms: number): Promise<void> {
  if (ms <= 0) return Promise.resolve()
  return new Promise((resolve) => {
    setTimeout(resolve, ms)
  })
}

async function fetchAttemptWithTimeout(timeoutMs: number): Promise<SpainLiveCollection> {
  const controller = new AbortController()
  let timedOut = false
  const timer = setTimeout(() => {
    timedOut = true
    controller.abort()
  }, timeoutMs)

  try {
    return await apiGet('/map/spain-live', spainLiveFeatureCollectionSchema, {
      signal: controller.signal,
    })
  } catch (error) {
    if (timedOut) {
      const timeoutErr = new Error('Tiempo de espera agotado al conectar con Red España.') as Error & {
        status: number
        isTransient: boolean
      }
      timeoutErr.name = 'TimeoutError'
      timeoutErr.status = 504
      timeoutErr.isTransient = true
      throw timeoutErr
    }
    throw error
  } finally {
    clearTimeout(timer)
  }
}

export function resetSpainLiveCache(): void {
  cachedCollection = null
  inflightRequest = null
  try {
    localStorage.removeItem(SPAIN_LIVE_SNAPSHOT_KEY)
  } catch {
    /* Ignore in restricted environments. */
  }
}

/**
 * Fetch the zero-storage 120-city real-time Spain mesh (`GET /api/v1/map/spain-live`)
 * with 10-minute client TTL caching, 28 s per-attempt timeout, 2-retry transient
 * cold-start backoff, single-flight coalescing, and `localStorage` warm snapshot.
 */
export async function fetchSpainLive(
  nowMs = Date.now(),
  options: FetchSpainLiveOptions = {},
): Promise<SpainLiveCollection> {
  if (cachedCollection && nowMs - cachedCollection.fetchedAtMs < CACHE_TTL_MS) {
    return cachedCollection.data
  }
  if (inflightRequest) return inflightRequest

  const timeoutMs = options.timeoutMs ?? SPAIN_LIVE_TIMEOUT_MS
  const retryDelaysMs = options.retryDelaysMs ?? DEFAULT_RETRY_DELAYS_MS

  const run = async (): Promise<SpainLiveCollection> => {
    let lastError: unknown
    for (let attempt = 0; attempt <= retryDelaysMs.length; attempt += 1) {
      try {
        const data = await fetchAttemptWithTimeout(timeoutMs)
        const isEmptyDegraded = data.degraded && data.features.length === 0
        if (!isEmptyDegraded && (!data.degraded || !cachedCollection)) {
          const stampedAt = Date.now()
          cachedCollection = { data, fetchedAtMs: stampedAt }
          if (!data.degraded) writeWarmSnapshot(data, stampedAt)
        }
        return data
      } catch (error) {
        lastError = error
        if (attempt >= retryDelaysMs.length || !isTransientSpainLiveError(error)) {
          throw error
        }
        await waitMs(retryDelaysMs[attempt])
      }
    }
    throw lastError
  }

  inflightRequest = run().finally(() => {
    inflightRequest = null
  })

  return inflightRequest
}

/**
 * Lazy hook for the 120-city Spain mesh: fires zero network calls while the
 * `spain-live` layer is disabled, hydrates instantly from the `localStorage` warm
 * snapshot (`meteoml.spain-live.v1`) during Render cold starts, and shares a
 * 10-minute live cache across remounts.
 */
export function useSpainLive(enabled: boolean): {
  status: SpainLiveStatus
  data: SpainLiveCollection | null
  error: string | null
} {
  const [data, setData] = useState<SpainLiveCollection | null>(() => {
    if (!enabled) return null
    const now = Date.now()
    if (cachedCollection && now - cachedCollection.fetchedAtMs < CACHE_TTL_MS) {
      return cachedCollection.data
    }
    return readWarmSnapshot(now)
  })
  const [status, setStatus] = useState<SpainLiveStatus>(() =>
    enabled ? (data ? 'ready' : 'loading') : 'idle',
  )
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (!enabled) {
      setStatus('idle')
      return
    }
    let cancelled = false
    const warm = data ?? readWarmSnapshot()
    if (warm && !data) {
      setData(warm)
      setStatus('ready')
    } else {
      setStatus((current) => (current === 'ready' && warm ? 'ready' : 'loading'))
    }
    setError(null)

    void fetchSpainLive()
      .then((collection) => {
        if (cancelled) return
        setData(collection)
        setStatus('ready')
      })
      .catch(() => {
        if (cancelled) return
        if (warm) {
          /* Keep warm snapshot visible while backend is cold/unreachable. */
          setStatus('ready')
          return
        }
        setStatus('error')
        setError('No se pudo cargar la red en vivo de España.')
      })

    return () => {
      cancelled = true
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [enabled])

  return { status, data, error }
}

function normalizeCityKey(name: string): string {
  return name
    .trim()
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
}

/**
 * Prepare GeoJSON features for MapLibre's `meteoml-spain-live` source,
 * formatting temperature labels in the user's unit system and flagging primary
 * ML stations so secondary pills never double-stack underneath primary pins.
 */
export function toSpainLiveDisplayGeoJSON(
  collection: SpainLiveCollection | null,
  primaryCityNames: ReadonlySet<string>,
  units: UnitSystem,
): SpainLiveDisplayCollection {
  if (!collection || collection.features.length === 0) {
    return { type: 'FeatureCollection', features: [] }
  }
  const normalizedPrimary = new Set([...primaryCityNames].map(normalizeCityKey))

  return {
    type: 'FeatureCollection',
    features: collection.features.map((feature) => {
      const props = feature.properties
      return {
        type: 'Feature',
        id: props.name,
        geometry: {
          type: 'Point',
          coordinates: [feature.geometry.coordinates[0], feature.geometry.coordinates[1]],
        },
        properties: {
          ...props,
          temp_label: isNum(props.temperature) ? formatTemperature(props.temperature, units) : '',
          is_primary: normalizedPrimary.has(normalizeCityKey(props.name)),
        },
      }
    }),
  }
}

/**
 * Merge primary ML station observations with the 120-city real-time Spain mesh
 * (deduplicated by city name, keeping primary station telemetry authoritative)
 * so Barnes interpolation for wind, thermal, humidity, pressure/isobars, clouds
 * and live weather shaders runs at full national resolution.
 */
export function mergeSpainLiveSamples(
  primaryGeoJson: StationFeatureCollection,
  spainLive: SpainLiveCollection | null,
): MergedSpatialSamples {
  const wind: WindStation[] = []
  const temperature: ScalarStation[] = []
  const apparent: ScalarStation[] = []
  const humidity: ScalarStation[] = []
  const pressure: ScalarStation[] = []
  const weather: WeatherStationSample[] = []
  const seen = new Set<string>()

  for (const feature of primaryGeoJson.features) {
    const [lon, lat] = feature.geometry.coordinates
    const props = feature.properties
    seen.add(normalizeCityKey(props.city))

    if (isNum(props.wind_speed) && isNum(props.wind_direction)) {
      wind.push({ lat, lon, speed: props.wind_speed, direction: props.wind_direction })
    }
    if (isNum(props.temperature)) {
      temperature.push({ lat, lon, value: props.temperature })
    }
    const app = props.apparent_temperature ?? props.temperature
    if (isNum(app)) {
      apparent.push({ lat, lon, value: app })
    }
    if (isNum(props.relative_humidity)) {
      humidity.push({ lat, lon, value: props.relative_humidity })
    }
    if (isNum(props.pressure)) {
      pressure.push({ lat, lon, value: props.pressure })
    }
    weather.push({
      lat,
      lon,
      temperature: props.temperature,
      relative_humidity: props.relative_humidity,
      precipitation: props.precipitation,
      cloud_cover: props.cloud_cover,
      weather_code: props.weather_code,
      wind_speed: props.wind_speed,
      wind_direction: props.wind_direction,
      is_day: props.is_day,
    })
  }

  if (spainLive) {
    for (const feature of spainLive.features) {
      const props = feature.properties
      const key = normalizeCityKey(props.name)
      if (seen.has(key)) continue
      seen.add(key)

      const [lon, lat] = feature.geometry.coordinates
      if (isNum(props.wind_speed) && isNum(props.wind_direction)) {
        wind.push({ lat, lon, speed: props.wind_speed, direction: props.wind_direction })
      }
      if (isNum(props.temperature)) {
        temperature.push({ lat, lon, value: props.temperature })
      }
      const app = props.apparent_temperature ?? props.temperature
      if (isNum(app)) {
        apparent.push({ lat, lon, value: app })
      }
      if (isNum(props.humidity)) {
        humidity.push({ lat, lon, value: props.humidity })
      }
      if (isNum(props.pressure)) {
        pressure.push({ lat, lon, value: props.pressure })
      }
      weather.push({
        lat,
        lon,
        temperature: props.temperature,
        relative_humidity: props.humidity,
        precipitation: props.precipitation ?? props.rain,
        cloud_cover: props.cloud_cover,
        weather_code: props.weather_code,
        wind_speed: props.wind_speed,
        wind_direction: props.wind_direction,
        is_day: null,
      })
    }
  }

  return { wind, temperature, apparent, humidity, pressure, weather }
}
