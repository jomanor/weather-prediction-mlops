import { useQuery, type UseQueryOptions, type UseQueryResult } from '@tanstack/react-query'
import { useMemo } from 'react'
import { z } from 'zod'

import { ANALYTICS_BOUNDS, clampDays } from '@/lib/analytics'

import {
  CACHE_RETENTION,
  DEFAULT_STALE_TIME,
  FRESHNESS,
  readWarmSnapshot,
  writeWarmSnapshot,
} from './cache'
import { apiGet, apiGetWithDataAge, type DataAgeResponse } from './client'
import {
  benchmarkSummarySchema,
  citySchema,
  diurnalSchema,
  seriesResponseSchema,
  weatherQualitySchema,
  windRoseSchema,
  type City,
} from './schemas'

const citiesArraySchema = z.array(citySchema)

function sortCitiesEs(cities: City[]): City[] {
  if (!Array.isArray(cities)) return cities
  return [...cities].sort((a, b) => a.name.localeCompare(b.name, 'es', { sensitivity: 'base' }))
}

/**
 * Shared query layer.
 *
 * The contract lives in `client.ts`/`schemas.ts`; this module holds only the
 * cache-key map and the hooks that more than one feature needs. Feature-scoped
 * hooks live in `features/<name>/queries.ts` and build on `useApiQuery`.
 */

export const queryKeys = {
  cities: ['cities'] as const,
  stations: ['stations'] as const,
  mapStations: ['stations', 'map'] as const,
  series: (city: string, hours: number) => ['series', city, hours] as const,
  predictions: (city: string, limit: number) => ['predictions', city, limit] as const,
  benchmark: (city: string, hours: number) => ['benchmark', city, hours] as const,
  benchmarkSummary: ['benchmark', 'summary'] as const,
  models: ['models'] as const,
  quality: (days: number) => ['weather', 'quality', days] as const,
  analyticsWindRose: (city: string, days: number) =>
    ['analytics', 'wind-rose', city, days] as const,
  analyticsDiurnal: (days: number) => ['analytics', 'diurnal', days] as const,
}

interface ApiQueryOptions<T> {
  enabled?: boolean
  refetchInterval?: number
  staleTime?: number
  allowNotFound?: boolean
  retry?: UseQueryOptions<T, Error, T, readonly unknown[]>['retry']
  select?: UseQueryOptions<T, Error, T, readonly unknown[]>['select']
  /** Optional `localStorage` warm snapshot key under `meteoml.snap.v1.*`. */
  snapshotKey?: string
  snapshotMaxAgeMs?: number
}

/** Shared `useQuery` wrapper: typed path, schema validation and sane defaults. */
export function useApiQuery<T>(
  key: readonly unknown[],
  path: string,
  schema: z.ZodType<T, z.ZodTypeDef, unknown>,
  options: ApiQueryOptions<T> = {},
) {
  const { allowNotFound, snapshotKey, snapshotMaxAgeMs, ...rest } = options
  const snapshot = useMemo(
    () => (snapshotKey ? readWarmSnapshot(snapshotKey, schema, snapshotMaxAgeMs) : null),
    // eslint-disable-next-line react-hooks/exhaustive-deps -- hydrate once per snapshot key mount
    [snapshotKey, snapshotMaxAgeMs],
  )
  return useQuery<T, Error, T, readonly unknown[]>({
    queryKey: key,
    queryFn: async ({ signal }) => {
      const data = await apiGet(path, schema, { signal, allowNotFound })
      if (snapshotKey) writeWarmSnapshot(snapshotKey, data, schema)
      return data
    },
    initialData: snapshot?.data,
    initialDataUpdatedAt: snapshot?.updatedAt,
    staleTime: DEFAULT_STALE_TIME,
    gcTime: CACHE_RETENTION,
    ...rest,
  })
}

export interface ApiQueryWithDataAgeResult<T>
  extends Omit<UseQueryResult<DataAgeResponse<T>, Error>, 'data'> {
  data: T | undefined
  /** Server-reported data age at response time; null when the header is absent. */
  dataAgeSeconds: number | null
  /**
   * When that age was read locally — the baseline for ageing it forward.
   * React Query's `dataUpdatedAt`, which resets on *every* successful fetch,
   * including a 304 revalidation that replays a header stored at some earlier
   * 200. So this baseline can be newer than the measurement itself; consumers
   * must combine the pair with the payload age via `max`, never trust it alone.
   */
  ageCapturedAt: number | null
}

/**
 * `useApiQuery` for the surfaces that render freshness: same cache key, path,
 * schema and options, but the result also carries `X-Data-Age-Seconds`.
 *
 * The header is a floor, not the truth: it is cacheable, so a stalled pipeline
 * produces identical payloads, 304 revalidations, a replayed header and a
 * reset `ageCapturedAt`, which together freeze the carried-forward age. Callers
 * feed it to `effectiveAgeSeconds` (via `useFreshness`), which keeps the larger
 * of that value and the payload's own timestamp age.
 */
export function useApiQueryWithDataAge<T>(
  key: readonly unknown[],
  path: string,
  schema: z.ZodType<T, z.ZodTypeDef, unknown>,
  options: Omit<ApiQueryOptions<T>, 'select'> = {},
): ApiQueryWithDataAgeResult<T> {
  const { allowNotFound, snapshotKey, snapshotMaxAgeMs, ...rest } = options
  const snapshot = useMemo(
    () => (snapshotKey ? readWarmSnapshot(snapshotKey, schema, snapshotMaxAgeMs) : null),
    // eslint-disable-next-line react-hooks/exhaustive-deps -- hydrate once per snapshot key mount
    [snapshotKey, snapshotMaxAgeMs],
  )
  const query = useQuery<DataAgeResponse<T>, Error, DataAgeResponse<T>, readonly unknown[]>({
    queryKey: key,
    queryFn: async ({ signal }) => {
      const result = await apiGetWithDataAge(path, schema, { signal, allowNotFound })
      if (snapshotKey) writeWarmSnapshot(snapshotKey, result.data, schema)
      return result
    },
    initialData: snapshot ? { data: snapshot.data, dataAgeSeconds: null } : undefined,
    initialDataUpdatedAt: snapshot?.updatedAt,
    staleTime: DEFAULT_STALE_TIME,
    gcTime: CACHE_RETENTION,
    ...rest,
  })

  const envelope = query.data
  return {
    ...query,
    data: envelope?.data,
    dataAgeSeconds: envelope?.dataAgeSeconds ?? null,
    ageCapturedAt: envelope ? query.dataUpdatedAt : null,
  }
}

/** Station registry; used by the shell search, the overview and the charts. */
export const useCities = () =>
  useApiQuery(queryKeys.cities, '/cities', citiesArraySchema, {
    staleTime: FRESHNESS.registry,
    snapshotKey: 'cities',
    select: sortCitiesEs,
  })

/** National MAE roll-up shared by the overview and the benchmark page. */
export const useBenchmarkSummary = () =>
  useApiQuery(queryKeys.benchmarkSummary, '/benchmark', benchmarkSummarySchema, {
    staleTime: FRESHNESS.pipeline,
  })

/** Per-city data-quality meter; backend caches 300 s, so a 5 min staleTime fits. */
export const useWeatherQuality = (days = 7) =>
  useApiQuery(
    queryKeys.quality(days),
    `/weather/quality?days=${days}`,
    weatherQualitySchema,
    { staleTime: FRESHNESS.quality },
  )

/**
 * Exactly the columns the station surface renders, as accepted by the backend's
 * `FIELDS_QUERY` (it rejects anything outside `WEATHER_FIELDS` with a 422):
 *
 * - hero card: `temperature`, `apparent_temperature`, `humidity`, `pressure`,
 *   `wind_speed`, `wind_direction`, `precipitation`, `cloud_cover`,
 *   `weather_code`, `is_day` (the icon reads the station's own day flag);
 * - chart: `temperature`, `precipitation`, `wind_speed`.
 *
 * The union is the whole contract today, so the projection saves nothing yet —
 * it is pinned so an 11th `weather_data` column cannot start arriving in a
 * payload nobody reads. `latitude`/`longitude`/`city`/`observed_at` are the
 * identity columns and are always projected by the API.
 */
export const STATION_SERIES_FIELDS = [
  'temperature',
  'apparent_temperature',
  'humidity',
  'pressure',
  'wind_speed',
  'wind_direction',
  'precipitation',
  'cloud_cover',
  'weather_code',
  'is_day',
] as const

const stationSeriesPath = (city: string, hours: number) =>
  `/weather/series?cities=${encodeURIComponent(city)}&hours=${hours}` +
  `&fields=${STATION_SERIES_FIELDS.join(',')}`

/**
 * One bulk observation request per station instead of `/weather/current/{city}`
 * + `/weather/history/{city}`: the newest point is the hero observation and the
 * ordered points are the chart series, so the two can never disagree about what
 * was observed.
 *
 * `step_hours` is left at the backend default (1 h = no downsampling), which is
 * what keeps the point count identical to the `/history` call it replaces.
 * Polling follows the old `useCurrentWeather` cadence (5 min): it is the
 * station surface's live window, so it may re-read the same rows between ingest
 * writes.
 */
export const useStationSeries = (city: string, hours = 24) =>
  useApiQuery(queryKeys.series(city, hours), stationSeriesPath(city, hours), seriesResponseSchema, {
    refetchInterval: FRESHNESS.series,
    staleTime: FRESHNESS.series,
    enabled: Boolean(city),
  })

/* Analytics hooks live here (not in a feature) because two surfaces consume
   them: the station's climate dialog and the user-composable dashboard. */
export function useAnalyticsWindRose(
  city: string,
  days: number = ANALYTICS_BOUNDS.windRose.default,
) {
  const bounded = clampDays(days, ANALYTICS_BOUNDS.windRose)
  return useApiQuery(
    queryKeys.analyticsWindRose(city, bounded),
    `/analytics/wind-rose?city=${encodeURIComponent(city)}&days=${bounded}`,
    windRoseSchema,
    { enabled: Boolean(city), staleTime: FRESHNESS.pipeline },
  )
}

export function useAnalyticsDiurnal(days: number = ANALYTICS_BOUNDS.diurnal.default) {
  const bounded = clampDays(days, ANALYTICS_BOUNDS.diurnal)
  return useApiQuery(
    queryKeys.analyticsDiurnal(bounded),
    `/analytics/diurnal?days=${bounded}`,
    diurnalSchema,
    { staleTime: FRESHNESS.pipeline },
  )
}
