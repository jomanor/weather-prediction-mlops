import { renderHook, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { apiGet } from '@/api/client'
import {
  SPAIN_LIVE_SNAPSHOT_KEY,
  fetchSpainLive,
  mergeSpainLiveSamples,
  resetSpainLiveCache,
  spainLiveFeatureCollectionSchema,
  toSpainLiveDisplayGeoJSON,
  useSpainLive,
  type SpainLiveCollection,
} from '@/components/map/spain-live'
import type { StationFeatureCollection } from '@/components/map/station-geojson'

vi.mock('@/api/client', () => ({
  apiGet: vi.fn(),
}))

const mockedApiGet = vi.mocked(apiGet)

const SAMPLE_SPAIN_LIVE: SpainLiveCollection = {
  type: 'FeatureCollection',
  count: 2,
  fetched_at: '2026-12-17T12:00:00Z',
  degraded: false,
  source: 'open-meteo',
  features: [
    {
      type: 'Feature',
      geometry: { type: 'Point', coordinates: [-3.7038, 40.4168] },
      properties: {
        name: 'Madrid',
        province: 'Madrid',
        community: 'Comunidad de Madrid',
        elevation: 667,
        temperature: 10.5,
        apparent_temperature: 9.8,
        humidity: 60,
        rain: 0,
        precipitation: 0,
        weather_code: 3,
        cloud_cover: 70,
        pressure: 1018.2,
        wind_speed: 14,
        wind_direction: 230,
        wind_gusts: 24,
        observed_at: '2026-12-17T12:00:00Z',
      },
    },
    {
      type: 'Feature',
      geometry: { type: 'Point', coordinates: [-6.9707, 38.8794] },
      properties: {
        name: 'Badajoz',
        province: 'Badajoz',
        community: 'Extremadura',
        elevation: 185,
        temperature: 14.2,
        apparent_temperature: 13.7,
        humidity: 54,
        rain: 0.4,
        precipitation: 0.4,
        weather_code: 61,
        cloud_cover: 65,
        pressure: 1019.4,
        wind_speed: 11,
        wind_direction: 250,
        wind_gusts: 19,
        observed_at: '2026-12-17T12:00:00Z',
      },
    },
  ],
}

const PRIMARY_GEOJSON: StationFeatureCollection = {
  type: 'FeatureCollection',
  features: [
    {
      type: 'Feature',
      id: 'Madrid',
      geometry: { type: 'Point', coordinates: [-3.7, 40.42] },
      properties: {
        city: 'Madrid',
        temperature: 11.1,
        apparent_temperature: 10.4,
        relative_humidity: 58,
        wind_speed: 12,
        wind_direction: 220,
        precipitation: 0,
        weather_code: 2,
        weather_icon: 'partly-cloudy',
        is_day: 1,
        observed_at: '2026-12-17T12:00:00Z',
        pressure: 1017.8,
        pressure_delta_3h: -0.4,
        cloud_cover: 50,
        predicted_temperature: 12.2,
        predicted_rain: 0.15,
        temp_lower: 10.5,
        temp_upper: 13.9,
        prediction_delta: 1.1,
        interval_width: 3.4,
        prediction_horizon: 1,
        prediction_stale: false,
        model_name: 'temp_prediction_1h',
        model_version: 'v1',
        model_mae: 0.72,
        aemet_mae: 0.94,
        mae_delta: -0.22,
      },
    },
  ],
}

afterEach(() => {
  resetSpainLiveCache()
  mockedApiGet.mockReset()
})

describe('spain-live schema, caching, and spatial sample merging', () => {
  it('validates the SpainLiveFeatureCollection contract cleanly', () => {
    const parsed = spainLiveFeatureCollectionSchema.parse(SAMPLE_SPAIN_LIVE)
    expect(parsed.count).toBe(2)
    expect(parsed.features[1].properties.province).toBe('Badajoz')
  })

  it('fires zero requests when disabled and caches for 10 minutes with single-flight coalescing', async () => {
    const disabled = renderHook(() => useSpainLive(false))
    expect(disabled.result.current.status).toBe('idle')
    expect(mockedApiGet).not.toHaveBeenCalled()

    mockedApiGet.mockResolvedValue(SAMPLE_SPAIN_LIVE)
    const [first, second] = await Promise.all([fetchSpainLive(), fetchSpainLive()])
    expect(first.count).toBe(2)
    expect(second.count).toBe(2)
    expect(mockedApiGet).toHaveBeenCalledTimes(1)

    /* Subsequent hook mount inside 10-minute TTL reuses cache without hitting API. */
    const enabled = renderHook(() => useSpainLive(true))
    await waitFor(() => expect(enabled.result.current.status).toBe('ready'))
    expect(enabled.result.current.data?.count).toBe(2)
    expect(mockedApiGet).toHaveBeenCalledTimes(1)
  })

  it('formats temperature labels in metric/imperial and flags primary stations to prevent pin stacking', () => {
    const metric = toSpainLiveDisplayGeoJSON(SAMPLE_SPAIN_LIVE, new Set(['Madrid']), 'metric')
    expect(metric.features[0].properties.is_primary).toBe(true)
    expect(metric.features[0].properties.temp_label).toBe('10,5°')
    expect(metric.features[1].properties.is_primary).toBe(false)
    expect(metric.features[1].properties.temp_label).toBe('14,2°')

    const imperial = toSpainLiveDisplayGeoJSON(SAMPLE_SPAIN_LIVE, new Set(), 'imperial')
    expect(imperial.features[0].properties.temp_label).toBe('50,9°')
  })

  it('merges primary ML stations and non-duplicate Spain Live cities for high-resolution Barnes fields', () => {
    const merged = mergeSpainLiveSamples(PRIMARY_GEOJSON, SAMPLE_SPAIN_LIVE)
    /* Madrid comes once (authoritative primary 11.1°C), Badajoz joins (14.2°C). */
    expect(merged.temperature).toHaveLength(2)
    expect(merged.temperature[0].value).toBe(11.1)
    expect(merged.temperature[1].value).toBe(14.2)
    expect(merged.pressure).toHaveLength(2)
    expect(merged.wind).toHaveLength(2)
    expect(merged.humidity).toHaveLength(2)
    expect(merged.weather).toHaveLength(2)
  })

  it('does NOT cache empty degraded responses so subsequent fetches retry immediately', async () => {
    const emptyDegraded: SpainLiveCollection = {
      type: 'FeatureCollection',
      count: 0,
      fetched_at: '2026-12-17T12:00:00Z',
      degraded: true,
      source: 'unavailable',
      features: [],
    }
    mockedApiGet.mockResolvedValueOnce(emptyDegraded).mockResolvedValueOnce(SAMPLE_SPAIN_LIVE)

    const first = await fetchSpainLive()
    expect(first.degraded).toBe(true)
    expect(first.features).toHaveLength(0)

    /* Must not be stuck behind 10-min TTL: next call hits the API and caches recovered data. */
    const second = await fetchSpainLive()
    expect(second.degraded).toBe(false)
    expect(second.count).toBe(2)
    expect(mockedApiGet).toHaveBeenCalledTimes(2)

    /* Recovered non-degraded response IS cached. */
    const third = await fetchSpainLive()
    expect(third.count).toBe(2)
    expect(mockedApiGet).toHaveBeenCalledTimes(2)
  })

  it('retries transient cold-start 502/504 errors up to 2 times and fails fast on 404', async () => {
    const err502 = Object.assign(new Error('502'), { status: 502 })
    const err504 = Object.assign(new Error('504'), { status: 504 })
    mockedApiGet
      .mockRejectedValueOnce(err502)
      .mockRejectedValueOnce(err504)
      .mockResolvedValueOnce(SAMPLE_SPAIN_LIVE)

    const result = await fetchSpainLive(Date.now(), { retryDelaysMs: [0, 0] })
    expect(result.count).toBe(2)
    expect(mockedApiGet).toHaveBeenCalledTimes(3)

    resetSpainLiveCache()
    mockedApiGet.mockReset()
    const err404 = Object.assign(new Error('404'), { status: 404 })
    mockedApiGet.mockRejectedValueOnce(err404)
    await expect(fetchSpainLive(Date.now(), { retryDelaysMs: [0, 0] })).rejects.toThrow('404')
    expect(mockedApiGet).toHaveBeenCalledTimes(1)
  })

  it('hydrates immediately from localStorage warm snapshot during cold starts and keeps data on background failure', async () => {
    localStorage.setItem(
      SPAIN_LIVE_SNAPSHOT_KEY,
      JSON.stringify({ savedAtMs: Date.now() - 60_000, data: SAMPLE_SPAIN_LIVE }),
    )
    const err502 = Object.assign(new Error('502'), { status: 502, isTransient: false })
    mockedApiGet.mockRejectedValue(err502)

    const { result } = renderHook(() => useSpainLive(true))
    /* Instant synchronous first paint from warm snapshot (0 waiting for Render!). */
    expect(result.current.status).toBe('ready')
    expect(result.current.data?.count).toBe(2)

    /* Background refresh failure keeps warm snapshot visible cleanly. */
    await waitFor(() => expect(mockedApiGet).toHaveBeenCalledTimes(1))
    expect(result.current.status).toBe('ready')
    expect(result.current.data?.count).toBe(2)
    expect(result.current.error).toBeNull()
  })
})
