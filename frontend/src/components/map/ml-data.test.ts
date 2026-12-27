import { renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { StationCollection } from '@/api/schemas'
import {
  humanizeModelName,
  resetMapMlCaches,
  useMapMlData,
} from '@/components/map/ml-data'

const BASE_COLLECTION: StationCollection = {
  type: 'FeatureCollection',
  features: [
    {
      type: 'Feature',
      geometry: { type: 'Point', coordinates: [-3.7, 40.4] },
      properties: {
        city: 'Madrid',
        temperature: 22.0,
        apparent_temperature: null,
        relative_humidity: 50,
        wind_speed: 10,
        wind_direction: 180,
        precipitation: 0,
        weather_code: 0,
        is_day: 1,
        observed_at: '2026-12-13T12:00:00Z',
      },
    },
  ],
}

beforeEach(() => resetMapMlCaches())
afterEach(() => {
  resetMapMlCaches()
  vi.unstubAllGlobals()
})

describe('humanizeModelName', () => {
  it('maps real serving algorithm names without hardcoding GBT', () => {
    expect(humanizeModelName('temp_prediction_1h_ElasticNet')).toBe('ElasticNet')
    expect(humanizeModelName('temp_prediction_6h_RandomForest')).toBe('RandomForest')
    expect(humanizeModelName('temp_prediction_1h_GradientBoostedTrees')).toBe('HistGBT')
    expect(humanizeModelName(null)).toBe('Modelo ML')
  })
})

describe('useMapMlData', () => {
  it('uses inline enriched station properties with zero extra network calls', () => {
    const fetchMock = vi.fn()
    vi.stubGlobal('fetch', fetchMock)

    const enriched = structuredClone(BASE_COLLECTION) as unknown as StationCollection
    Object.assign(enriched.features[0].properties, {
      pressure: 1018.4,
      predicted_temperature: 23.2,
      temp_lower: 21.6,
      temp_upper: 24.8,
      prediction_delta: 1.2,
      prediction_horizon: 1,
      prediction_stale: false,
      model_name: 'temp_prediction_1h_ElasticNet',
    })

    const { result } = renderHook(() =>
      useMapMlData({
        collection: enriched,
        horizon: 1,
        fetchPredictions: true,
        fetchBenchmark: false,
        fetchPressure: true,
      }),
    )

    expect(fetchMock).not.toHaveBeenCalled()
    expect(result.current.status).toBe('ready')
    expect(result.current.activeModelLabel).toBe('ElasticNet')
    expect(result.current.enrichment.get('Madrid')?.pressure).toBe(1018.4)
    expect(result.current.enrichment.get('Madrid')?.prediction_delta).toBe(1.2)
  })

  it('falls back to /predictions/latest?horizon=H when properties are not inline', async () => {
    const fetchMock = vi.fn(async () => ({
      ok: true,
      status: 200,
      json: async () => ({
        count: 1,
        generated_at: '2026-12-13T12:00:00Z',
        predictions: [
          {
            city: 'Madrid',
            source_timestamp: '2026-12-13T12:00:00Z',
            prediction_timestamp: '2026-12-13T18:00:00Z',
            horizon_hours: 6,
            predicted_temperature: 19.5,
            predicted_rain: 0.1,
            observed_temperature: 22.0,
            temp_lower: 17.5,
            temp_upper: 21.5,
            interval_level: 0.8,
            temp_model_name: 'temp_prediction_6h_RandomForest',
            temp_model_version: 'v4',
            rain_model_name: null,
            rain_model_version: null,
            source_age_hours: 1.0,
            stale: false,
          },
        ],
      }),
    }))
    vi.stubGlobal('fetch', fetchMock)

    const { result } = renderHook(() =>
      useMapMlData({
        collection: BASE_COLLECTION,
        horizon: 6,
        fetchPredictions: true,
        fetchBenchmark: false,
        fetchPressure: false,
      }),
    )

    await waitFor(() => expect(result.current.status).toBe('ready'))
    expect(fetchMock).toHaveBeenCalledWith(
      '/api/v1/predictions/latest?horizon=6',
      expect.any(Object),
    )
    expect(result.current.activeModelLabel).toBe('RandomForest')
    expect(result.current.enrichment.get('Madrid')?.predicted_temperature).toBe(19.5)
    expect(result.current.enrichment.get('Madrid')?.prediction_delta).toBe(-2.5)
  })

  it('fetches horizon-scoped /benchmark?horizon=H when MAE mode is enabled', async () => {
    const fetchMock = vi.fn(async () => ({
      ok: true,
      status: 200,
      json: async () => ({
        generated_at: '2026-12-13T12:00:00Z',
        aemet_configured: true,
        cities: [
          {
            city: 'Madrid',
            n: 24,
            model: { mae: 1.1, rmse: 1.4, bias: -0.1, n: 24 },
            aemet: { mae: 1.5, rmse: 1.9, bias: 0.2, n: 24 },
          },
        ],
      }),
    }))
    vi.stubGlobal('fetch', fetchMock)

    const enriched = structuredClone(BASE_COLLECTION) as unknown as StationCollection
    Object.assign(enriched.features[0].properties, {
      predicted_temperature: 23.0,
      prediction_horizon: 6,
      model_name: 'temp_prediction_6h_RandomForest',
    })

    const { result } = renderHook(() =>
      useMapMlData({
        collection: enriched,
        horizon: 6,
        fetchPredictions: true,
        fetchBenchmark: true,
        fetchPressure: false,
      }),
    )

    await waitFor(() => expect(result.current.benchmarkCount).toBe(1))
    expect(fetchMock).toHaveBeenCalledWith('/api/v1/benchmark?horizon=6', expect.any(Object))
    expect(result.current.enrichment.get('Madrid')?.model_mae).toBe(1.1)
    expect(result.current.enrichment.get('Madrid')?.aemet_mae).toBe(1.5)
  })

  it('chunks /weather/series?hours=6&fields=pressure into <=15 city calls for 3h barometric tendency', async () => {
    const fetchMock = vi.fn(async () => ({
      ok: true,
      status: 200,
      json: async () => ({
        hours: 6,
        count: 1,
        cities: [
          {
            city: 'Madrid',
            count: 2,
            latest_timestamp: '2026-12-13T12:00:00Z',
            points: [
              {
                city: 'Madrid',
                latitude: 40.4,
                longitude: -3.7,
                temperature: 18,
                apparent_temperature: 17,
                humidity: 60,
                pressure: 1018.5,
                wind_speed: 10,
                wind_direction: 180,
                precipitation: 0,
                cloud_cover: 30,
                weather_code: 1,
                is_day: 1,
                observed_at: '2026-12-13T09:00:00Z',
              },
              {
                city: 'Madrid',
                latitude: 40.4,
                longitude: -3.7,
                temperature: 22,
                apparent_temperature: 21,
                humidity: 50,
                pressure: 1016.0,
                wind_speed: 12,
                wind_direction: 190,
                precipitation: 0,
                cloud_cover: 50,
                weather_code: 2,
                is_day: 1,
                observed_at: '2026-12-13T12:00:00Z',
              },
            ],
          },
        ],
      }),
    }))
    vi.stubGlobal('fetch', fetchMock)

    const { result } = renderHook(() =>
      useMapMlData({
        collection: BASE_COLLECTION,
        horizon: 1,
        fetchPredictions: false,
        fetchBenchmark: false,
        fetchPressure: false,
        fetchBarometric: true,
      }),
    )

    await waitFor(() =>
      expect(result.current.enrichment.get('Madrid')?.pressure_delta_3h).toBeCloseTo(-2.5, 4),
    )
    expect(fetchMock).toHaveBeenCalledWith(
      '/api/v1/weather/series?cities=Madrid&hours=6&fields=pressure',
      expect.any(Object),
    )
  })
})
