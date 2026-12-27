import { describe, expect, it } from 'vitest'

import {
  benchmarkSchema,
  citySchema,
  currentWeatherSchema,
  ModelInfoSchema,
  modelsResponseSchema,
  predictionSchema,
  registryModelSchema,
  seriesResponseSchema,
  stationCollectionSchema,
  StationFeaturePropertiesSchema,
  stationsResponseSchema,
  weatherQualitySchema,
} from '@/api/schemas'

describe('citySchema', () => {
  it('parses a registry entry from a backend that predates the country key', () => {
    /* A cached client bundle can outlive the API it talks to; the field is
       additive, so its absence must not blank the whole network. */
    const city = citySchema.parse({ name: 'Madrid', latitude: 40.4, longitude: -3.7 })
    expect(city.name).toBe('Madrid')
    expect(city.country).toBeUndefined()
  })

  it('still rejects a malformed country code', () => {
    const parsed = citySchema.safeParse({
      name: 'Madrid',
      country: 'Spain',
      latitude: 40.4,
      longitude: -3.7,
    })
    expect(parsed.success).toBe(false)
  })
})

describe('currentWeatherSchema', () => {
  it('accepts a full contract payload', () => {
    const parsed = currentWeatherSchema.parse({
      city: 'Madrid',
      latitude: 40.4168,
      longitude: -3.7038,
      temperature: 24.3,
      apparent_temperature: 24.8,
      humidity: 61,
      pressure: 1014.2,
      wind_speed: 14.2,
      wind_direction: 210,
      precipitation: 0,
      cloud_cover: 15,
      weather_code: 0,
      is_day: 1,
      observed_at: '2026-09-23T14:00:00Z',
    })
    expect(parsed.city).toBe('Madrid')
    expect(parsed.temperature).toBe(24.3)
  })

  it('coerces missing nullable fields to null instead of undefined', () => {
    const parsed = currentWeatherSchema.parse({
      city: 'Vigo',
      observed_at: '2026-09-23T14:00:00Z',
    })
    expect(parsed.temperature).toBeNull()
    expect(parsed.wind_speed).toBeNull()
    expect(parsed.weather_code).toBeNull()
    /* Payloads served before `is_day` shipped omit the key entirely. */
    expect(parsed.is_day).toBeNull()
  })

  it('accepts the is_day day/night flag and rejects anything else', () => {
    const payload = {
      city: 'Madrid',
      weather_code: 0,
      observed_at: '2026-09-23T14:00:00Z',
    }
    expect(currentWeatherSchema.parse({ ...payload, is_day: 1 }).is_day).toBe(1)
    expect(currentWeatherSchema.parse({ ...payload, is_day: 0 }).is_day).toBe(0)
    expect(currentWeatherSchema.parse({ ...payload, is_day: null }).is_day).toBeNull()
    /* Not a 0/1: unknown, never trusted as daytime. */
    expect(currentWeatherSchema.parse({ ...payload, is_day: 2 }).is_day).toBeNull()
    /* A non-numeric flag fails the parse rather than silently rendering day. */
    expect(currentWeatherSchema.safeParse({ ...payload, is_day: '1' }).success).toBe(false)
  })

  it('rejects a non-numeric temperature', () => {
    const result = currentWeatherSchema.safeParse({
      city: 'Vigo',
      temperature: 'warm',
      observed_at: '2026-09-23T14:00:00Z',
    })
    expect(result.success).toBe(false)
  })
})

describe('benchmarkSchema', () => {
  it('parses the AEMET-unavailable shape with null series values', () => {
    const parsed = benchmarkSchema.parse({
      city: 'Madrid',
      hours: 24,
      generated_at: '2026-09-23T14:00:00Z',
      aemet: { available: false, error: 'AEMET_API_KEY no configurada', issued_at: null },
      series: [
        {
          timestamp: '2026-09-23T14:00:00Z',
          observed: 24.1,
          model: 23.6,
          aemet: null,
          residual_model: -0.5,
          residual_aemet: null,
        },
      ],
      metrics: {
        model: { mae: 1.12, rmse: 1.44, bias: -0.08, n: 24 },
        aemet: { mae: null, rmse: null, bias: null, n: 0 },
      },
    })
    expect(parsed.aemet.available).toBe(false)
    expect(parsed.series[0].aemet).toBeNull()
    expect(parsed.metrics.aemet.mae).toBeNull()
  })
})

describe('seriesResponseSchema', () => {
  const point = (observedAt: string, temperature = 20) => ({
    city: 'Madrid',
    latitude: 40.4168,
    longitude: -3.7038,
    temperature,
    apparent_temperature: temperature - 0.5,
    humidity: 61,
    pressure: 1014.2,
    wind_speed: 14.2,
    wind_direction: 210,
    precipitation: 0,
    cloud_cover: 15,
    weather_code: 0,
    is_day: 1,
    observed_at: observedAt,
  })

  it('parses one city series, points reused verbatim from the point schema', () => {
    const parsed = seriesResponseSchema.parse({
      hours: 48,
      count: 1,
      cities: [
        {
          city: 'Madrid',
          count: 2,
          latest_timestamp: '2026-09-25T11:00:00Z',
          points: [point('2026-09-25T10:00:00Z'), point('2026-09-25T11:00:00Z', 22.5)],
        },
      ],
    })
    expect(parsed.hours).toBe(48)
    expect(parsed.cities[0].latest_timestamp).toBe('2026-09-25T11:00:00Z')
    /* Same columns `/current` serves, so the hero can render a series point. */
    expect(parsed.cities[0].points[1].temperature).toBe(22.5)
    expect(parsed.cities[0].points[1].apparent_temperature).toBe(22)
  })

  it('keeps the served ordering: oldest first, newest last', () => {
    const parsed = seriesResponseSchema.parse({
      hours: 24,
      count: 1,
      cities: [
        {
          city: 'Madrid',
          count: 3,
          latest_timestamp: '2026-09-25T12:00:00Z',
          points: [
            point('2026-09-25T10:00:00Z'),
            point('2026-09-25T11:00:00Z'),
            point('2026-09-25T12:00:00Z'),
          ],
        },
      ],
    })
    expect(parsed.cities[0].points.map((entry) => entry.observed_at)).toEqual([
      '2026-09-25T10:00:00Z',
      '2026-09-25T11:00:00Z',
      '2026-09-25T12:00:00Z',
    ])
  })

  it('parses a requested city with no rows in the window', () => {
    /* No per-city 404: the city is echoed with an empty, null-latest series. */
    const parsed = seriesResponseSchema.parse({
      hours: 24,
      count: 1,
      cities: [{ city: 'Vigo', count: 0, latest_timestamp: null, points: [] }],
    })
    expect(parsed.cities[0].latest_timestamp).toBeNull()
    expect(parsed.cities[0].points).toEqual([])
  })

  it('tolerates a payload that omits latest_timestamp entirely', () => {
    const parsed = seriesResponseSchema.parse({
      hours: 24,
      count: 1,
      cities: [{ city: 'Vigo', count: 0, points: [] }],
    })
    expect(parsed.cities[0].latest_timestamp).toBeNull()
  })

  it('parses extra cities without dropping or reordering them', () => {
    /* The station page asks for one city; a bulk caller may ask for more, and a
       future shared cache would see them all. The page picks its own city. */
    const parsed = seriesResponseSchema.parse({
      hours: 24,
      count: 2,
      cities: [
        { city: 'Madrid', count: 1, latest_timestamp: '2026-09-25T10:00:00Z', points: [point('2026-09-25T10:00:00Z')] },
        { city: 'Sevilla', count: 0, latest_timestamp: null, points: [] },
      ],
    })
    expect(parsed.cities.map((entry) => entry.city)).toEqual(['Madrid', 'Sevilla'])
  })

  it('keeps duplicate timestamps as served instead of inventing a dedupe', () => {
    /* `find_many_in_range` does not dedupe, so the schema must not either: the
       chart merges rows by timestamp, and a silent drop here would hide an
       upstream duplicate from the surface that could report it. */
    const parsed = seriesResponseSchema.parse({
      hours: 24,
      count: 1,
      cities: [
        {
          city: 'Madrid',
          count: 2,
          latest_timestamp: '2026-09-25T10:00:00Z',
          points: [point('2026-09-25T10:00:00Z', 20), point('2026-09-25T10:00:00Z', 21)],
        },
      ],
    })
    expect(parsed.cities[0].points).toHaveLength(2)
    expect(parsed.cities[0].points.map((entry) => entry.temperature)).toEqual([20, 21])
  })

  it('rejects a payload whose series has no timestamp', () => {
    const { observed_at: _dropped, ...noTimestamp } = point('2026-09-25T10:00:00Z')
    const result = seriesResponseSchema.safeParse({
      hours: 24,
      count: 1,
      cities: [{ city: 'Madrid', count: 1, latest_timestamp: null, points: [noTimestamp] }],
    })
    expect(result.success).toBe(false)
  })
})

describe('stationsResponseSchema', () => {
  it('parses an empty network', () => {
    expect(stationsResponseSchema.parse({ count: 0, stations: [] }).stations).toEqual([])
  })
})

describe('modelsResponseSchema', () => {
  it('tolerates a registry entry without metrics', () => {
    const parsed = modelsResponseSchema.parse({
      count: 1,
      models: [
        {
          name: 'temp_prediction_1h_GradientBoostedTrees',
          version: '20260923_020000',
          target: 'temperature',
          horizon_hours: 1,
          created_at: null,
        },
      ],
    })
    expect(parsed.models[0].metrics).toEqual({})
    expect(parsed.models[0].stage).toBe('none')
  })

  it('tolerates explicit null metrics and stage from the registry', () => {
    const parsed = modelsResponseSchema.parse({
      count: 1,
      models: [
        {
          name: 'rain_prediction_1h_GradientBoostedTrees',
          version: '20260925_183924',
          target: 'rain',
          horizon_hours: 1,
          created_at: '2026-09-25T18:39:24.858000Z',
          metrics: null,
          stage: null,
        },
      ],
    })
    expect(parsed.models[0].metrics).toEqual({})
    expect(parsed.models[0].stage).toBe('none')
  })

  it('accepts the nullable version, target and horizon the API declares', () => {
    /* `ModelInfo` types all three as nullable; rejecting them here would be a
       payload the API can send and the client cannot read. */
    const parsed = modelsResponseSchema.parse({
      count: 1,
      models: [
        {
          name: 'unknown_artifact',
          version: null,
          target: null,
          horizon_hours: null,
        },
      ],
    })
    expect(parsed.models[0].version).toBe('')
    expect(parsed.models[0].target).toBe('')
    expect(parsed.models[0].horizon_hours).toBe(0)
  })
})

describe('weatherQualitySchema (Contract 1)', () => {
  it('parses the frozen contract payload', () => {
    const parsed = weatherQualitySchema.parse({
      generated_at: '2026-09-25T12:00:00Z',
      days: 7,
      cities: [
        {
          city: 'Madrid',
          expected_hours: 168,
          observed_hours: 165,
          completeness: 0.982,
          max_gap_hours: 3,
          null_rate: 0.012,
          last_observed_at: '2026-09-25T11:00:00Z',
          age_hours: 1,
          status: 'ok',
        },
      ],
    })
    expect(parsed.cities[0].status).toBe('ok')
    expect(parsed.cities[0].completeness).toBeCloseTo(0.982)
  })

  it('rejects an unknown status', () => {
    const result = weatherQualitySchema.safeParse({
      generated_at: '2026-09-25T12:00:00Z',
      days: 7,
      cities: [{ city: 'X', expected_hours: 1, observed_hours: 1, completeness: 1, status: 'meh' }],
    })
    expect(result.success).toBe(false)
  })

  it('coerces nullable per-city fields to null', () => {
    const parsed = weatherQualitySchema.parse({
      generated_at: '2026-09-25T12:00:00Z',
      days: 7,
      cities: [{ city: 'X', expected_hours: 1, observed_hours: 0, completeness: 0, status: 'bad' }],
    })
    expect(parsed.cities[0].max_gap_hours).toBeNull()
    expect(parsed.cities[0].last_observed_at).toBeNull()
  })
})

describe('stationCollectionSchema (GET /map/stations)', () => {
  it('parses a GeoJSON FeatureCollection', () => {
    const parsed = stationCollectionSchema.parse({
      type: 'FeatureCollection',
      features: [
        {
          type: 'Feature',
          geometry: { type: 'Point', coordinates: [-3.7038, 40.4168] },
          properties: {
            city: 'Madrid',
            temperature: 24.3,
            apparent_temperature: 24.8,
            relative_humidity: 61,
            wind_speed: 14.2,
            wind_direction: 210,
            precipitation: 0,
            weather_code: 0,
            is_day: 1,
            observed_at: '2026-09-25T11:00:00Z',
          },
        },
      ],
    })
    expect(parsed.features[0].properties.city).toBe('Madrid')
    expect(parsed.features[0].geometry.coordinates).toEqual([-3.7038, 40.4168])
  })

  it('coerces missing observation values to null', () => {
    const parsed = stationCollectionSchema.parse({
      type: 'FeatureCollection',
      features: [
        {
          type: 'Feature',
          geometry: { type: 'Point', coordinates: [0, 0] },
          properties: { city: 'X', observed_at: '2026-09-25T11:00:00Z' },
        },
      ],
    })
    expect(parsed.features[0].properties.temperature).toBeNull()
    expect(parsed.features[0].properties.weather_code).toBeNull()
    expect(parsed.features[0].properties.is_day).toBeNull()
  })

  it('parses the per-station is_day flag on map features', () => {
    const feature = (is_day: unknown) => ({
      type: 'FeatureCollection' as const,
      features: [
        {
          type: 'Feature' as const,
          geometry: { type: 'Point' as const, coordinates: [0, 0] },
          properties: { city: 'X', weather_code: 0, is_day, observed_at: '2026-09-25T11:00:00Z' },
        },
      ],
    })
    expect(stationCollectionSchema.parse(feature(0)).features[0].properties.is_day).toBe(0)
    expect(stationCollectionSchema.parse(feature(1)).features[0].properties.is_day).toBe(1)
    expect(stationCollectionSchema.parse(feature(undefined)).features[0].properties.is_day).toBeNull()
  })

  it('parses additive synoptic and ML forecast properties while keeping legacy payloads valid', () => {
    const legacy = StationFeaturePropertiesSchema.parse({
      city: 'Madrid',
      observed_at: '2026-09-25T11:00:00Z',
    })
    expect(legacy.pressure).toBeUndefined()
    expect(legacy.cloud_cover).toBeUndefined()
    expect(legacy.predicted_temperature).toBeUndefined()
    expect(legacy.predicted_rain).toBeUndefined()
    expect(legacy.temp_lower).toBeUndefined()
    expect(legacy.temp_upper).toBeUndefined()
    expect(legacy.prediction_delta).toBeUndefined()
    expect(legacy.prediction_horizon).toBeUndefined()
    expect(legacy.prediction_stale).toBeUndefined()
    expect(legacy.model_name).toBeUndefined()
    expect(legacy.model_version).toBeUndefined()

    const enriched = StationFeaturePropertiesSchema.parse({
      city: 'Madrid',
      temperature: 21.4,
      observed_at: '2026-09-25T11:00:00Z',
      pressure: 1016.2,
      cloud_cover: 35,
      predicted_temperature: 22.1,
      predicted_rain: 0.12,
      temp_lower: 20.6,
      temp_upper: 23.6,
      prediction_delta: 0.7,
      prediction_horizon: 3,
      prediction_stale: false,
      model_name: 'temp_prediction_3h_ElasticNet',
      model_version: '20261216_023500',
    })
    expect(enriched.pressure).toBe(1016.2)
    expect(enriched.cloud_cover).toBe(35)
    expect(enriched.predicted_temperature).toBe(22.1)
    expect(enriched.predicted_rain).toBe(0.12)
    expect(enriched.temp_lower).toBe(20.6)
    expect(enriched.temp_upper).toBe(23.6)
    expect(enriched.prediction_delta).toBe(0.7)
    expect(enriched.prediction_horizon).toBe(3)
    expect(enriched.prediction_stale).toBe(false)
    expect(enriched.model_name).toBe('temp_prediction_3h_ElasticNet')
    expect(enriched.model_version).toBe('20261216_023500')
  })
})

describe('prediction intervals (Contract 2)', () => {
  it('defaults legacy prediction fields to null', () => {
    const parsed = predictionSchema.parse({
      city: 'Madrid',
      source_timestamp: '2026-09-25T11:00:00Z',
      prediction_timestamp: '2026-09-25T12:00:00Z',
    })
    expect(parsed.temp_lower).toBeNull()
    expect(parsed.temp_upper).toBeNull()
    expect(parsed.interval_level).toBeNull()
  })

  it('keeps interval values when present', () => {
    const parsed = predictionSchema.parse({
      city: 'Madrid',
      source_timestamp: '2026-09-25T11:00:00Z',
      prediction_timestamp: '2026-09-25T12:00:00Z',
      predicted_temperature: 22,
      temp_lower: 20.1,
      temp_upper: 24.1,
      interval_level: 0.8,
    })
    expect(parsed.temp_lower).toBeCloseTo(20.1)
    expect(parsed.interval_level).toBe(0.8)
  })
})

describe('registry honest metrics (Contract 3)', () => {
  it('parses the additive metric blocks', () => {
    const parsed = registryModelSchema.parse({
      name: 'temp_prediction_1h_GradientBoostedTrees',
      version: '20260925_020000',
      target: 'temperature',
      horizon_hours: 1,
      created_at: '2026-09-25T02:00:00Z',
      metrics: {
        rmse: 1.44,
        persistence_rmse: 3.05,
        climatology_rmse: 3.41,
        skill_score: 0.53,
        coverage: 0.79,
      },
      split: { kind: 'temporal', test_start: '2026-09-01T00:00:00Z' },
      interval: { level: 0.8, lower_offset: -1.9, upper_offset: 2.1 },
      commit: 'abc1234def',
      stage: 'production',
    })
    expect(parsed.metrics.skill_score).toBeCloseTo(0.53)
    expect(parsed.metrics.coverage).toBeCloseTo(0.79)
    expect(parsed.split?.kind).toBe('temporal')
    expect(parsed.interval?.level).toBe(0.8)
    expect(parsed.commit).toBe('abc1234def')
  })

  it('defaults the new blocks to null on a legacy row', () => {
    const parsed = registryModelSchema.parse({
      name: 'temp_prediction_1h_GradientBoostedTrees',
      version: '20260923_020000',
      target: 'temperature',
      horizon_hours: 1,
    })
    expect(parsed.split).toBeNull()
    expect(parsed.interval).toBeNull()
    expect(parsed.commit).toBeNull()
    expect(parsed.metrics.skill_score).toBeUndefined()
  })
})

describe('registry diagnostics (Contract 3, WS-D1)', () => {
  it('parses the frozen slice + drift shapes', () => {
    const parsed = registryModelSchema.parse({
      name: 'temp_prediction_1h_GradientBoostedTrees',
      version: '20260925_020000',
      target: 'temperature',
      horizon_hours: 1,
      diagnostics: {
        by_city: [{ label: 'Madrid', n: 24, rmse: 1.2, mae: 1.0, bias: -0.1, brier: null }],
        by_hour_of_day: [{ label: '0', n: 10, rmse: 1.3, mae: 1.1, bias: 0, brier: null }],
        by_rain_bucket: [
          { label: 'dry', n: 40, rmse: null, mae: null, bias: null, brier: 0.08 },
          { label: 'heavy', n: 0, rmse: null, mae: null, bias: null, brier: null },
        ],
        drift_psi: { temperature: 0.08, humidity: 0.31, pressure: null },
      },
    })
    expect(parsed.diagnostics.by_city[0].label).toBe('Madrid')
    expect(parsed.diagnostics.by_rain_bucket[1].n).toBe(0)
    expect(parsed.diagnostics.drift_psi.humidity).toBe(0.31)
    expect(parsed.diagnostics.drift_psi.pressure).toBeNull()
  })

  it('tolerates a legacy row with diagnostics absent or explicitly null', () => {
    const base = {
      name: 'temp_prediction_1h_GradientBoostedTrees',
      version: '20260923_020000',
      target: 'temperature',
      horizon_hours: 1,
    }
    for (const diagnostics of [undefined, null]) {
      const parsed = registryModelSchema.parse({ ...base, diagnostics })
      expect(parsed.diagnostics).toEqual({
        by_city: [],
        by_hour_of_day: [],
        by_rain_bucket: [],
        drift_psi: {},
      })
    }
  })

  it('defaults missing buckets, slice counts and nullable metrics', () => {
    const parsed = registryModelSchema.parse({
      name: 'rain_prediction_6h_GradientBoostedTrees',
      version: '20260925_020000',
      target: 'rain',
      horizon_hours: 6,
      diagnostics: {
        drift_psi: { temperature: 0.12 },
        by_city: [{ label: 'Vigo' }],
      },
    })
    expect(parsed.diagnostics.by_hour_of_day).toEqual([])
    expect(parsed.diagnostics.by_rain_bucket).toEqual([])
    expect(parsed.diagnostics.by_city[0]).toEqual({
      label: 'Vigo',
      n: 0,
      rmse: null,
      mae: null,
      bias: null,
      brier: null,
    })
    expect(parsed.diagnostics.drift_psi).toEqual({ temperature: 0.12 })
  })
})

describe('enriched ModelInfoSchema additive fields', () => {
  it('parses model-card metadata when present and defaults to null on legacy rows', () => {
    const legacy = ModelInfoSchema.parse({
      name: 'temp_prediction_1h_ElasticNet',
      version: '20261216_023500',
      target: 'temperature',
      horizon_hours: 1,
    })
    expect(legacy.model_type).toBeUndefined()
    expect(legacy.artifact_format).toBeUndefined()
    expect(legacy.feature_importance).toBeUndefined()
    expect(legacy.params).toBeUndefined()
    expect(legacy.data_snapshot).toBeUndefined()
    expect(legacy.lineage).toBeUndefined()
    expect(legacy.promotion).toBeUndefined()
    expect(legacy.calibration).toBeUndefined()
    expect(legacy.metrics.n_test).toBeUndefined()

    const enriched = ModelInfoSchema.parse({
      name: 'temp_prediction_1h_ElasticNet',
      version: '20261216_023500',
      target: 'temperature',
      horizon_hours: 1,
      model_type: 'ElasticNet',
      artifact_format: 'joblib-v1',
      metrics: { rmse: 0.94, n_test: 4820 },
      feature_importance: { temperature_lag_1h: 0.62, pressure_msl: 0.14 },
      params: { alpha: 0.1, l1_ratio: 0.2 },
      data_snapshot: {
        rows: 65800,
        from_ts: '2026-06-15T00:00:00Z',
        to_ts: '2026-12-15T00:00:00Z',
        cities: ['Madrid', 'Bilbao'],
        feature_count: 48,
      },
      lineage: {
        git_sha: '86db426',
        feature_schema_hash: 'f1a2b3c4',
        artifact_sha256: 'deadbeef',
        artifact_bytes: 245760,
      },
      promotion: {
        promoted_at: '2026-12-16T03:00:00Z',
        promoted_by: 'github-actions',
        superseded_at: null,
        superseded_via: null,
      },
      calibration: {
        method: 'split-conformal',
        level: 0.8,
        coverage: 0.81,
        avg_width: 2.4,
      },
    })
    expect(enriched.model_type).toBe('ElasticNet')
    expect(enriched.artifact_format).toBe('joblib-v1')
    expect(enriched.metrics.n_test).toBe(4820)
    expect(enriched.feature_importance).toEqual({ temperature_lag_1h: 0.62, pressure_msl: 0.14 })
    expect(enriched.params).toEqual({ alpha: 0.1, l1_ratio: 0.2 })
    expect(enriched.data_snapshot?.rows).toBe(65800)
    expect(enriched.lineage?.artifact_sha256).toBe('deadbeef')
    expect(enriched.promotion?.promoted_by).toBe('github-actions')
    expect(enriched.calibration?.coverage).toBe(0.81)
  })
})
