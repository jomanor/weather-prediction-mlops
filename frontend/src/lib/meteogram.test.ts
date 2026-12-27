import { describe, expect, it } from 'vitest'

import type { Prediction, WeatherPoint } from '@/api/schemas'
import {
  beaufortBandIndex,
  buildEnhancedWindRose,
  buildMeteogramData,
  buildWindRoseFromPoints,
} from '@/lib/meteogram'

function obs(
  hoursOffset: number,
  overrides: Partial<WeatherPoint> = {},
): WeatherPoint {
  const base = Date.UTC(2026, 5, 10, 10, 0, 0)
  return {
    city: 'Madrid',
    latitude: 40.42,
    longitude: -3.7,
    temperature: 20,
    apparent_temperature: 19.5,
    humidity: 50,
    pressure: 1015,
    wind_speed: 18,
    wind_direction: 0,
    precipitation: 0,
    cloud_cover: 30,
    weather_code: 1,
    is_day: 1,
    observed_at: new Date(base + hoursOffset * 3_600_000).toISOString(),
    ...overrides,
  }
}

describe('enhanced wind rose & Beaufort bands', () => {
  it('classifies all 5 Beaufort speed bands cleanly', () => {
    expect(beaufortBandIndex(2)).toBe(0)
    expect(beaufortBandIndex(8)).toBe(1)
    expect(beaufortBandIndex(22)).toBe(2)
    expect(beaufortBandIndex(40)).toBe(3)
    expect(beaufortBandIndex(62)).toBe(4)
  })

  it('separates calms into the center donut and computes resultant vector & steadiness', () => {
    const model = buildWindRoseFromPoints([
      obs(0, { wind_speed: 2, wind_direction: 90 }), // calm
      obs(1, { wind_speed: 10, wind_direction: 0 }), // N breeze
      obs(2, { wind_speed: 22, wind_direction: 0 }), // N moderate
      obs(3, { wind_speed: 38, wind_direction: 0 }), // N strong
    ])

    expect(model.total).toBe(4)
    expect(model.calmCount).toBe(1)
    expect(model.calmPct).toBeCloseTo(25, 4)
    expect(model.directionalTotal).toBe(3)
    expect(model.petals[0].count).toBe(3)
    expect(model.petals[0].bands).toEqual([0, 1, 1, 1, 0])
    expect(model.petals[0].maxSpeed).toBe(38)
    expect(model.vectorDirection).toBeCloseTo(0, 1)
    expect(model.steadiness).toBeCloseTo(1, 3)

    /* Opposing equal North + South winds cancel to ~0 steadiness. */
    const opposing = buildWindRoseFromPoints([
      obs(0, { wind_speed: 20, wind_direction: 0 }),
      obs(1, { wind_speed: 20, wind_direction: 180 }),
    ])
    expect(opposing.steadiness).toBeLessThan(0.05)
    expect(opposing.steadinessLabel).toBe('Viento variable')
  })

  it('supports both backend object bands and legacy sector-only payloads', () => {
    const modern = buildEnhancedWindRose([
      {
        sector: 0,
        count: 100,
        mean_speed: 21,
        max_speed: 54,
        bands: { calm: 10, light: 30, moderate: 35, strong: 20, gale: 5 },
      },
    ])
    expect(modern.hasBandBreakdown).toBe(true)
    expect(modern.calmCount).toBe(10)
    expect(modern.calmPct).toBeCloseTo(10, 4)
    expect(modern.petals[0].count).toBe(90)
    expect(modern.petals[0].bands).toEqual([0, 30, 35, 20, 5])
    expect(modern.petals[0].maxSpeed).toBe(54)

    const legacy = buildEnhancedWindRose([
      { sector: 0, count: 318, mean_speed: 24.5 },
      { sector: 4, count: 120, mean_speed: 14.0 },
    ])
    expect(legacy.hasBandBreakdown).toBe(false)
    expect(legacy.calmCount).toBe(0)
    expect(legacy.total).toBe(438)
    expect(legacy.petals[0].count).toBe(318)
  })
})

describe('buildMeteogramData', () => {
  it('merges observed history and latest ML forecast onto one timeline with night shading', () => {
    const points = [
      obs(0, { temperature: 14, is_day: 0, precipitation: 0.6, cloud_cover: 80 }),
      obs(1, { temperature: 16, is_day: 1, precipitation: 0, cloud_cover: 40 }),
    ]
    const predictions: Prediction[] = [
      {
        city: 'Madrid',
        source_timestamp: points[1].observed_at,
        prediction_timestamp: points[1].observed_at,
        horizon_hours: 3,
        predicted_temperature: 21.4,
        predicted_rain: 0.42,
        observed_temperature: null,
        temp_lower: 19.8,
        temp_upper: 23.0,
        interval_level: 0.8,
        temp_model_name: 'temp_h3',
        temp_model_version: 'v1',
        rain_model_name: 'rain_h3',
        rain_model_version: 'v1',
        source_age_hours: 0.2,
        stale: false,
      },
    ]

    const model = buildMeteogramData(points, predictions)
    expect(model.rows).toHaveLength(3)
    expect(model.rows[0].kind).toBe('observed')
    expect(model.rows[2].kind).toBe('forecast')
    expect(model.rows[2].horizonHours).toBe(3)
    expect(model.hasForecast).toBe(true)
    expect(model.hasCloud).toBe(true)
    expect(model.hasRain).toBe(true)
    expect(model.nightSpans.length).toBeGreaterThanOrEqual(1)
    expect(model.nowTs).toBe(new Date(points[1].observed_at).getTime())
  })
})
