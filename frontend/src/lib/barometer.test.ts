import { describe, expect, it } from 'vitest'

import type { WeatherPoint } from '@/api/schemas'
import {
  analyzePressure,
  classifyPressureRegime,
  classifyPressureTendency,
  formatPressureDelta,
  pressureToAngle,
} from '@/lib/barometer'

function makePoint(hoursAgo: number, pressure: number | null): WeatherPoint {
  const base = Date.UTC(2026, 5, 15, 12, 0, 0)
  return {
    city: 'Madrid',
    latitude: 40.42,
    longitude: -3.7,
    temperature: 20,
    apparent_temperature: 19,
    humidity: 50,
    pressure,
    wind_speed: 10,
    wind_direction: 180,
    precipitation: 0,
    cloud_cover: 10,
    weather_code: 0,
    is_day: 1,
    observed_at: new Date(base - hoursAgo * 3_600_000).toISOString(),
  }
}

describe('barometer', () => {
  it('classifies all five WMO 3h synoptic tendency thresholds and missing data', () => {
    expect(classifyPressureTendency(-2.5).tendency).toBe('falling-fast')
    expect(classifyPressureTendency(-2.5).badgeLabel).toBe('Bajando rápido')
    expect(classifyPressureTendency(-1.0).tendency).toBe('falling')
    expect(classifyPressureTendency(0.0).tendency).toBe('steady')
    expect(classifyPressureTendency(1.0).tendency).toBe('rising')
    expect(classifyPressureTendency(2.5).tendency).toBe('rising-fast')
    expect(classifyPressureTendency(null).tendency).toBe('unknown')
  })

  it('classifies barometric regimes and maps dial angles cleanly', () => {
    expect(classifyPressureRegime(998)).toContain('Bajas presiones')
    expect(classifyPressureRegime(1013)).toContain('normal')
    expect(classifyPressureRegime(1026)).toContain('Altas presiones')

    expect(pressureToAngle(985)).toBe(-120)
    expect(pressureToAngle(1040)).toBe(120)
    expect(pressureToAngle(960)).toBe(-120)
    expect(pressureToAngle(1070)).toBe(120)
  })

  it('computes 3h tendency, 24h min/max and handles short history gracefully', () => {
    const analysis = analyzePressure([
      makePoint(24, 1012.0),
      makePoint(6, 1016.0),
      makePoint(3, 1017.0),
      makePoint(0, 1019.5),
    ])

    expect(analysis.currentHpa).toBe(1019.5)
    expect(analysis.previous3hHpa).toBe(1017.0)
    expect(analysis.delta3hHpa).toBeCloseTo(2.5, 4)
    expect(analysis.delta24hHpa).toBeCloseTo(7.5, 4)
    expect(analysis.min24hHpa).toBe(1012.0)
    expect(analysis.max24hHpa).toBe(1019.5)
    expect(analysis.tendency).toBe('rising-fast')

    /* Single point has no 3h reference. */
    const single = analyzePressure([makePoint(0, 1015)])
    expect(single.currentHpa).toBe(1015)
    expect(single.delta3hHpa).toBeNull()
    expect(single.tendency).toBe('unknown')

    expect(formatPressureDelta(1.2, 'metric')).toBe('+1,2 hPa')
    expect(formatPressureDelta(-2.0, 'imperial')).toContain('inHg')
  })
})
