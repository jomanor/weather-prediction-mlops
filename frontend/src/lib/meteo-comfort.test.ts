import { describe, expect, it } from 'vitest'

import {
  buildComfortSeries,
  describeDewPointComfort,
  dewPointCelsius,
  dewPointSpreadNote,
  explainApparentDelta,
} from '@/lib/meteo-comfort'

describe('meteo-comfort', () => {
  it('computes Alduchov-Eskridge Magnus-Tetens dew point accurately', () => {
    expect(dewPointCelsius(20, 100)).toBeCloseTo(20.0, 2)
    expect(dewPointCelsius(25, 50)).toBeCloseTo(13.86, 1)
    /* Clamps RH = 0 safely without returning -Infinity or NaN. */
    const lowRh = dewPointCelsius(20, 0)
    expect(lowRh).not.toBeNull()
    expect(Number.isFinite(lowRh!)).toBe(true)
    expect(dewPointCelsius(Number.NaN, 50)).toBeNull()
  })

  it('classifies all four WeatherSpark comfort bands', () => {
    expect(describeDewPointComfort(4).id).toBe('dry')
    expect(describeDewPointComfort(4).label).toBe('Seco')

    expect(describeDewPointComfort(13).id).toBe('comfortable')
    expect(describeDewPointComfort(13).label).toBe('Agradable')

    expect(describeDewPointComfort(18).id).toBe('humid')
    expect(describeDewPointComfort(18).label).toBe('Húmedo')

    expect(describeDewPointComfort(21.5).id).toBe('muggy')
    expect(describeDewPointComfort(21.5).label).toBe('Bochorno')
    expect(describeDewPointComfort(25).label).toBe('Sofocante')
  })

  it('explains apparent temperature delta cleanly in metric and imperial', () => {
    expect(explainApparentDelta(20, 20.2, 'metric')).toContain('muy parecida')
    expect(explainApparentDelta(20, 17, 'metric')).toContain('restan 3,0 °C')
    expect(explainApparentDelta(20, 23, 'imperial')).toContain('suman 5,4 °F')
  })

  it('flags fog/dew risk when temperature approaches dew point', () => {
    expect(dewPointSpreadNote(14, 12.5)).toContain('rocío')
    expect(dewPointSpreadNote(22, 12)).toBeNull()
  })

  it('builds chronological comfort series from weather points', () => {
    const series = buildComfortSeries([
      {
        city: 'Madrid',
        latitude: 40.42,
        longitude: -3.7,
        temperature: 22,
        apparent_temperature: 21,
        humidity: 55,
        pressure: 1015,
        wind_speed: 12,
        wind_direction: 180,
        precipitation: 0,
        cloud_cover: 20,
        weather_code: 1,
        is_day: 1,
        observed_at: '2026-06-10T14:00:00Z',
      },
      {
        city: 'Madrid',
        latitude: 40.42,
        longitude: -3.7,
        temperature: 18,
        apparent_temperature: 17,
        humidity: 70,
        pressure: 1016,
        wind_speed: 8,
        wind_direction: 170,
        precipitation: 0,
        cloud_cover: 30,
        weather_code: 2,
        is_day: 1,
        observed_at: '2026-06-10T10:00:00Z',
      },
    ])

    expect(series.rows).toHaveLength(2)
    expect(series.rows[0].iso).toBe('2026-06-10T10:00:00Z')
    expect(series.latest?.iso).toBe('2026-06-10T14:00:00Z')
    expect(series.latest?.dewPoint).toBeCloseTo(12.5, 1)
    expect(series.minTempC).toBeLessThan(12.5)
    expect(series.maxTempC).toBeGreaterThan(22)
  })
})
