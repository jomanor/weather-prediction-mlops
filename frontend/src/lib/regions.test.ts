import { describe, expect, it } from 'vitest'

import { buildDiurnalMatrix } from '@/lib/analytics'
import {
  buildDiurnalCellsFromSeries,
  citiesForRegion,
  classifyCityRegion,
  convertTemperatureDelta,
  DEFAULT_DIURNAL_CITIES,
  enrichDiurnalRows,
  resolveDefaultCities,
  type GeoCity,
} from '@/lib/regions'

const CANONICAL_14: GeoCity[] = [
  { name: 'Bilbao', latitude: 43.26, longitude: -2.93 },
  { name: 'Madrid', latitude: 40.42, longitude: -3.7 },
  { name: 'Zaragoza', latitude: 41.65, longitude: -0.89 },
  { name: 'Barcelona', latitude: 41.39, longitude: 2.17 },
  { name: 'Valencia', latitude: 39.47, longitude: -0.38 },
  { name: 'Paterna', latitude: 39.5, longitude: -0.44 },
  { name: 'Alicante', latitude: 38.35, longitude: -0.49 },
  { name: 'Murcia', latitude: 37.99, longitude: -1.13 },
  { name: 'Palma', latitude: 39.57, longitude: 2.65 },
  { name: 'Sevilla', latitude: 37.39, longitude: -5.98 },
  { name: 'Malaga', latitude: 36.72, longitude: -4.42 },
  { name: 'Granada', latitude: 37.18, longitude: -3.6 },
  { name: 'Almería', latitude: 36.84, longitude: -2.46 },
  { name: 'El Ejido', latitude: 36.78, longitude: -2.81 },
]

describe('regions', () => {
  it('classifies all 14 canonical Spanish cities and auto-scales to new stations including Canarias', () => {
    expect(citiesForRegion('norte', CANONICAL_14)).toEqual(['Bilbao'])
    expect(citiesForRegion('centro', CANONICAL_14)).toEqual(['Madrid', 'Zaragoza'])
    expect(citiesForRegion('mediterraneo', CANONICAL_14)).toEqual([
      'Barcelona',
      'Valencia',
      'Paterna',
      'Alicante',
      'Murcia',
      'Palma',
    ])
    expect(citiesForRegion('sur', CANONICAL_14)).toEqual([
      'Sevilla',
      'Malaga',
      'Granada',
      'Almería',
      'El Ejido',
    ])
    expect(citiesForRegion('canarias', CANONICAL_14)).toEqual([])
    expect(citiesForRegion('all', CANONICAL_14)).toHaveLength(14)

    /* Dynamic coordinate classification for synthetic 52-city additions. */
    expect(
      classifyCityRegion({ name: 'Arrecife', latitude: 28.96, longitude: -13.55 }),
    ).toBe('canarias')
    expect(
      classifyCityRegion({ name: 'Gijón', latitude: 43.54, longitude: -5.66 }),
    ).toBe('norte')
    expect(
      classifyCityRegion({ name: 'Marbella', latitude: 36.51, longitude: -4.89 }),
    ).toBe('sur')
    expect(
      classifyCityRegion({ name: 'Ibiza', latitude: 38.91, longitude: 1.43 }),
    ).toBe('mediterraneo')
    expect(
      classifyCityRegion({ name: 'Cuenca', latitude: 40.07, longitude: -2.14 }),
    ).toBe('centro')
  })

  it('picks a smart 5-city national transect from available cities', () => {
    const names = CANONICAL_14.map((c) => c.name)
    expect(resolveDefaultCities(names, DEFAULT_DIURNAL_CITIES, 5)).toEqual([
      'Madrid',
      'Barcelona',
      'Sevilla',
      'Bilbao',
      'Palma',
    ])
    /* Falls back to available cities when preferred list is missing entries. */
    expect(resolveDefaultCities(['Granada', 'Zaragoza', 'Madrid'], DEFAULT_DIURNAL_CITIES, 5)).toEqual([
      'Madrid',
      'Granada',
      'Zaragoza',
    ])
  })

  it('converts temperature differences strictly by 1.8x without adding 32', () => {
    expect(convertTemperatureDelta(10, 'metric')).toBe(10)
    expect(convertTemperatureDelta(10, 'imperial')).toBeCloseTo(18, 6)
    expect(convertTemperatureDelta(0, 'imperial')).toBe(0)
  })

  it('enriches diurnal rows with warmest/coolest hour and thermal amplitude', () => {
    const matrix = buildDiurnalMatrix([
      { city: 'Madrid', hour: 6, tmean: 11.2, n: 10 },
      { city: 'Madrid', hour: 16, tmean: 25.8, n: 12 },
      { city: 'Madrid', hour: 22, tmean: 17.0, n: 11 },
      { city: 'Bilbao', hour: 12, tmean: 15.0, n: 5 },
    ])
    const rows = enrichDiurnalRows(matrix.rows)

    expect(rows[0].minTemp).toBe(11.2)
    expect(rows[0].maxTemp).toBe(25.8)
    expect(rows[0].coolestHour).toBe(6)
    expect(rows[0].warmestHour).toBe(16)
    expect(rows[0].amplitude).toBeCloseTo(14.6, 5)

    /* Single-hour row has no meaningful swing yet. */
    expect(rows[1].amplitude).toBeNull()
    expect(rows[1].warmestHour).toBe(12)
  })

  it('derives local-hour diurnal cells from /weather/series for short windows', () => {
    const cells = buildDiurnalCellsFromSeries(
      [
        {
          city: 'Madrid',
          count: 3,
          latest_timestamp: '2026-01-15T14:00:00Z',
          points: [
            {
              city: 'Madrid',
              latitude: 40.42,
              longitude: -3.7,
              temperature: 10,
              apparent_temperature: null,
              humidity: null,
              pressure: null,
              wind_speed: null,
              wind_direction: null,
              precipitation: null,
              cloud_cover: null,
              weather_code: null,
              is_day: 1,
              observed_at: '2026-01-14T13:00:00Z', // 14:00 CET
            },
            {
              city: 'Madrid',
              latitude: 40.42,
              longitude: -3.7,
              temperature: 14,
              apparent_temperature: null,
              humidity: null,
              pressure: null,
              wind_speed: null,
              wind_direction: null,
              precipitation: null,
              cloud_cover: null,
              weather_code: null,
              is_day: 1,
              observed_at: '2026-01-15T13:00:00Z', // 14:00 CET
            },
            {
              city: 'Madrid',
              latitude: 40.42,
              longitude: -3.7,
              temperature: 6,
              apparent_temperature: null,
              humidity: null,
              pressure: null,
              wind_speed: null,
              wind_direction: null,
              precipitation: null,
              cloud_cover: null,
              weather_code: null,
              is_day: 0,
              observed_at: '2026-01-15T05:00:00Z', // 06:00 CET
            },
          ],
        },
      ],
      CANONICAL_14,
    )

    expect(cells).toEqual([
      { city: 'Madrid', hour: 6, tmean: 6, n: 1 },
      { city: 'Madrid', hour: 14, tmean: 12, n: 2 },
    ])
  })
})
