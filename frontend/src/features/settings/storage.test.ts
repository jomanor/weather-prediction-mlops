import { beforeEach, describe, expect, it } from 'vitest'

import { tableStorageKeys } from '@/features/settings/table-catalog'
import {
  ACCENTS,
  ACCENT_KEY,
  CHART_DEFAULTS_KEY,
  DEFAULT_CHART_DEFAULTS,
  DENSITIES,
  DENSITY_KEY,
  MOTION_KEY,
  MOTION_PREFERENCES,
  THEME_KEY,
  UNITS_KEY,
  parseChartDefaults,
  readChartDefaults,
  readEnum,
  resetAppearance,
  resetCharts,
  resetMotion,
  resetUnits,
  writeChartDefaults,
  writeEnum,
} from '@/features/settings/storage'

beforeEach(() => localStorage.clear())

describe('settings storage', () => {
  it('reads the documented defaults when a key is absent or invalid', () => {
    expect(readEnum(THEME_KEY, ['light', 'dark', 'system'], 'system')).toBe('system')
    expect(readEnum(ACCENT_KEY, ACCENTS, 'cielo')).toBe('cielo')
    expect(readEnum(DENSITY_KEY, DENSITIES, 'comfortable')).toBe('comfortable')
    expect(readEnum(MOTION_KEY, MOTION_PREFERENCES, 'system')).toBe('system')

    localStorage.setItem(ACCENT_KEY, 'morado')
    localStorage.setItem(MOTION_KEY, '')
    expect(readEnum(ACCENT_KEY, ACCENTS, 'cielo')).toBe('cielo')
    expect(readEnum(MOTION_KEY, MOTION_PREFERENCES, 'system')).toBe('system')
  })

  it('persists each enum under its exact existing key and survives a re-read', () => {
    writeEnum(THEME_KEY, 'dark')
    writeEnum(UNITS_KEY, 'imperial')
    writeEnum(ACCENT_KEY, 'oceano')
    writeEnum(DENSITY_KEY, 'compact')
    writeEnum(MOTION_KEY, 'subtle')

    expect(localStorage.getItem(THEME_KEY)).toBe('dark')
    expect(localStorage.getItem(UNITS_KEY)).toBe('imperial')
    expect(localStorage.getItem(ACCENT_KEY)).toBe('oceano')
    expect(localStorage.getItem(DENSITY_KEY)).toBe('compact')
    expect(localStorage.getItem(MOTION_KEY)).toBe('subtle')

    expect(readEnum(THEME_KEY, ['light', 'dark', 'system'], 'system')).toBe('dark')
    expect(readEnum(ACCENT_KEY, ACCENTS, 'cielo')).toBe('oceano')
    expect(readEnum(DENSITY_KEY, DENSITIES, 'comfortable')).toBe('compact')
    expect(readEnum(MOTION_KEY, MOTION_PREFERENCES, 'system')).toBe('subtle')
  })

  it('writes meteoml.charts.v1 with exactly the documented object', () => {
    writeChartDefaults({ ...DEFAULT_CHART_DEFAULTS })
    expect(localStorage.getItem(CHART_DEFAULTS_KEY)).toBe(
      '{"version":1,"variable":"temperature","hours":48,"horizon":1,"interval":true}',
    )

    writeChartDefaults({
      version: 1,
      variable: 'wind',
      hours: 168,
      horizon: 6,
      interval: false,
    })
    expect(JSON.parse(localStorage.getItem(CHART_DEFAULTS_KEY) ?? '{}')).toEqual({
      version: 1,
      variable: 'wind',
      hours: 168,
      horizon: 6,
      interval: false,
    })
    expect(readChartDefaults()).toEqual({
      version: 1,
      variable: 'wind',
      hours: 168,
      horizon: 6,
      interval: false,
    })
  })

  it('rejects a future version and out-of-range options field by field', () => {
    expect(parseChartDefaults('{"version":2,"variable":"wind"}')).toEqual(DEFAULT_CHART_DEFAULTS)
    expect(parseChartDefaults('not json')).toEqual(DEFAULT_CHART_DEFAULTS)
    expect(
      parseChartDefaults(
        '{"version":1,"variable":"snow","hours":12,"horizon":3,"interval":"yes"}',
      ),
    ).toEqual(DEFAULT_CHART_DEFAULTS)
    expect(
      parseChartDefaults('{"version":1,"variable":"wind","hours":72,"horizon":24,"interval":false}'),
    ).toEqual({ version: 1, variable: 'wind', hours: 72, horizon: 24, interval: false })
  })

  it('resets one group at a time without touching the others', () => {
    writeEnum(THEME_KEY, 'dark')
    writeEnum(UNITS_KEY, 'imperial')
    writeEnum(ACCENT_KEY, 'teja')
    writeEnum(DENSITY_KEY, 'compact')
    writeEnum(MOTION_KEY, 'off')
    writeChartDefaults({ ...DEFAULT_CHART_DEFAULTS, hours: 72 })

    resetAppearance()
    expect(localStorage.getItem(THEME_KEY)).toBe('system')
    expect(localStorage.getItem(ACCENT_KEY)).toBe('cielo')
    expect(localStorage.getItem(DENSITY_KEY)).toBe('comfortable')
    /* Units, motion and charts are untouched by the appearance reset. */
    expect(localStorage.getItem(UNITS_KEY)).toBe('imperial')
    expect(localStorage.getItem(MOTION_KEY)).toBe('off')
    expect(readChartDefaults().hours).toBe(72)

    resetUnits()
    resetMotion()
    resetCharts()
    expect(localStorage.getItem(UNITS_KEY)).toBe('metric')
    expect(localStorage.getItem(MOTION_KEY)).toBe('system')
    expect(localStorage.getItem(CHART_DEFAULTS_KEY)).toBeNull()
    expect(readChartDefaults()).toEqual(DEFAULT_CHART_DEFAULTS)
  })

  it('lists the exact table keys the settings editor controls', () => {
    expect(tableStorageKeys()).toEqual([
      'meteoml.table.estaciones.v1',
      'meteoml.table.modelos.v1',
      'meteoml.table.benchmark.v1',
      'meteoml.table.whatif-ciudad-temp.v1',
      'meteoml.table.whatif-ciudad-rain.v1',
      'meteoml.table.whatif-candidatos-temp.v1',
      'meteoml.table.whatif-candidatos-rain.v1',
    ])
  })
})
