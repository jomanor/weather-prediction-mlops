import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  ageInHours,
  compassPoint,
  convertTemperature,
  formatAgeHours,
  formatCoordinates,
  formatCount,
  formatLatitude,
  formatLongitude,
  formatNumber,
  formatPercent,
  formatRelative,
  formatSigned,
  formatTemperature,
  formatWind,
  isNum,
  PRECISION,
} from '@/lib/format'

describe('isNum', () => {
  it('accepts finite numbers only', () => {
    expect(isNum(0)).toBe(true)
    expect(isNum(-1.5)).toBe(true)
    expect(isNum(null)).toBe(false)
    expect(isNum(undefined)).toBe(false)
    expect(isNum(Number.NaN)).toBe(false)
    expect(isNum(Number.POSITIVE_INFINITY)).toBe(false)
  })
})

describe('formatTemperature', () => {
  it('returns the empty placeholder for missing values', () => {
    expect(formatTemperature(null)).toBe('—')
    expect(formatTemperature(undefined)).toBe('—')
  })

  it('formats celsius with the es-ES decimal separator', () => {
    expect(formatTemperature(21.35)).toBe('21,4°')
  })

  it('converts to fahrenheit', () => {
    expect(formatTemperature(20, 'imperial')).toBe('68,0°')
  })
})

describe('convertTemperature', () => {
  it('keeps celsius in metric', () => {
    expect(convertTemperature(20, 'metric')).toBe(20)
  })
})

describe('compassPoint', () => {
  it('maps cardinal and ordinal directions', () => {
    expect(compassPoint(0)).toBe('N')
    expect(compassPoint(90)).toBe('E')
    expect(compassPoint(180)).toBe('S')
    expect(compassPoint(225)).toBe('SO')
    expect(compassPoint(359)).toBe('N')
  })

  it('returns the placeholder without a direction', () => {
    expect(compassPoint(null)).toBe('—')
  })
})

describe('formatSigned', () => {
  it('prefixes an explicit sign', () => {
    expect(formatSigned(1.234)).toBe('+1,23')
    expect(formatSigned(-1.234)).toBe('−1,23')
    expect(formatSigned(0)).toBe('0,00')
  })
})

describe('formatNumber', () => {
  it('uses the requested precision', () => {
    expect(formatNumber(3.14159, 3)).toBe('3,142')
    expect(formatNumber(null)).toBe('—')
  })
})


describe('PRECISION', () => {
  /* The one authority the panels read: one number of decimals per quantity. */
  it('holds a single precision per quantity', () => {
    expect(PRECISION.temperature).toBe(1)
    expect(PRECISION.error).toBe(2)
    expect(PRECISION.skill).toBe(2)
    expect(PRECISION.percent).toBe(0)
    expect(PRECISION.probability).toBe(1)
  })
})

describe('formatted ages', () => {
  it('derives a human age from an ISO timestamp', () => {
    const now = new Date('2026-09-25T12:00:00Z').getTime()
    expect(ageInHours('2026-09-25T09:00:00Z', now)).toBe(3)
    expect(formatAgeHours('2026-09-25T09:00:00Z', now)).toBe('hace 3 h')
    expect(formatAgeHours('2026-09-25T11:30:00Z', now)).toBe('hace 30 min')
    expect(formatAgeHours('nope', now)).toBe('—')
  })
})

describe('formatRelative', () => {
  afterEach(() => vi.useRealTimers())

  it('offers a compact style for dense tables on a phone', () => {
    vi.useFakeTimers()
    vi.setSystemTime(new Date('2026-09-25T12:00:00Z'))

    /* The station row used the long form and overflowed a 360 px screen. */
    expect(formatRelative('2026-09-25T11:42:00Z')).toBe('hace 18 minutos')
    expect(formatRelative('2026-09-25T11:42:00Z', 'es-ES', 'short')).toBe('hace 18 min')
    expect(formatRelative('2026-09-25T09:00:00Z', 'es-ES', 'short')).toBe('hace 3 h')
    expect(formatRelative(null)).toBe('—')
  })
})

describe('negative zero', () => {
  it('renders 0 instead of "-0" for a station sitting exactly at zero', () => {
    /* Open-Meteo returns -0.0 at 0 °C; Intl would otherwise print "-0,0". */
    expect(formatNumber(-0, 1)).toBe('0,0')
    expect(formatTemperature(-0, 'metric')).toBe('0,0°')
    expect(formatWind(-0, 'metric')).toBe('0,0 km/h')
  })
})

describe('formatCoordinates', () => {
  it('formats Spanish meteorological latitude/longitude with N/S and E/O hemispheres', () => {
    expect(formatLatitude(40.4168)).toBe('40,42°N')
    expect(formatLatitude(-34.05)).toBe('34,05°S')
    expect(formatLongitude(-3.7038)).toBe('3,70°O')
    expect(formatLongitude(2.1734)).toBe('2,17°E')
    expect(formatCoordinates(40.4168, -3.7038)).toBe('40,42°N · 3,70°O')
    expect(formatCoordinates(41.3874, 2.1686)).toBe('41,39°N · 2,17°E')
  })

  it('normalises negative zero and returns the placeholder when either coordinate is missing', () => {
    expect(formatCoordinates(-0, -0)).toBe('0,00°N · 0,00°E')
    expect(formatCoordinates(null, -3.7)).toBe('—')
    expect(formatCoordinates(40.4, undefined)).toBe('—')
    expect(formatLatitude(Number.NaN)).toBe('—')
    expect(formatLongitude(Number.POSITIVE_INFINITY)).toBe('—')
  })
})

describe('formatPercent and formatCount', () => {
  it('formats percentages with es-ES decimal separator and guards missing values', () => {
    expect(formatPercent(14)).toBe('14%')
    expect(formatPercent(98.24, 1)).toBe('98,2%')
    expect(formatPercent(-0, 1)).toBe('0,0%')
    expect(formatPercent(null)).toBe('—')
    expect(formatPercent(undefined)).toBe('—')
  })

  it('chooses singular or plural Spanish labels cleanly', () => {
    expect(formatCount(1, 'estación', 'estaciones')).toBe('1 estación')
    expect(formatCount(0, 'estación', 'estaciones')).toBe('0 estaciones')
    expect(formatCount(14, 'estación', 'estaciones')).toBe('14 estaciones')
  })
})
