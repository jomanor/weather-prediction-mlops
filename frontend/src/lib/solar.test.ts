import { describe, expect, it } from 'vitest'

import {
  computeSolarDay,
  formatDurationMinutes,
  formatSignedMinutes,
  formatTimeInZone,
  sampleSolarCurve,
  solarPosition,
  stationTimeZone,
} from '@/lib/solar'

const MADRID = { lat: 40.4168, lon: -3.7038 }
const LAS_PALMAS = { lat: 28.1235, lon: -15.4363 }

describe('solar NOAA engine', () => {
  it('computes accurate Madrid summer and winter solstices', () => {
    const summer = computeSolarDay(new Date('2026-06-21T12:00:00Z'), MADRID.lat, MADRID.lon)
    expect(summer.timeZone).toBe('Europe/Madrid')
    /* Madrid summer solstice: ~15 h 03 min daylight, max altitude ~73°. */
    expect(summer.daylightMinutes).toBeGreaterThan(890)
    expect(summer.daylightMinutes).toBeLessThan(915)
    expect(summer.maxAltitudeDeg).toBeGreaterThan(72.5)
    expect(summer.maxAltitudeDeg).toBeLessThan(73.6)
    expect(summer.sunrise).not.toBeNull()
    expect(summer.sunset).not.toBeNull()
    expect(summer.sunrise!.getTime()).toBeLessThan(summer.solarNoon.getTime())
    expect(summer.solarNoon.getTime()).toBeLessThan(summer.sunset!.getTime())
    expect(summer.goldenEveningStart!.getTime()).toBeLessThan(summer.sunset!.getTime())

    const winter = computeSolarDay(new Date('2026-12-21T12:00:00Z'), MADRID.lat, MADRID.lon)
    /* Madrid winter solstice: ~9 h 17 min daylight, max altitude ~26.1°. */
    expect(winter.daylightMinutes).toBeGreaterThan(545)
    expect(winter.daylightMinutes).toBeLessThan(570)
    expect(winter.maxAltitudeDeg).toBeGreaterThan(25.7)
    expect(winter.maxAltitudeDeg).toBeLessThan(26.7)
  })

  it('resolves Canary Islands timezone and formats local clock times', () => {
    expect(stationTimeZone(MADRID.lon)).toBe('Europe/Madrid')
    expect(stationTimeZone(LAS_PALMAS.lon)).toBe('Atlantic/Canary')

    const d = new Date('2026-01-15T12:00:00Z')
    expect(formatTimeInZone(d, 'Europe/Madrid')).toBe('13:00')
    expect(formatTimeInZone(d, 'Atlantic/Canary')).toBe('12:00')
    expect(formatDurationMinutes(584)).toBe('9 h 44 min')
    expect(formatSignedMinutes(-1.4)).toBe('−1 min')
    expect(formatSignedMinutes(2.2)).toBe('+2 min')
  })

  it('never returns NaN across extreme polar latitudes and samples 49 curve points', () => {
    for (const lat of [-85, 0, 40.42, 75, 85]) {
      const pos = solarPosition(new Date('2026-06-21T12:00:00Z'), lat, 0)
      expect(Number.isFinite(pos.altitudeDeg)).toBe(true)
      expect(Number.isFinite(pos.azimuthDeg)).toBe(true)
      const day = computeSolarDay(new Date('2026-06-21T12:00:00Z'), lat, 0)
      expect(Number.isFinite(day.daylightMinutes)).toBe(true)
      expect(Number.isFinite(day.maxAltitudeDeg)).toBe(true)
    }

    const curve = sampleSolarCurve(new Date('2026-03-20T12:00:00Z'), MADRID.lat, MADRID.lon, 48)
    expect(curve).toHaveLength(49)
    expect(curve[0].minuteOfDay).toBe(0)
    expect(curve[48].minuteOfDay).toBe(1440)
    expect(Math.max(...curve.map((p) => p.altitudeDeg))).toBeGreaterThan(48)
  })
})
