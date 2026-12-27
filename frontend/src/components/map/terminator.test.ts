import { describe, expect, it } from 'vitest'

import { buildTerminatorGeoJSON, computeSubsolarPoint } from '@/components/map/terminator'

describe('NOAA solar terminator engine', () => {
  it('computes accurate subsolar declination at summer solstice, winter solstice and equinox', () => {
    const summer = computeSubsolarPoint(new Date('2026-06-21T12:00:00Z'))
    expect(summer.lat).toBeGreaterThan(23.2)
    expect(summer.lat).toBeLessThan(23.6)
    expect(Math.abs(summer.lon)).toBeLessThan(2)

    const winter = computeSubsolarPoint(new Date('2026-12-21T12:00:00Z'))
    expect(winter.lat).toBeLessThan(-23.2)
    expect(winter.lat).toBeGreaterThan(-23.6)

    const equinox = computeSubsolarPoint(new Date('2026-03-20T14:46:00Z'))
    expect(Math.abs(equinox.lat)).toBeLessThan(0.5)
    expect(equinox.iberiaAzimuthDeg).toBeGreaterThanOrEqual(0)
    expect(equinox.iberiaAzimuthDeg).toBeLessThan(360)
  })

  it('produces a valid closed night polygon and twilight curve even near exact equinox', () => {
    for (const iso of [
      '2026-06-21T22:00:00Z',
      '2026-12-21T09:00:00Z',
      '2026-03-20T14:46:00Z',
    ]) {
      const result = buildTerminatorGeoJSON(new Date(iso))
      const poly = result.night.features[0]?.geometry
      const line = result.twilight.features[0]?.geometry
      expect(poly?.type).toBe('Polygon')
      expect(line?.type).toBe('LineString')
      const ring = poly.coordinates[0]
      expect(ring.length).toBeGreaterThan(100)
      expect(ring[0]).toEqual(ring[ring.length - 1])
      for (const [lon, lat] of ring) {
        expect(Number.isFinite(lon)).toBe(true)
        expect(Number.isFinite(lat)).toBe(true)
        expect(lon).toBeGreaterThanOrEqual(-180)
        expect(lon).toBeLessThanOrEqual(180)
        expect(lat).toBeGreaterThanOrEqual(-85)
        expect(lat).toBeLessThanOrEqual(85)
      }
    }
  })
})
