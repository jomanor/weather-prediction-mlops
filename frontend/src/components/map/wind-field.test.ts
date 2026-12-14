import { describe, expect, it } from 'vitest'

import {
  DEFAULT_STEP,
  SUPPORT_RADIUS_DEG,
  buildWindField,
  distanceDeg,
  gridCentres,
  sampleWind,
  toUV,
} from './wind-field'

const MADRID = { lat: 40.42, lon: -3.7 }
const SEVILLA = { lat: 37.39, lon: -5.98 }

describe('toUV', () => {
  it('turns a FROM direction into a vector pointing where the wind goes', () => {
    /* A north wind (0°) blows toward the south. */
    expect(toUV(10, 0)).toEqual([-0, -10])
    /* An east wind (90°) blows toward the west. */
    const [u, v] = toUV(10, 90)
    expect(u).toBeCloseTo(-10, 10)
    expect(v).toBeCloseTo(0, 10)
  })

  it('is invariant in magnitude', () => {
    for (const dir of [0, 37, 180, 271, 359]) {
      const [u, v] = toUV(12, dir)
      expect(Math.hypot(u, v)).toBeCloseTo(12, 10)
    }
  })

  it('does not average the angle: a 350° and a 10° wind agree', () => {
    const a = toUV(10, 350)
    const b = toUV(10, 10)
    /* Both are nearly a north wind: both vectors point south-ish. */
    expect(a[1]).toBeLessThan(-9)
    expect(b[1]).toBeLessThan(-9)
  })
})

describe('distanceDeg', () => {
  it('shrinks longitude degrees with latitude', () => {
    const atEquator = distanceDeg(0, 0, 0, 1)
    const atMadrid = distanceDeg(40, 0, 40, 1)
    expect(atEquator).toBeCloseTo(1, 6)
    expect(atMadrid).toBeLessThan(0.8)
    expect(atMadrid).toBeGreaterThan(0.7)
  })
})

describe('gridCentres', () => {
  it('includes both edges and counts cells correctly', () => {
    const { cols, rows, lat, lon } = gridCentres({ west: -10, south: 36, east: -8, north: 39 }, 0.5)
    expect(cols).toBe(5)
    expect(rows).toBe(7)
    expect(lon[0]).toBe(-10)
    expect(lon[cols - 1]).toBe(-8)
    expect(lat[0]).toBe(36)
    expect(lat[rows - 1]).toBe(39)
  })
})

describe('buildWindField', () => {
  it('reproduces a uniform field exactly where confident', () => {
    const stations = [
      { ...MADRID, speed: 10, direction: 0 },
      { ...SEVILLA, speed: 10, direction: 0 },
    ]
    const field = buildWindField(stations)
    expect(field.cols).toBeGreaterThan(1)
    expect(field.rows).toBeGreaterThan(1)

    const atMadrid = sampleWind(field, MADRID.lat, MADRID.lon)
    expect(atMadrid).not.toBeNull()
    expect(atMadrid![0]).toBeCloseTo(0, 6)
    expect(atMadrid![1]).toBeCloseTo(-10, 6)
  })

  it('favours the nearest station when they disagree', () => {
    const field = buildWindField([
      { ...MADRID, speed: 10, direction: 0 },
      { ...SEVILLA, speed: 10, direction: 180 },
    ])
    const nearMadrid = sampleWind(field, 40.5, -3.6)!
    expect(nearMadrid[1]).toBeLessThan(0)
    const nearSevilla = sampleWind(field, 37.3, -6.0)!
    expect(nearSevilla[1]).toBeGreaterThan(0)
  })

  it('fades to zero confidence outside the support radius', () => {
    const field = buildWindField([{ ...MADRID, speed: 10, direction: 0 }])
    /* 8° east of the only station: beyond SUPPORT_RADIUS_DEG. */
    const far = sampleWind(field, MADRID.lat, MADRID.lon + 8)
    expect(far).toBeNull()
    expect(SUPPORT_RADIUS_DEG).toBeLessThan(8)
  })

  it('returns an empty, well-formed field with no stations', () => {
    const field = buildWindField([])
    expect(field.observedAt).toBeNull()
    expect(field.vectors.every((n) => n === 0)).toBe(true)
    expect(sampleWind(field, 40, -3)).toBeNull()
  })

  it('ignores unusable rows instead of producing NaN cells', () => {
    const field = buildWindField([
      { ...MADRID, speed: Number.NaN, direction: 0 },
      { ...SEVILLA, speed: 10, direction: 90 },
    ])
    const atSevilla = sampleWind(field, SEVILLA.lat, SEVILLA.lon)!
    expect(Number.isFinite(atSevilla[0])).toBe(true)
    expect(Number.isFinite(atSevilla[1])).toBe(true)
    expect(field.vectors.some((n) => Number.isNaN(n))).toBe(false)
  })

  it('reports the newest observation time', () => {
    const field = buildWindField([
      { ...MADRID, speed: 5, direction: 0, observedAt: '2026-12-13T10:00:00Z' },
      { ...SEVILLA, speed: 5, direction: 0, observedAt: '2026-12-13T12:00:00Z' },
    ])
    expect(field.observedAt).toBe('2026-12-13T12:00:00Z')
  })

  it('uses a grid the stations actually support', () => {
    /* 0.5° over the peninsula: a few hundred cells, not a fake NWP grid. */
    const field = buildWindField([{ ...MADRID, speed: 5, direction: 0 }])
    expect(field.step).toBe(DEFAULT_STEP)
    expect(field.cols * field.rows).toBeLessThan(700)
    expect(field.cols * field.rows).toBeGreaterThan(300)
  })
})
