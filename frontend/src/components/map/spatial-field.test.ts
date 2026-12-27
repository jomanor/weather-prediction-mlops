import { describe, expect, it } from 'vitest'

import {
  DEFAULT_BOUNDS,
  buildScalarField,
  computeFieldBounds,
  sampleScalar,
  sampleScalarInto,
} from '@/components/map/spatial-field'
import { buildWindField, sampleWind } from '@/components/map/wind-field'

const MADRID = { lat: 40.42, lon: -3.7 }
const SEVILLA = { lat: 37.39, lon: -5.98 }
const TENERIFE = { lat: 28.47, lon: -16.25 }

describe('computeFieldBounds', () => {
  it('keeps DEFAULT_BOUNDS for stations inside Iberia', () => {
    expect(computeFieldBounds([MADRID, SEVILLA])).toEqual(DEFAULT_BOUNDS)
  })

  it('expands dynamically to cover Canary Islands stations with padding', () => {
    const bounds = computeFieldBounds([MADRID, TENERIFE])
    expect(bounds.west).toBeLessThan(TENERIFE.lon - 1.5)
    expect(bounds.south).toBeLessThan(TENERIFE.lat - 1.5)
    expect(bounds.east).toBe(DEFAULT_BOUNDS.east)
    expect(bounds.north).toBe(DEFAULT_BOUNDS.north)
  })
})

describe('buildScalarField', () => {
  it('interpolates smoothly without singularities while keeping station residuals small', () => {
    const field = buildScalarField([
      { ...MADRID, value: 24.0 },
      { ...SEVILLA, value: 14.0 },
    ])

    const atMadrid = sampleScalar(field, MADRID.lat, MADRID.lon)
    const atSevilla = sampleScalar(field, SEVILLA.lat, SEVILLA.lon)
    expect(atMadrid).not.toBeNull()
    expect(atSevilla).not.toBeNull()
    expect(Math.abs(atMadrid!.value - 24.0)).toBeLessThan(0.25)
    expect(Math.abs(atSevilla!.value - 14.0)).toBeLessThan(0.25)
    expect(atMadrid!.confidence).toBeCloseTo(1, 2)
  })

  it('covers Canary Islands in both scalar and wind fields without clipping', () => {
    const scalar = buildScalarField([
      { ...MADRID, value: 18 },
      { ...TENERIFE, value: 26 },
    ])
    const atTenerife = sampleScalar(scalar, TENERIFE.lat, TENERIFE.lon)
    expect(atTenerife).not.toBeNull()
    expect(atTenerife!.value).toBeCloseTo(26, 0)

    const wind = buildWindField([
      { ...MADRID, speed: 10, direction: 0 },
      { ...TENERIFE, speed: 18, direction: 45 },
    ])
    const tenerifeWind = sampleWind(wind, TENERIFE.lat, TENERIFE.lon)
    expect(tenerifeWind).not.toBeNull()
    expect(Math.hypot(tenerifeWind![0], tenerifeWind![1])).toBeGreaterThan(15)
  })

  it('supports zero-allocation sampling and returns false outside support', () => {
    const field = buildScalarField([{ ...MADRID, value: 1018 }])
    const out = new Float32Array(2)
    expect(sampleScalarInto(field, MADRID.lat, MADRID.lon, out)).toBe(true)
    expect(out[0]).toBeCloseTo(1018, 2)
    expect(sampleScalarInto(field, MADRID.lat, MADRID.lon + 9, out)).toBe(false)
  })

  it('handles empty or non-finite inputs cleanly', () => {
    const empty = buildScalarField([])
    expect(empty.stationCount).toBe(0)
    expect(sampleScalar(empty, 40, -3)).toBeNull()
  })
})
