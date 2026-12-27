import { describe, expect, it } from 'vitest'

import type { Aircraft, AircraftCollection } from '@/api/schemas'
import {
  MAX_EXTRAPOLATION_SECONDS,
  extrapolateAircraftSnapshot,
  extrapolatePosition,
} from '@/components/map/aircraft-extrapolator'

const BASE_AIRCRAFT: Aircraft = {
  icao24: 'abc123',
  callsign: 'IBE123',
  lat: 40.0,
  lon: -3.5,
  altitude_m: 10_000,
  velocity_ms: 200,
  heading: 0,
  on_ground: false,
}

describe('extrapolatePosition', () => {
  it('moves north at heading 0° and east at heading 90°', () => {
    const [lonN, latN] = extrapolatePosition({ ...BASE_AIRCRAFT, heading: 0 }, 10)
    expect(lonN).toBeCloseTo(-3.5, 6)
    expect(latN).toBeGreaterThan(40.01)

    const [lonE, latE] = extrapolatePosition({ ...BASE_AIRCRAFT, heading: 90 }, 10)
    expect(latE).toBeCloseTo(40.0, 6)
    expect(lonE).toBeGreaterThan(-3.48)
  })

  it('keeps on_ground aircraft completely stationary', () => {
    const pos = extrapolatePosition({ ...BASE_AIRCRAFT, on_ground: true }, 30)
    expect(pos).toEqual([-3.5, 40.0])
  })
})

describe('extrapolateAircraftSnapshot', () => {
  const collection: AircraftCollection = {
    updated_at: '2026-12-13T12:00:00Z',
    source: 'opensky',
    aircraft: [
      BASE_AIRCRAFT,
      { ...BASE_AIRCRAFT, icao24: 'gnd001', on_ground: true },
    ],
  }

  it('clamps extrapolation delta at MAX_EXTRAPOLATION_SECONDS and builds 30s wakes', () => {
    const baseMs = Date.parse(collection.updated_at)
    const atCap = extrapolateAircraftSnapshot(
      collection,
      baseMs + MAX_EXTRAPOLATION_SECONDS * 1000,
      true,
    )
    const wayPastCap = extrapolateAircraftSnapshot(collection, baseMs + 600_000, true)

    expect(atCap.points.features[0].geometry.coordinates).toEqual(
      wayPastCap.points.features[0].geometry.coordinates,
    )
    /* Only the airborne plane gets a trailing wake vector. */
    expect(atCap.trails.features).toHaveLength(1)
    const [tail, head] = atCap.trails.features[0].geometry.coordinates
    expect(head).toEqual(atCap.points.features[0].geometry.coordinates)
    expect(tail[1]).toBeLessThan(head[1])
  })

  it('disables motion extrapolation under reduced motion while retaining static heading wakes', () => {
    const baseMs = Date.parse(collection.updated_at)
    const result = extrapolateAircraftSnapshot(collection, baseMs + 30_000, false)
    expect(result.points.features[0].geometry.coordinates).toEqual([-3.5, 40.0])
    expect(result.trails.features).toHaveLength(1)
  })
})
