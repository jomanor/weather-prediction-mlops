import { describe, expect, it } from 'vitest'

import {
  FLOATS_PER_VERTEX,
  TRAIL_LEN,
  VERTICES_PER_SEGMENT,
  WindAdvectionEngine,
  latToMercatorY,
  lifeAlpha,
  lonToMercatorX,
  rk2StepInto,
  zoomAdvectionScale,
} from '@/components/map/wind-advection'
import { buildWindField, type WindField } from '@/components/map/wind-field'

function rotationalVortexField(): WindField {
  const bounds = { west: -8, south: 36, east: 2, north: 44 }
  const step = 0.5
  const cols = Math.round((bounds.east - bounds.west) / step) + 1
  const rows = Math.round((bounds.north - bounds.south) / step) + 1
  const vectors = new Float32Array(cols * rows * 2)
  const confidence = new Float32Array(cols * rows)
  const centerLat = 40
  const centerLon = -3
  for (let r = 0; r < rows; r += 1) {
    const lat = bounds.south + r * step
    for (let c = 0; c < cols; c += 1) {
      const lon = bounds.west + c * step
      const idx = r * cols + c
      confidence[idx] = 1
      /* Counter-clockwise solid-body rotation around (-3, 40). */
      const dx = lon - centerLon
      const dy = lat - centerLat
      vectors[idx * 2] = -dy * 12
      vectors[idx * 2 + 1] = dx * 12
    }
  }
  return { bounds, step, cols, rows, vectors, confidence, observedAt: null }
}

describe('wind-advection RK2 physics & Mercator projection', () => {
  it('projects Spain coordinates cleanly into [0..1] Web Mercator space', () => {
    expect(lonToMercatorX(0)).toBeCloseTo(0.5, 6)
    expect(lonToMercatorX(-3.7)).toBeCloseTo((-3.7 + 180) / 360, 6)
    expect(latToMercatorY(0)).toBeCloseTo(0.5, 6)
    /* Northern hemisphere sits in the upper half (y < 0.5). */
    expect(latToMercatorY(40.4)).toBeLessThan(0.4)
    expect(latToMercatorY(40.4)).toBeGreaterThan(0.35)
  })

  it('keeps RK2 midpoint trajectory much closer to a circular vortex than 1st-order Euler', () => {
    const vortex = rotationalVortexField()
    const k1 = new Float32Array(2)
    const k2 = new Float32Array(2)
    const out = new Float32Array(3)

    let rkLat = 40
    let rkLon = -1 // radius 2 deg east of (-3, 40)
    let euLat = 40
    let euLon = -1
    const dt = 0.08
    const scale = 30

    for (let step = 0; step < 30; step += 1) {
      expect(rk2StepInto(vortex, rkLat, rkLon, dt, scale, k1, k2, out)).toBe(true)
      rkLon = out[0]
      rkLat = out[1]

      /* 1st-order Euler comparison on the same field. */
      const dx = euLon - -3
      const dy = euLat - 40
      const u = -dy * 12
      const v = dx * 12
      const cosLat = Math.cos((euLat * Math.PI) / 180)
      euLon += (u * dt * scale) / (111.32 * cosLat)
      euLat += (v * dt * scale) / 110.57
    }

    const rkRadiusErr = Math.abs(Math.hypot(rkLon - -3, rkLat - 40) - 2)
    const euRadiusErr = Math.abs(Math.hypot(euLon - -3, euLat - 40) - 2)
    expect(rkRadiusErr).toBeLessThan(euRadiusErr)
  })

  it('fades lifecycle alpha smoothly to 0 at birth and death', () => {
    expect(lifeAlpha(0, 10)).toBe(0)
    expect(lifeAlpha(10, 10)).toBe(0)
    expect(lifeAlpha(0.3, 10)).toBeGreaterThan(0)
    expect(lifeAlpha(0.3, 10)).toBeLessThan(1)
    expect(lifeAlpha(5, 10)).toBe(1)
    expect(lifeAlpha(9.7, 10)).toBeGreaterThan(0)
    expect(lifeAlpha(9.7, 10)).toBeLessThan(1)
  })

  it('advects ring-buffer trails, wraps cleanly and packs finite VBO vertices', () => {
    const field = buildWindField([
      { lat: 40.42, lon: -3.7, speed: 14, direction: 225 },
      { lat: 37.39, lon: -5.98, speed: 10, direction: 210 },
      { lat: 41.38, lon: 2.17, speed: 16, direction: 240 },
    ])
    const engine = new WindAdvectionEngine(64, TRAIL_LEN)
    const vbo = new Float32Array(engine.maxVertices * FLOATS_PER_VERTEX)
    const indices = engine.buildIndexBuffer()
    expect(indices.length).toBe(engine.maxSegments * 6)
    expect(engine.maxVertices).toBeLessThan(65_535)

    engine.reset(field)
    /* Advance more than TRAIL_LEN frames to exercise ring-buffer wraparound. */
    for (let frame = 0; frame < TRAIL_LEN + 6; frame += 1) {
      engine.step(field, 0.016, 5.2)
    }

    const segments = engine.packRibbonVertices(vbo)
    expect(segments).toBeGreaterThan(100)
    const usedFloats = segments * VERTICES_PER_SEGMENT * FLOATS_PER_VERTEX
    for (let i = 0; i < usedFloats; i += 1) {
      expect(Number.isFinite(vbo[i])).toBe(true)
    }
  })

  it('scales advection smoothly from macro z5 down to street-level z15-z18 without high-zoom streaks', () => {
    const z5 = zoomAdvectionScale(5.2)
    const z10 = zoomAdvectionScale(10)
    const z15 = zoomAdvectionScale(15)
    const z18 = zoomAdvectionScale(18)

    expect(z5).toBeCloseTo(20, 2)
    expect(z10).toBeLessThan(z5 * 0.1)
    /* At z15 (street block ~1.8 km wide), scale stays calm (~0.035), never clamped at 2.0! */
    expect(z15).toBeGreaterThan(0.01)
    expect(z15).toBeLessThan(0.08)
    expect(z18).toBeLessThan(z15)
    expect(z18).toBeGreaterThanOrEqual(20 * 0.00045)
  })

  it('preintegrates deterministic curved streamlines for reduced motion', () => {
    const field = buildWindField([
      { lat: 40.42, lon: -3.7, speed: 12, direction: 180 },
      { lat: 43.26, lon: -2.93, speed: 18, direction: 270 },
    ])
    const engine = new WindAdvectionEngine(48, TRAIL_LEN)
    const vbo = new Float32Array(engine.maxVertices * FLOATS_PER_VERTEX)
    engine.preintegrateStatic(field, 5.2)
    const segments = engine.packRibbonVertices(vbo)
    expect(segments).toBeGreaterThan(40)
  })
})
