import { describe, expect, it } from 'vitest'

import {
  URBAN_GRID_SIZE,
  clearUrbanWindGrid,
  createUrbanWindGrid,
  populateUrbanWindGrid,
  sampleDeflectedWindInto,
  sampleUrbanSdf,
  urbanBlendWeight,
  type UrbanBuildingFeatureLike,
} from '@/components/map/urban-wind-grid'
import { buildWindField } from '@/components/map/wind-field'

const VIEWPORT = { west: -3.71, south: 40.415, east: -3.7, north: 40.425 }

function rectBuilding(
  west: number,
  south: number,
  east: number,
  north: number,
  height = 50,
): UrbanBuildingFeatureLike {
  return {
    geometry: {
      type: 'Polygon',
      coordinates: [
        [
          [west, south],
          [east, south],
          [east, north],
          [west, north],
          [west, south],
        ],
      ],
    },
    properties: { render_height: height },
  }
}

describe('urban-wind-grid obstacle rasterizer & SDF deflection', () => {
  it('rasterizes building polygons into negative interior SDF and positive open street SDF', () => {
    const grid = createUrbanWindGrid()
    expect(grid.size).toBe(URBAN_GRID_SIZE)

    /* Two parallel blocks separated by an E-W street canyon around lat = 40.420. */
    const features = [
      rectBuilding(-3.7065, 40.4175, -3.7035, 40.4196, 48),
      rectBuilding(-3.7065, 40.4204, -3.7035, 40.4225, 64),
    ]
    expect(populateUrbanWindGrid(grid, features, VIEWPORT)).toBe(true)
    expect(grid.active).toBe(true)
    expect(grid.buildingCount).toBe(2)

    /* Center of south building -> strictly negative SDF. */
    const insideSdf = sampleUrbanSdf(grid, 40.4185, -3.705)
    expect(insideSdf).not.toBeNull()
    expect(insideSdf!).toBeLessThan(-1)

    /* Open street corridor between the two blocks -> positive SDF & Venturi boost > 1. */
    const canyonSdf = sampleUrbanSdf(grid, 40.42, -3.705)
    expect(canyonSdf).not.toBeNull()
    expect(canyonSdf!).toBeGreaterThan(0)

    let maxVenturi = 1
    for (let i = 0; i < grid.venturi.length; i += 1) {
      if (grid.venturi[i] > maxVenturi) maxVenturi = grid.venturi[i]
    }
    expect(maxVenturi).toBeGreaterThan(1.05)
    expect(maxVenturi).toBeLessThanOrEqual(1.55)

    clearUrbanWindGrid(grid)
    expect(grid.active).toBe(false)
    expect(sampleUrbanSdf(grid, 40.42, -3.705)).toBeNull()
  })

  it('deflects windward flow tangentially around a skyscraper and triggers reseed deep inside', () => {
    const grid = createUrbanWindGrid()
    const tower = rectBuilding(-3.706, 40.4185, -3.704, 40.4215, 72)
    expect(populateUrbanWindGrid(grid, [tower], VIEWPORT)).toBe(true)

    /* Uniform westerly wind blowing due east (from 270 deg -> u > 0, v = 0). */
    const field = buildWindField([
      { lat: 40.42, lon: -3.705, speed: 18, direction: 270 },
      { lat: 40.42, lon: -3.65, speed: 18, direction: 270 },
    ])

    const out = new Float32Array(2)
    /* Deep inside tower footprint -> returns false so particle reseeds in open air. */
    expect(sampleDeflectedWindInto(field, grid, 1, 40.42, -3.705, 1.2, out)).toBe(false)

    /* Just upwind (west) of the tower's north-west face: deflected northward (v > 0). */
    expect(sampleDeflectedWindInto(field, grid, 1, 40.4214, -3.7062, 1.2, out)).toBe(true)
    expect(Math.abs(out[1])).toBeGreaterThan(1.0)

    /* Leeward wake directly behind the east facade stays finite and exhibits time-varying curl. */
    const wakeT0 = new Float32Array(2)
    const wakeT1 = new Float32Array(2)
    expect(sampleDeflectedWindInto(field, grid, 1, 40.42, -3.70385, 0.2, wakeT0)).toBe(true)
    expect(sampleDeflectedWindInto(field, grid, 1, 40.42, -3.70385, 1.8, wakeT1)).toBe(true)
    expect(Number.isFinite(wakeT0[0])).toBe(true)
    expect(Math.hypot(wakeT1[0] - wakeT0[0], wakeT1[1] - wakeT0[1])).toBeGreaterThan(0.5)
  })

  it('blends macro <-> urban weight smoothly across z13.2..z14.2', () => {
    expect(urbanBlendWeight(12)).toBe(0)
    expect(urbanBlendWeight(13.2)).toBe(0)
    expect(urbanBlendWeight(13.7)).toBeCloseTo(0.5, 4)
    expect(urbanBlendWeight(14.2)).toBe(1)
    expect(urbanBlendWeight(16)).toBe(1)
    expect(urbanBlendWeight(Number.NaN)).toBe(0)
  })

  it('rejects NaN and non-finite bounds or coordinates cleanly without bypassing bounds checks', () => {
    const grid = createUrbanWindGrid()
    const tower = rectBuilding(-3.706, 40.4185, -3.704, 40.4215, 72)

    /* Non-finite viewport bounds fail safely and keep grid inactive. */
    expect(
      populateUrbanWindGrid(grid, [tower], {
        west: Number.NaN,
        south: 40.415,
        east: -3.7,
        north: 40.425,
      }),
    ).toBe(false)
    expect(grid.active).toBe(false)

    /* Non-finite polygon vertices are skipped safely without corrupting occupancy. */
    const badPoly: UrbanBuildingFeatureLike = {
      geometry: {
        type: 'Polygon',
        coordinates: [
          [
            [Number.NaN, 40.418],
            [-3.704, Number.POSITIVE_INFINITY],
            [-3.704, 40.421],
          ],
        ],
      },
    }
    expect(populateUrbanWindGrid(grid, [badPoly], VIEWPORT)).toBe(false)
    expect(grid.active).toBe(false)

    /* Active grid must return null for NaN/Infinity point queries instead of indexing cell 0. */
    expect(populateUrbanWindGrid(grid, [tower], VIEWPORT)).toBe(true)
    expect(sampleUrbanSdf(grid, Number.NaN, -3.705)).toBeNull()
    expect(sampleUrbanSdf(grid, 40.42, Number.NaN)).toBeNull()
    expect(sampleUrbanSdf(grid, Number.POSITIVE_INFINITY, -3.705)).toBeNull()

    const field = buildWindField([
      { lat: 40.42, lon: -3.705, speed: 18, direction: 270 },
      { lat: 40.42, lon: -3.65, speed: 18, direction: 270 },
    ])
    const out = new Float32Array(2)
    expect(sampleDeflectedWindInto(field, grid, 1, Number.NaN, -3.705, 1, out)).toBe(false)
    expect(sampleDeflectedWindInto(field, grid, 1, 40.42, Number.NaN, 1, out)).toBe(false)
    expect(sampleDeflectedWindInto(field, grid, 1, 40.42, -3.70385, Number.NaN, out)).toBe(true)
    expect(Number.isFinite(out[0]) && Number.isFinite(out[1])).toBe(true)
  })
})
