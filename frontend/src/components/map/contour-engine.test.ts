import { describe, expect, it } from 'vitest'

import { buildContours, findSynopticExtrema, smoothChaikin } from '@/components/map/contour-engine'
import { buildScalarField, type ScalarField } from '@/components/map/spatial-field'

function syntheticField(fn: (lat: number, lon: number) => number, conf = 1): ScalarField {
  const bounds = { west: -8, south: 36, east: 2, north: 44 }
  const step = 0.5
  const cols = Math.round((bounds.east - bounds.west) / step) + 1
  const rows = Math.round((bounds.north - bounds.south) / step) + 1
  const values = new Float32Array(cols * rows)
  const confidence = new Float32Array(cols * rows)
  let min = Infinity
  let max = -Infinity
  for (let r = 0; r < rows; r += 1) {
    const lat = bounds.south + r * step
    for (let c = 0; c < cols; c += 1) {
      const lon = bounds.west + c * step
      const val = fn(lat, lon)
      values[r * cols + c] = val
      confidence[r * cols + c] = conf
      if (val < min) min = val
      if (val > max) max = val
    }
  }
  return { bounds, step, cols, rows, values, confidence, min, max, stationCount: 10 }
}

describe('buildContours', () => {
  it('extracts accurate horizontal iso-lines on a linear latitude ramp', () => {
    const field = syntheticField((lat) => 1000 + (lat - 36) * 2) // 1000..1016 hPa
    const contours = buildContours(field, { step: 2, majorEvery: 2, smoothPasses: 2 })

    expect(contours.type).toBe('FeatureCollection')
    expect(contours.features.length).toBeGreaterThanOrEqual(7)

    const line1008 = contours.features.find((feature) => feature.properties.level === 1008)
    expect(line1008).toBeDefined()
    expect(line1008?.properties.major).toBe(true)
    expect(line1008?.properties.label).toBe('1008')
    /* 1008 hPa sits at lat = 40.0°. */
    for (const [, lat] of line1008!.geometry.coordinates) {
      expect(lat).toBeCloseTo(40.0, 2)
    }
  })

  it('masks out segments where observation confidence is below threshold', () => {
    const field = syntheticField((lat) => 1000 + lat, 0.05)
    const contours = buildContours(field, { step: 2, minConfidence: 0.18 })
    expect(contours.features).toHaveLength(0)
  })

  it('handles sparse real-world station fields gracefully', () => {
    const field = buildScalarField([
      { lat: 40.42, lon: -3.7, value: 1020 },
      { lat: 43.26, lon: -2.93, value: 1012 },
      { lat: 37.39, lon: -5.98, value: 1022 },
      { lat: 41.38, lon: 2.17, value: 1014 },
    ])
    const contours = buildContours(field, { step: 2 })
    expect(contours.features.length).toBeGreaterThan(0)
  })
})

describe('smoothChaikin', () => {
  it('subdivides corners while preserving open endpoints', () => {
    const raw: Array<[number, number]> = [
      [0, 0],
      [2, 0],
      [2, 2],
    ]
    const smooth = smoothChaikin(raw, 2)
    expect(smooth.length).toBeGreaterThan(raw.length)
    expect(smooth[0]).toEqual([0, 0])
    expect(smooth[smooth.length - 1]).toEqual([2, 2])
  })
})

describe('findSynopticExtrema', () => {
  it('detects synthetic high (A) and low (B) pressure centres', () => {
    const field = syntheticField((lat, lon) => {
      const high = 6 * Math.exp(-((lat - 41.5) ** 2 + (lon + 5.5) ** 2) / 3)
      const low = -6 * Math.exp(-((lat - 38.5) ** 2 + (lon + 0.5) ** 2) / 3)
      return 1015 + high + low
    })

    const extrema = findSynopticExtrema(field)
    const high = extrema.features.find((feature) => feature.properties.kind === 'H')
    const low = extrema.features.find((feature) => feature.properties.kind === 'L')

    expect(high?.properties.code).toBe('A')
    expect(high?.geometry.coordinates[0]).toBeCloseTo(-5.5, 0)
    expect(high?.geometry.coordinates[1]).toBeCloseTo(41.5, 0)

    expect(low?.properties.code).toBe('B')
    expect(low?.geometry.coordinates[0]).toBeCloseTo(-0.5, 0)
    expect(low?.geometry.coordinates[1]).toBeCloseTo(38.5, 0)
  })
})
