import type { Feature, FeatureCollection, LineString, Point } from 'geojson'

import { distanceDeg, type ScalarField } from './spatial-field'

/**
 * Pure client-side Marching Squares iso-contour & synoptic centre engine.
 *
 * Extracts vector Isobars (hPa) and Isotherms (°C) directly from a `ScalarField`,
 * masks out low-confidence ocean margins, stitches cell segments into continuous
 * polylines, and applies 2 passes of Chaikin corner-cutting subdivision so the
 * resulting GeoJSON renders on MapLibre's GPU as flowing synoptic curves at
 * 0 ms/frame JS cost.
 */

export interface ContourLineProperties {
  level: number
  label: string
  /** True on every `majorEvery`-th step (e.g. every 4 hPa for isobars). */
  major: boolean
}

export type ContourCollection = FeatureCollection<LineString, ContourLineProperties>

export interface SynopticCenterProperties {
  kind: 'H' | 'L'
  /** Spanish synoptic notation: A (Alta presión) / B (Baja presión). */
  code: 'A' | 'B'
  value: number
  label: string
}

export type SynopticCenterCollection = FeatureCollection<Point, SynopticCenterProperties>

export interface ContourOptions {
  /** Spacing between iso-lines in field units (e.g. 2 hPa or 2 °C). */
  step: number
  /** Mark every Nth step as major (default 2 -> every 4 hPa / 4 °C). */
  majorEvery?: number
  /** Minimum corner support confidence required to emit a contour segment. */
  minConfidence?: number
  /** Chaikin subdivision passes (default 2). */
  smoothPasses?: number
  /** Custom label formatter (defaults to rounded integer string). */
  formatLabel?: (level: number) => string
}

export interface ExtremaOptions {
  minConfidence?: number
  /** Minimum difference above/below local ring average to qualify as A/B. */
  minProminence?: number
  /** Minimum degree spacing between distinct centres. */
  minSeparationDeg?: number
  /** Maximum centres returned across the map. */
  maxCenters?: number
}

type Coord = [number, number]
type Segment = [Coord, Coord]

const MAX_CONTOUR_LEVELS = 40

/** Linear interpolation fraction for `level` between `a` and `b`. */
function edgeFraction(a: number, b: number, level: number): number {
  const denom = b - a
  if (Math.abs(denom) < 1e-9) return 0.5
  return Math.min(1, Math.max(0, (level - a) / denom))
}

const LAT_KEY_OFFSET = 1_000_000
const LON_KEY_OFFSET = 2_000_000
const KEY_STRIDE = 4_000_000

/** Bijective integer key (zero string allocations, safe inside IEEE-754 MAX_SAFE_INTEGER). */
function pointKey(coord: Coord): number {
  const lonInt = Math.round(coord[0] * 1e4) + LON_KEY_OFFSET
  const latInt = Math.round(coord[1] * 1e4) + LAT_KEY_OFFSET
  return lonInt * KEY_STRIDE + latInt
}

/**
 * Stitches unordered cell segments into continuous polylines (open or closed).
 * Uses numeric endpoint adjacency hashing and O(N) head/tail assembly.
 */
function stitchSegments(segments: Segment[]): Coord[][] {
  if (segments.length === 0) return []
  const used = new Uint8Array(segments.length)
  const adjacency = new Map<number, number[]>()

  const register = (key: number, idx: number) => {
    const bucket = adjacency.get(key)
    if (bucket) bucket.push(idx)
    else adjacency.set(key, [idx])
  }

  for (let i = 0; i < segments.length; i += 1) {
    register(pointKey(segments[i][0]), i)
    register(pointKey(segments[i][1]), i)
  }

  const nextUnused = (key: number): number => {
    const bucket = adjacency.get(key)
    if (!bucket) return -1
    for (let i = 0; i < bucket.length; i += 1) {
      if (!used[bucket[i]]) return bucket[i]
    }
    return -1
  }

  const lines: Coord[][] = []

  for (let start = 0; start < segments.length; start += 1) {
    if (used[start]) continue
    used[start] = 1
    const tailChain: Coord[] = [segments[start][0], segments[start][1]]

    /* Extend forward from tail in O(1) amortized push. */
    while (true) {
      const tailKey = pointKey(tailChain[tailChain.length - 1])
      const idx = nextUnused(tailKey)
      if (idx < 0) break
      used[idx] = 1
      const [a, b] = segments[idx]
      tailChain.push(pointKey(a) === tailKey ? b : a)
    }

    /* Extend backward from head in O(1) push + single O(N) reverse. */
    const headChain: Coord[] = []
    let currentHead = tailChain[0]
    while (true) {
      const headKey = pointKey(currentHead)
      const idx = nextUnused(headKey)
      if (idx < 0) break
      used[idx] = 1
      const [a, b] = segments[idx]
      currentHead = pointKey(a) === headKey ? b : a
      headChain.push(currentHead)
    }

    if (headChain.length > 0) {
      headChain.reverse()
      lines.push(headChain.concat(tailChain))
    } else {
      lines.push(tailChain)
    }
  }

  return lines
}

/**
 * Chaikin corner-cutting subdivision (0.25 / 0.75 weights).
 * Preserves open endpoints so contours reach the confidence boundary cleanly,
 * and wraps closed rings smoothly with no seam kink.
 */
export function smoothChaikin(coords: readonly Coord[], passes = 2): Coord[] {
  if (coords.length < 3 || passes <= 0) return coords.map((p) => [p[0], p[1]])
  let current: Coord[] = coords.map((p) => [p[0], p[1]])
  const closed = pointKey(current[0]) === pointKey(current[current.length - 1])

  for (let pass = 0; pass < passes; pass += 1) {
    const next: Coord[] = []
    if (closed) {
      const count = current.length - 1
      if (count < 3) break
      for (let i = 0; i < count; i += 1) {
        const p0 = current[i]
        const p1 = current[(i + 1) % count]
        next.push([0.75 * p0[0] + 0.25 * p1[0], 0.75 * p0[1] + 0.25 * p1[1]])
        next.push([0.25 * p0[0] + 0.75 * p1[0], 0.25 * p0[1] + 0.75 * p1[1]])
      }
      next.push([next[0][0], next[0][1]])
    } else {
      next.push(current[0])
      for (let i = 0; i < current.length - 1; i += 1) {
        const p0 = current[i]
        const p1 = current[i + 1]
        next.push([0.75 * p0[0] + 0.25 * p1[0], 0.75 * p0[1] + 0.25 * p1[1]])
        next.push([0.25 * p0[0] + 0.75 * p1[0], 0.25 * p0[1] + 0.75 * p1[1]])
      }
      next.push(current[current.length - 1])
    }
    current = next
  }

  return current
}

/**
 * Marching Squares extraction for a `ScalarField`.
 *
 * Edge numbering inside each grid cell `(r, c)`:
 * - `0`: bottom edge `(r, c) -> (r, c+1)`
 * - `1`: right edge  `(r, c+1) -> (r+1, c+1)`
 * - `2`: top edge    `(r+1, c) -> (r+1, c+1)`
 * - `3`: left edge   `(r, c) -> (r+1, c)`
 *
 * Bit mask: bit0 = BL `(r,c)`, bit1 = BR `(r,c+1)`, bit2 = TR `(r+1,c+1)`, bit3 = TL `(r+1,c)`.
 */
const MS_TABLE: ReadonlyArray<ReadonlyArray<readonly [number, number]>> = [
  [], // 0
  [[3, 0]], // 1
  [[0, 1]], // 2
  [[3, 1]], // 3
  [[1, 2]], // 4
  [[3, 2], [0, 1]], // 5 (saddle resolved below)
  [[0, 2]], // 6
  [[3, 2]], // 7
  [[2, 3]], // 8
  [[2, 0]], // 9
  [[0, 3], [1, 2]], // 10 (saddle resolved below)
  [[2, 1]], // 11
  [[1, 3]], // 12
  [[1, 0]], // 13
  [[0, 3]], // 14
  [], // 15
]

export function buildContours(field: ScalarField, options: ContourOptions): ContourCollection {
  const step = options.step
  if (
    field.stationCount === 0 ||
    field.cols < 2 ||
    field.rows < 2 ||
    !(step > 0) ||
    !Number.isFinite(field.min) ||
    !Number.isFinite(field.max)
  ) {
    return { type: 'FeatureCollection', features: [] }
  }

  const majorEvery = options.majorEvery ?? 2
  const minConfidence = options.minConfidence ?? 0.18
  const smoothPasses = options.smoothPasses ?? 1
  const formatLabel = options.formatLabel ?? ((level: number) => String(Math.round(level)))

  const firstLevel = Math.ceil(field.min / step) * step
  const lastLevel = Math.floor(field.max / step) * step
  if (firstLevel > lastLevel) {
    return { type: 'FeatureCollection', features: [] }
  }

  const levels: number[] = []
  for (let level = firstLevel; level <= lastLevel + step * 1e-6 && levels.length < MAX_CONTOUR_LEVELS; level += step) {
    levels.push(Math.round(level * 1000) / 1000)
  }

  const { cols, rows, bounds, step: gridStep, values, confidence } = field
  const features: Array<Feature<LineString, ContourLineProperties>> = []

  for (const level of levels) {
    const segments: Segment[] = []

    for (let r = 0; r < rows - 1; r += 1) {
      const lat0 = bounds.south + r * gridStep
      const lat1 = lat0 + gridStep
      for (let c = 0; c < cols - 1; c += 1) {
        const i00 = r * cols + c
        const i10 = i00 + 1
        const i01 = i00 + cols
        const i11 = i01 + 1

        if (
          confidence[i00] < minConfidence ||
          confidence[i10] < minConfidence ||
          confidence[i01] < minConfidence ||
          confidence[i11] < minConfidence
        ) {
          continue
        }

        const v00 = values[i00]
        const v10 = values[i10]
        const v11 = values[i11]
        const v01 = values[i01]

        const mask =
          (v00 >= level ? 1 : 0) |
          (v10 >= level ? 2 : 0) |
          (v11 >= level ? 4 : 0) |
          (v01 >= level ? 8 : 0)

        if (mask === 0 || mask === 15) continue

        let pairs = MS_TABLE[mask]
        /* Disambiguate saddle cells using the bilinear centre value. */
        if (mask === 5 || mask === 10) {
          const centre = 0.25 * (v00 + v10 + v11 + v01)
          const highCentre = centre >= level
          if (mask === 5) pairs = highCentre ? [[3, 2], [0, 1]] : [[3, 0], [1, 2]]
          else pairs = highCentre ? [[0, 3], [1, 2]] : [[0, 1], [2, 3]]
        }

        const lon0 = bounds.west + c * gridStep
        const lon1 = lon0 + gridStep

        const edgePoint = (edge: number): Coord => {
          if (edge === 0) return [lon0 + edgeFraction(v00, v10, level) * gridStep, lat0]
          if (edge === 1) return [lon1, lat0 + edgeFraction(v10, v11, level) * gridStep]
          if (edge === 2) return [lon0 + edgeFraction(v01, v11, level) * gridStep, lat1]
          return [lon0, lat0 + edgeFraction(v00, v01, level) * gridStep]
        }

        for (let p = 0; p < pairs.length; p += 1) {
          const [e1, e2] = pairs[p]
          segments.push([edgePoint(e1), edgePoint(e2)])
        }
      }
    }

    const lines = stitchSegments(segments)
    const stepIndex = Math.round(level / step)
    const major = majorEvery > 0 && Math.abs(stepIndex) % majorEvery === 0
    const label = formatLabel(level)

    for (const raw of lines) {
      if (raw.length < 2) continue
      const smoothed = smoothChaikin(raw, smoothPasses)
      features.push({
        type: 'Feature',
        geometry: { type: 'LineString', coordinates: smoothed },
        properties: { level, label, major },
      })
    }
  }

  return { type: 'FeatureCollection', features }
}

/**
 * Finds local synoptic pressure highs (`A`) and lows (`B`) inside well-supported
 * interior cells so the map can render subtle ECMWF-style pressure centre marks.
 */
export function findSynopticExtrema(
  field: ScalarField,
  options: ExtremaOptions = {},
): SynopticCenterCollection {
  if (field.stationCount < 3 || field.cols < 5 || field.rows < 5) {
    return { type: 'FeatureCollection', features: [] }
  }

  const minConfidence = options.minConfidence ?? 0.72
  const minProminence = options.minProminence ?? 0.6
  const minSeparationDeg = options.minSeparationDeg ?? 2.5
  const maxCenters = options.maxCenters ?? 6

  const { cols, rows, bounds, step, values, confidence } = field
  const candidates: Array<{
    kind: 'H' | 'L'
    lat: number
    lon: number
    value: number
    prominence: number
  }> = []

  for (let r = 2; r < rows - 2; r += 1) {
    for (let c = 2; c < cols - 2; c += 1) {
      const idx = r * cols + c
      if (confidence[idx] < minConfidence) continue
      const center = values[idx]

      let isMax = true
      let isMin = true
      for (let dr = -1; dr <= 1; dr += 1) {
        for (let dc = -1; dc <= 1; dc += 1) {
          if (dr === 0 && dc === 0) continue
          const neighbor = values[(r + dr) * cols + (c + dc)]
          if (neighbor >= center) isMax = false
          if (neighbor <= center) isMin = false
        }
      }
      if (!isMax && !isMin) continue

      /* Measure prominence against the 5x5 outer ring. */
      let ringSum = 0
      let ringCount = 0
      for (let dr = -2; dr <= 2; dr += 1) {
        for (let dc = -2; dc <= 2; dc += 1) {
          if (Math.abs(dr) < 2 && Math.abs(dc) < 2) continue
          const ni = (r + dr) * cols + (c + dc)
          if (confidence[ni] < 0.25) continue
          ringSum += values[ni]
          ringCount += 1
        }
      }
      if (ringCount < 8) continue
      const ringMean = ringSum / ringCount
      const prominence = isMax ? center - ringMean : ringMean - center
      if (prominence < minProminence) continue

      candidates.push({
        kind: isMax ? 'H' : 'L',
        lat: bounds.south + r * step,
        lon: bounds.west + c * step,
        value: center,
        prominence,
      })
    }
  }

  candidates.sort((a, b) => b.prominence - a.prominence)

  const accepted: typeof candidates = []
  for (const candidate of candidates) {
    if (accepted.length >= maxCenters) break
    const tooClose = accepted.some(
      (existing) => distanceDeg(existing.lat, existing.lon, candidate.lat, candidate.lon) < minSeparationDeg,
    )
    if (!tooClose) accepted.push(candidate)
  }

  return {
    type: 'FeatureCollection',
    features: accepted.map((entry) => ({
      type: 'Feature',
      geometry: { type: 'Point', coordinates: [entry.lon, entry.lat] },
      properties: {
        kind: entry.kind,
        code: entry.kind === 'H' ? 'A' : 'B',
        value: Math.round(entry.value * 10) / 10,
        label: `${entry.kind === 'H' ? 'A' : 'B'}\n${Math.round(entry.value)}`,
      },
    })),
  }
}
