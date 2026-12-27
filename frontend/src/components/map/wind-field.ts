import {
  DEFAULT_BOUNDS,
  SUPPORT_INNER_DEG,
  SUPPORT_RADIUS_DEG,
  computeFieldBounds,
  distanceDeg,
  gridCentres,
  supportTaper,
  type FieldBounds,
} from './spatial-field'

/**
 * Wind vector field: observations -> `u,v` -> softened Barnes/IDW grid.
 *
 * The app has ~14 station observations, not a numerical model, so the field is
 * an **interpolation** and is labelled as one wherever it is drawn (see
 * `layer-catalog.ts`). Three rules keep it honest and smooth:
 *
 * - Interpolate the **components** (`u` east, `v` north), never the angle: a
 *   350° and a 10° wind are 20° apart, but their mean angle is 180°.
 * - Soften the distance kernel (`hypot(d, WIND_SMOOTHING_DEG)`) so adjacent
 *   stations produce smooth synoptic curves instead of bull's-eye singularities.
 * - Taper magnitude with distance from the nearest station, so the field fades
 *   out over empty sea instead of inventing a confident vector there.
 *
 * Meteorological convention: `wind_direction` is the direction the wind comes
 * **from** (0° = north wind blowing toward the south).
 */

export { DEFAULT_BOUNDS, SUPPORT_INNER_DEG, SUPPORT_RADIUS_DEG, distanceDeg, gridCentres }

/** Unit vectors per m/s are what the renderer needs; km/h matches the API. */
export interface WindStation {
  lat: number
  lon: number
  /** km/h, as reported by the API. */
  speed: number
  /** Degrees, the direction the wind comes FROM. */
  direction: number
}

/** Grid extent in degrees; expands dynamically to cover Canary Islands too. */
export type WindBounds = FieldBounds

export interface WindField {
  bounds: WindBounds
  /** Grid step in degrees. */
  step: number
  cols: number
  rows: number
  /** `[u0, v0, u1, v1, …]`, km/h, row-major south->north, west->east. */
  vectors: Float32Array
  /** Per-cell 0..1 confidence (1 = at a station, 0 = beyond support). */
  confidence: Float32Array
  /** Newest observation time among the stations the field was built from. */
  observedAt: string | null
}

/** 0.5° ≈ 42 x 55 km at 40°N: the resolution the ~14 stations actually support. */
export const DEFAULT_STEP = 0.5
/** Softening radius in degrees to eliminate IDW pinwheel singularities. */
const WIND_SMOOTHING_DEG = 0.28

/**
 * One vector, pointing **toward** where the wind goes, in km/h.
 *
 * A 0° (north) wind blows toward the south, i.e. `v = -speed`.
 */
export function toUV(speed: number, direction: number): [number, number] {
  const rad = (direction * Math.PI) / 180
  return [-speed * Math.sin(rad), -speed * Math.cos(rad)]
}

/**
 * Softened inverse-distance-weighted wind field over a regular grid.
 *
 * When `bounds` is omitted, dynamic bounds expand automatically from
 * `DEFAULT_BOUNDS` to encompass out-of-Iberia stations (such as Canary Islands).
 * Stations with a non-finite speed or direction are ignored.
 */
export function buildWindField(
  stations: readonly (WindStation & { observedAt?: string | null })[],
  bounds?: WindBounds,
  step: number = DEFAULT_STEP,
  power = 2,
): WindField {
  const usable = stations
    .filter(
      (s) =>
        Number.isFinite(s.lat) &&
        Number.isFinite(s.lon) &&
        Number.isFinite(s.speed) &&
        Number.isFinite(s.direction),
    )
    .map((s) => ({ ...s, uv: toUV(s.speed, s.direction) }))

  const effectiveBounds = bounds ?? computeFieldBounds(usable)
  const { cols, rows, lat, lon } = gridCentres(effectiveBounds, step)
  const vectors = new Float32Array(cols * rows * 2)
  const confidence = new Float32Array(cols * rows)

  let latest: string | null = null
  for (const station of usable) {
    if (station.observedAt && (!latest || station.observedAt > latest)) latest = station.observedAt
  }

  if (usable.length === 0) {
    return { bounds: effectiveBounds, step, cols, rows, vectors, confidence, observedAt: null }
  }

  const n = usable.length
  const sLat = new Float64Array(n)
  const sLon = new Float64Array(n)
  const sU = new Float64Array(n)
  const sV = new Float64Array(n)
  for (let i = 0; i < n; i += 1) {
    const station = usable[i]
    sLat[i] = station.lat
    sLon[i] = station.lon
    sU[i] = station.uv[0]
    sV[i] = station.uv[1]
  }

  const smoothSq = WIND_SMOOTHING_DEG * WIND_SMOOTHING_DEG
  const isQuadratic = power === 2
  const halfPower = power * 0.5
  const deg2rad = Math.PI / 180

  for (let r = 0; r < rows; r += 1) {
    const cellLat = lat[r]
    const cosLat = Math.cos(cellLat * deg2rad)
    const rowOffset = r * cols
    for (let c = 0; c < cols; c += 1) {
      const cellLon = lon[c]
      const index = rowOffset + c
      let weightSum = 0
      let u = 0
      let v = 0
      let nearestSq = Infinity

      for (let i = 0; i < n; i += 1) {
        const dLat = sLat[i] - cellLat
        const dLon = (sLon[i] - cellLon) * cosLat
        const dSq = dLat * dLat + dLon * dLon
        if (dSq < nearestSq) nearestSq = dSq
        /* Softened Barnes/IDW denominator: smooth at station coordinates. */
        const denom = dSq + smoothSq
        const w = isQuadratic ? 1 / denom : 1 / denom ** halfPower
        weightSum += w
        u += sU[i] * w
        v += sV[i] * w
      }

      const fade = supportTaper(Math.sqrt(nearestSq))
      confidence[index] = fade
      if (weightSum === 0 || fade === 0) continue
      const invFade = fade / weightSum
      vectors[index * 2] = u * invFade
      vectors[index * 2 + 1] = v * invFade
    }
  }

  return { bounds: effectiveBounds, step, cols, rows, vectors, confidence, observedAt: latest }
}

/** The four cell corners around `(lat, lon)`, in row-major field indices. */
export function cellAt(field: WindField, lat: number, lon: number): { r: number; c: number } {
  const r = Math.min(field.rows - 2, Math.max(0, Math.floor((lat - field.bounds.south) / field.step)))
  const c = Math.min(field.cols - 2, Math.max(0, Math.floor((lon - field.bounds.west) / field.step)))
  return { r, c }
}

/**
 * Bilinear sample of the field, in km/h, written into `out` (index 0 = `u`,
 * 1 = `v`). Returns `false` outside the grid or where confidence is zero,
 * enabling per-frame advection with zero heap allocations.
 */
export function sampleWindInto(
  field: WindField,
  lat: number,
  lon: number,
  out: Float32Array | number[],
): boolean {
  const { bounds, step, cols, rows, vectors, confidence } = field
  if (
    cols < 2 ||
    rows < 2 ||
    lat < bounds.south ||
    lat > bounds.north ||
    lon < bounds.west ||
    lon > bounds.east
  ) {
    return false
  }

  /* Inline grid-cell lookup (zero { r, c } heap allocation in hot RK2 loop). */
  const invStep = 1 / step
  const fRow = (lat - bounds.south) * invStep
  const fCol = (lon - bounds.west) * invStep
  const r = fRow <= 0 ? 0 : fRow >= rows - 2 ? rows - 2 : fRow | 0
  const c = fCol <= 0 ? 0 : fCol >= cols - 2 ? cols - 2 : fCol | 0
  const fr = Math.min(1, Math.max(0, fRow - r))
  const fc = Math.min(1, Math.max(0, fCol - c))

  const i00 = r * cols + c
  const i10 = i00 + 1
  const i01 = i00 + cols
  const i11 = i01 + 1

  const w00 = (1 - fr) * (1 - fc)
  const w10 = (1 - fr) * fc
  const w01 = fr * (1 - fc)
  const w11 = fr * fc

  const conf =
    confidence[i00] * w00 +
    confidence[i10] * w10 +
    confidence[i01] * w01 +
    confidence[i11] * w11
  if (!(conf > 0.02)) return false

  out[0] =
    vectors[i00 * 2] * w00 +
    vectors[i10 * 2] * w10 +
    vectors[i01 * 2] * w01 +
    vectors[i11 * 2] * w11
  out[1] =
    vectors[i00 * 2 + 1] * w00 +
    vectors[i10 * 2 + 1] * w10 +
    vectors[i01 * 2 + 1] * w01 +
    vectors[i11 * 2 + 1] * w11
  return true
}

/**
 * Allocating convenience wrapper for one-off reads (tests, probes). The
 * renderer uses `sampleWindInto` with a reusable buffer.
 */
export function sampleWind(field: WindField, lat: number, lon: number): [number, number] | null {
  const out = [0, 0]
  return sampleWindInto(field, lat, lon, out) ? [out[0], out[1]] : null
}

/** Compact payload for serialisation: u,v per cell as a flat array. */
export function fieldToArray(field: WindField): {
  bounds: number[]
  cols: number
  rows: number
  step: number
  uv: number[]
} {
  return {
    bounds: [field.bounds.west, field.bounds.south, field.bounds.east, field.bounds.north],
    cols: field.cols,
    rows: field.rows,
    step: field.step,
    uv: Array.from(field.vectors),
  }
}
