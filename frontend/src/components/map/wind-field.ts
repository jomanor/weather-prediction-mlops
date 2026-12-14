/**
 * Wind vector field: observations → `u,v` → an interpolated grid.
 *
 * The app has ~14 station observations, not a numerical model, so the field is
 * an **interpolation** and must be labelled as one wherever it is drawn (see
 * `layer-catalog.ts`). Two rules keep it honest and stable:
 *
 * - Interpolate the **components** (`u` east, `v` north), never the angle: a
 *   350° and a 10° wind are 20° apart, but their mean angle is 180°.
 * - Taper magnitude with distance from the nearest station, so the field fades
 *   out over empty sea instead of inventing a confident vector there.
 *
 * Meteorological convention: `wind_direction` is the direction the wind comes
 * **from** (0° = north wind blowing toward the south).
 */

/** Unit vectors per m/s are what the renderer needs; km/h matches the API. */
export interface WindStation {
  lat: number
  lon: number
  /** km/h, as reported by the API. */
  speed: number
  /** Degrees, the direction the wind comes FROM. */
  direction: number
}

/** Grid extent in degrees; the default covers the Iberian peninsula + Balearics. */
export interface WindBounds {
  west: number
  south: number
  east: number
  north: number
}

export interface WindField {
  bounds: WindBounds
  /** Grid step in degrees. */
  step: number
  cols: number
  rows: number
  /** `[u0, v0, u1, v1, …]`, km/h, row-major south→north, west→east. */
  vectors: Float32Array
  /** Per-cell 0..1 confidence (1 = at a station, 0 = beyond support). */
  confidence: Float32Array
  /** Newest observation time among the stations the field was built from. */
  observedAt: string | null
}

export const DEFAULT_BOUNDS: WindBounds = { west: -9.5, south: 35.5, east: 4, north: 44 }
/** 0.5° ≈ 42 × 55 km at 40°N: the resolution the ~14 stations actually support. */
export const DEFAULT_STEP = 0.5
/** Beyond this distance from every station the field is no longer drawn. */
export const SUPPORT_RADIUS_DEG = 4
/** Inside this distance an observation is taken at face value (no taper). */
export const SUPPORT_INNER_DEG = 1.5

/**
 * One vector, pointing **toward** where the wind goes, in km/h.
 *
 * A 0° (north) wind blows toward the south, i.e. `v = -speed`.
 */
export function toUV(speed: number, direction: number): [number, number] {
  const rad = (direction * Math.PI) / 180
  return [-speed * Math.sin(rad), -speed * Math.cos(rad)]
}

/** Great-circle-ish distance in degrees, corrected for longitude convergence. */
export function distanceDeg(lat1: number, lon1: number, lat2: number, lon2: number): number {
  const dLat = lat2 - lat1
  const dLon = (lon2 - lon1) * Math.cos((((lat1 + lat2) / 2) * Math.PI) / 180)
  return Math.hypot(dLat, dLon)
}

/** Row-major cell centres for the bounds, inclusive of both edges. */
export function gridCentres(bounds: WindBounds, step: number): { cols: number; rows: number; lat: Float64Array; lon: Float64Array } {
  const cols = Math.max(1, Math.round((bounds.east - bounds.west) / step) + 1)
  const rows = Math.max(1, Math.round((bounds.north - bounds.south) / step) + 1)
  const lat = new Float64Array(rows)
  const lon = new Float64Array(cols)
  for (let r = 0; r < rows; r += 1) lat[r] = bounds.south + r * step
  for (let c = 0; c < cols; c += 1) lon[c] = bounds.west + c * step
  return { cols, rows, lat, lon }
}

/**
 * Confidence ramp: full strength within `SUPPORT_INNER_DEG` of a station, then
 * a smoothstep to zero at `SUPPORT_RADIUS_DEG`. A station's own cell therefore
 * carries the observed vector unchanged, which is what makes the field exact
 * near real data and quiet over empty water.
 */
function taper(distance: number): number {
  if (distance >= SUPPORT_RADIUS_DEG) return 0
  if (distance <= SUPPORT_INNER_DEG) return 1
  const t = (SUPPORT_RADIUS_DEG - distance) / (SUPPORT_RADIUS_DEG - SUPPORT_INNER_DEG)
  return t * t * (3 - 2 * t)
}

/**
 * Inverse-distance-weighted field over a regular grid.
 *
 * `power = 2` (squared inverse distance) is the standard choice for sparse
 * meteorological stations: smooth, but still dominated by the nearest one.
 * Stations with a non-finite speed or direction are ignored.
 */
export function buildWindField(
  stations: readonly (WindStation & { observedAt?: string | null })[],
  bounds: WindBounds = DEFAULT_BOUNDS,
  step: number = DEFAULT_STEP,
  power = 2,
): WindField {
  const usable = stations
    .filter((s) => Number.isFinite(s.lat) && Number.isFinite(s.lon) && Number.isFinite(s.speed) && Number.isFinite(s.direction))
    .map((s) => ({ ...s, uv: toUV(s.speed, s.direction) }))

  const { cols, rows, lat, lon } = gridCentres(bounds, step)
  const vectors = new Float32Array(cols * rows * 2)
  const confidence = new Float32Array(cols * rows)

  let latest: string | null = null
  for (const station of usable) {
    if (station.observedAt && (!latest || station.observedAt > latest)) latest = station.observedAt
  }

  if (usable.length === 0) {
    return { bounds, step, cols, rows, vectors, confidence, observedAt: null }
  }

  for (let r = 0; r < rows; r += 1) {
    for (let c = 0; c < cols; c += 1) {
      const index = r * cols + c
      let weightSum = 0
      let u = 0
      let v = 0
      let nearest = Infinity

      for (const station of usable) {
        const d = distanceDeg(lat[r], lon[c], station.lat, station.lon)
        if (d < nearest) nearest = d
        /* A station exactly on the cell would divide by zero. */
        const w = 1 / Math.max(d, 1e-3) ** power
        weightSum += w
        u += station.uv[0] * w
        v += station.uv[1] * w
      }

      const fade = taper(nearest)
      confidence[index] = fade
      if (weightSum === 0 || fade === 0) continue
      vectors[index * 2] = (u / weightSum) * fade
      vectors[index * 2 + 1] = (v / weightSum) * fade
    }
  }

  return { bounds, step, cols, rows, vectors, confidence, observedAt: latest }
}

/** The four cell corners around `(lat, lon)`, in row-major field indices. */
export function cellAt(field: WindField, lat: number, lon: number): { r: number; c: number } {
  const r = Math.min(field.rows - 2, Math.max(0, Math.floor((lat - field.bounds.south) / field.step)))
  const c = Math.min(field.cols - 2, Math.max(0, Math.floor((lon - field.bounds.west) / field.step)))
  return { r, c }
}

/**
 * Bilinear sample of the field, in km/h, written into `out` (index 0 = `u`,
 * 1 = `v`). Returns `false` outside the grid or where confidence is zero
 * (the renderer then leaves the pixel empty rather than drawing a fabricated
 * direction), so a per-frame renderer can sample 1 000 particles without a
 * single allocation.
 */
export function sampleWindInto(
  field: WindField,
  lat: number,
  lon: number,
  out: Float32Array | number[],
): boolean {
  const { bounds, step, cols, vectors, confidence } = field
  if (lat < bounds.south || lat > bounds.north || lon < bounds.west || lon > bounds.east) return false

  const { r, c } = cellAt(field, lat, lon)
  const fr = Math.min(1, Math.max(0, (lat - bounds.south) / step - r))
  const fc = Math.min(1, Math.max(0, (lon - bounds.west) / step - c))

  const i00 = r * cols + c
  const i10 = i00 + 1
  const i01 = i00 + cols
  const i11 = i01 + 1

  const w00 = (1 - fr) * (1 - fc)
  const w10 = (1 - fr) * fc
  const w01 = fr * (1 - fc)
  const w11 = fr * fc

  const conf =
    confidence[i00] * w00 + confidence[i10] * w10 + confidence[i01] * w01 + confidence[i11] * w11
  if (!(conf > 0.02)) return false

  out[0] = vectors[i00 * 2] * w00 + vectors[i10 * 2] * w10 + vectors[i01 * 2] * w01 + vectors[i11 * 2] * w11
  out[1] =
    vectors[i00 * 2 + 1] * w00 +
    vectors[i10 * 2 + 1] * w10 +
    vectors[i01 * 2 + 1] * w01 +
    vectors[i11 * 2 + 1] * w11
  return true
}

/**
 * Bilinear sample of the field, in km/h. Returns `null` outside the grid or
 * where confidence is zero. The tuple-returning form is for callers that
 * sample once; the renderer uses `sampleWindInto` to stay allocation-free.
 */
export function sampleWind(field: WindField, lat: number, lon: number): [number, number] | null {
  const out = new Float32Array(2)
  return sampleWindInto(field, lat, lon, out) ? [out[0], out[1]] : null
}

/** Compact payload for the renderer: u,v per cell as a flat array. */
export function fieldToArray(field: WindField): { bounds: number[]; cols: number; rows: number; step: number; uv: number[] } {
  return {
    bounds: [field.bounds.west, field.bounds.south, field.bounds.east, field.bounds.north],
    cols: field.cols,
    rows: field.rows,
    step: field.step,
    uv: Array.from(field.vectors),
  }
}
