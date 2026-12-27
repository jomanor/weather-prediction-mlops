import { MAP_WIND_DOMAIN } from './layer-catalog'
import {
  sampleDeflectedWindInto,
  sampleUrbanSdf,
  urbanBlendWeight,
  type UrbanWindGrid,
} from './urban-wind-grid'
import { sampleWindInto, type WindBounds, type WindField } from './wind-field'

/**
 * Pure, zero-allocation Structure-of-Arrays (SoA) RK2 midpoint wind advection
 * engine with ring-buffer Mercator trails.
 *
 * Designed to run inside MapLibre's native WebGL render pass (`wind-gl-layer.ts`)
 * at 60/120 fps (< 1 ms CPU per frame) with zero `map.project()` calls and zero
 * per-frame heap allocations. Under reduced motion, `preintegrateStatic()`
 * builds one deterministic curved streamline frame with zero animation loop.
 */

export const TRAIL_LEN = 10
export const FLOATS_PER_VERTEX = 8
export const VERTICES_PER_SEGMENT = 4
export const INDICES_PER_SEGMENT = 6

const KM_PER_DEG_LAT = 110.57
const KM_PER_DEG_LON = 111.32
/** Visual speed scaling at national zoom (~z5.2). */
const ADVECTION_BASE = 20
const MIN_AGE_SECONDS = 6
const MAX_AGE_SECONDS = 13
const FADE_IN_SECONDS = 0.65
const FADE_OUT_SECONDS = 1.15
const MAX_LAT = 85.05112878
const PI = Math.PI

/** Convert longitude `[-180..180]` to MapLibre Web Mercator `x` in `[0..1]`. */
export function lonToMercatorX(lon: number): number {
  return (lon + 180) / 360
}

/** Convert latitude `[-85..85]` to MapLibre Web Mercator `y` in `[0..1]` (north = 0). */
export function latToMercatorY(lat: number): number {
  const clamped = Math.max(-MAX_LAT, Math.min(MAX_LAT, lat))
  const sin = Math.sin((clamped * PI) / 180)
  const y = 0.5 - (0.25 * Math.log((1 + sin) / (1 - sin))) / PI
  return Math.max(0, Math.min(1, y))
}

/**
 * Zoom-adaptive geographic advection factor across `z4..z18`:
 * maintains a natural ~55-95 CSS px/s flow from Iberian macro zoom all the way
 * down to a single 3D Madrid/Barcelona street canyon (no high-zoom streaking).
 */
export function zoomAdvectionScale(zoom: number): number {
  const raw = Math.pow(2, 5.2 - zoom)
  /* Gentle 1.0 -> 1.65 speed boost in urban canyons so deflection curves read vividly. */
  const urbanT = Math.max(0, Math.min(1, (zoom - 13.0) / 2.2))
  const urbanBoost = 1 + 0.65 * urbanT * urbanT * (3 - 2 * urbanT)
  return ADVECTION_BASE * Math.max(0.00045, Math.min(2.4, raw * urbanBoost))
}

/** Lifecycle fade envelope `[0..1]`: zero at birth and death so reseeds never pop. */
export function lifeAlpha(age: number, maxAge: number): number {
  if (age <= 0 || age >= maxAge || maxAge <= 0) return 0
  const fadeIn = Math.min(1, age / FADE_IN_SECONDS)
  const fadeOut = Math.min(1, (maxAge - age) / FADE_OUT_SECONDS)
  return Math.min(fadeIn, fadeOut)
}

/** Normalised wind speed in `[0..1]` against `MAP_WIND_DOMAIN`. */
export function speedNorm(speedKmh: number): number {
  const [min, max] = MAP_WIND_DOMAIN
  if (!(max > min)) return 0
  return Math.max(0, Math.min(1, (speedKmh - min) / (max - min)))
}

/**
 * Single 2nd-order Runge-Kutta (midpoint) geographic advection step.
 * Writes `[nextLon, nextLat, speedKmh]` into `out` and returns `false` if the
 * particle leaves field support. Zero heap allocations.
 */
export function rk2StepInto(
  field: WindField,
  lat: number,
  lon: number,
  dtSeconds: number,
  scale: number,
  k1: Float32Array,
  k2: Float32Array,
  out: Float32Array,
  urban: UrbanWindGrid | null = null,
  urbanWeight = 0,
  timeSec = 0,
): boolean {
  const ok1 =
    urban && urbanWeight > 0.01
      ? sampleDeflectedWindInto(field, urban, urbanWeight, lat, lon, timeSec, k1)
      : sampleWindInto(field, lat, lon, k1)
  if (!ok1) return false
  const s1 = Math.hypot(k1[0], k1[1])
  if (s1 < 0.05) return false

  const cos1 = Math.max(0.15, Math.cos((lat * PI) / 180))
  const dLon1 = (k1[0] * dtSeconds * scale) / (KM_PER_DEG_LON * cos1)
  const dLat1 = (k1[1] * dtSeconds * scale) / KM_PER_DEG_LAT

  const midLon = lon + 0.5 * dLon1
  const midLat = Math.max(-MAX_LAT, Math.min(MAX_LAT, lat + 0.5 * dLat1))

  const ok2 =
    urban && urbanWeight > 0.01
      ? sampleDeflectedWindInto(field, urban, urbanWeight, midLat, midLon, timeSec, k2)
      : sampleWindInto(field, midLat, midLon, k2)

  if (!ok2) {
    /* Fall back cleanly to k1 right at the support boundary or building face. */
    out[0] = lon + dLon1
    out[1] = Math.max(-MAX_LAT, Math.min(MAX_LAT, lat + dLat1))
    out[2] = s1
    return true
  }

  const cos2 = Math.max(0.15, Math.cos((midLat * PI) / 180))
  const dLon2 = (k2[0] * dtSeconds * scale) / (KM_PER_DEG_LON * cos2)
  const dLat2 = (k2[1] * dtSeconds * scale) / KM_PER_DEG_LAT

  out[0] = lon + dLon2
  out[1] = Math.max(-MAX_LAT, Math.min(MAX_LAT, lat + dLat2))
  out[2] = Math.hypot(k2[0], k2[1])
  return true
}

/** Deterministic PRNG (Mulberry32) so static reduced-motion streamlines are stable. */
function mulberry32(seed: number): () => number {
  let state = seed >>> 0
  return () => {
    state = (state + 0x6d2b79f5) >>> 0
    let t = Math.imul(state ^ (state >>> 15), 1 | state)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

export class WindAdvectionEngine {
  readonly count: number
  readonly trailLen: number
  readonly maxSegments: number
  readonly maxVertices: number

  readonly histX: Float32Array
  readonly histY: Float32Array
  readonly head: Uint8Array
  readonly len: Uint8Array
  readonly lon: Float32Array
  readonly lat: Float32Array
  readonly age: Float32Array
  readonly maxAge: Float32Array
  readonly speed: Float32Array

  /* Reusable scratch buffers: zero allocation inside `step()`. */
  private readonly k1 = new Float32Array(2)
  private readonly k2 = new Float32Array(2)
  private readonly rkOut = new Float32Array(3)
  private readonly sampleScratch = new Float32Array(2)
  private readonly seedBounds: WindBounds = { west: -9.5, south: 35.5, east: 4, north: 44 }

  constructor(count = 550, trailLen: number = TRAIL_LEN) {
    this.count = Math.max(1, count)
    this.trailLen = Math.max(2, trailLen)
    this.maxSegments = this.count * (this.trailLen - 1)
    this.maxVertices = this.maxSegments * VERTICES_PER_SEGMENT

    this.histX = new Float32Array(this.count * this.trailLen)
    this.histY = new Float32Array(this.count * this.trailLen)
    this.head = new Uint8Array(this.count)
    this.len = new Uint8Array(this.count)
    this.lon = new Float32Array(this.count)
    this.lat = new Float32Array(this.count)
    this.age = new Float32Array(this.count)
    this.maxAge = new Float32Array(this.count)
    this.speed = new Float32Array(this.count)
  }

  /** Prebuilt static index buffer for all possible ribbon quads (fits Uint16). */
  buildIndexBuffer(): Uint16Array {
    const indices = new Uint16Array(this.maxSegments * INDICES_PER_SEGMENT)
    for (let seg = 0; seg < this.maxSegments; seg += 1) {
      const v = seg * 4
      const i = seg * 6
      indices[i] = v
      indices[i + 1] = v + 1
      indices[i + 2] = v + 2
      indices[i + 3] = v + 1
      indices[i + 4] = v + 3
      indices[i + 5] = v + 2
    }
    return indices
  }

  /** Intersect padded viewport bounds with the active field bounds. */
  private computeSeedWindow(field: WindField, viewport?: WindBounds | null): boolean {
    const fb = field.bounds
    if (!viewport) {
      this.seedBounds.west = fb.west
      this.seedBounds.south = fb.south
      this.seedBounds.east = fb.east
      this.seedBounds.north = fb.north
      return true
    }
    const padLon = (viewport.east - viewport.west) * 0.12
    const padLat = (viewport.north - viewport.south) * 0.12
    const west = Math.max(fb.west, viewport.west - padLon)
    const east = Math.min(fb.east, viewport.east + padLon)
    const south = Math.max(fb.south, viewport.south - padLat)
    const north = Math.min(fb.north, viewport.north + padLat)
    if (!(east > west) || !(north > south)) return false
    this.seedBounds.west = west
    this.seedBounds.east = east
    this.seedBounds.south = south
    this.seedBounds.north = north
    return true
  }

  /** Seed one particle inside the active window where the field has support (and outside buildings). */
  private seedParticle(
    index: number,
    field: WindField,
    rng: () => number,
    staggerAge: boolean,
    urban: UrbanWindGrid | null = null,
    urbanWeight = 0,
  ): void {
    const { west, south, east, north } = this.seedBounds
    const spanLon = east - west
    const spanLat = north - south

    let pickedLon = west + rng() * spanLon
    let pickedLat = south + rng() * spanLat
    let valid = false
    const checkBuildings = Boolean(urban && urban.active && urbanWeight > 0.35)

    /* Up to 8 rejection attempts so particles concentrate in open streets & supported land. */
    const attempts = checkBuildings ? 8 : 6
    for (let attempt = 0; attempt < attempts; attempt += 1) {
      const candLon = west + rng() * spanLon
      const candLat = south + rng() * spanLat
      if (checkBuildings) {
        const sdf = sampleUrbanSdf(urban, candLat, candLon)
        if (sdf !== null && sdf < 0.35) continue
      }
      if (sampleWindInto(field, candLat, candLon, this.sampleScratch)) {
        pickedLon = candLon
        pickedLat = candLat
        valid = true
        break
      }
    }

    this.lon[index] = pickedLon
    this.lat[index] = pickedLat
    const lifeSpan = MIN_AGE_SECONDS + rng() * (MAX_AGE_SECONDS - MIN_AGE_SECONDS)
    this.maxAge[index] = lifeSpan
    this.age[index] = staggerAge ? rng() * lifeSpan : 0
    this.speed[index] = valid ? Math.hypot(this.sampleScratch[0], this.sampleScratch[1]) : 0

    const base = index * this.trailLen
    const mx = lonToMercatorX(pickedLon)
    const my = latToMercatorY(pickedLat)
    this.histX[base] = mx
    this.histY[base] = my
    this.head[index] = 0
    this.len[index] = valid ? 1 : 0
  }

  /** Seed all particles across the active window with staggered ages. */
  reset(
    field: WindField,
    viewport?: WindBounds | null,
    rng: () => number = Math.random,
    urban: UrbanWindGrid | null = null,
    zoom = 5.2,
  ): void {
    if (!this.computeSeedWindow(field, viewport)) {
      this.len.fill(0)
      return
    }
    const weight = urban?.active ? urbanBlendWeight(zoom) : 0
    for (let i = 0; i < this.count; i += 1) {
      this.seedParticle(i, field, rng, true, urban, weight)
    }
  }

  /**
   * Advance all particles by `dtSeconds` using RK2 midpoint integration.
   * Existing ribbons stay geographically locked during pan/zoom; only expired
   * or out-of-window particles softly reseed at `len = 1` and fade in smoothly.
   */
  step(
    field: WindField,
    dtSeconds: number,
    zoom: number,
    viewport?: WindBounds | null,
    rng: () => number = Math.random,
    urban: UrbanWindGrid | null = null,
    timeSec = 0,
  ): void {
    if (!this.computeSeedWindow(field, viewport)) {
      this.len.fill(0)
      return
    }

    const dt = Math.min(0.035, Math.max(0.001, dtSeconds))
    const scale = zoomAdvectionScale(zoom)
    const weight = urban?.active ? urbanBlendWeight(zoom) : 0
    const { west, south, east, north } = this.seedBounds
    const marginLon = (east - west) * 0.15
    const marginLat = (north - south) * 0.15

    for (let i = 0; i < this.count; i += 1) {
      this.age[i] += dt
      const expired = this.age[i] >= this.maxAge[i] || this.len[i] === 0
      const outOfView =
        this.lon[i] < west - marginLon ||
        this.lon[i] > east + marginLon ||
        this.lat[i] < south - marginLat ||
        this.lat[i] > north + marginLat

      if (expired || outOfView) {
        this.seedParticle(i, field, rng, false, urban, weight)
        continue
      }

      if (
        !rk2StepInto(
          field,
          this.lat[i],
          this.lon[i],
          dt,
          scale,
          this.k1,
          this.k2,
          this.rkOut,
          urban,
          weight,
          timeSec,
        )
      ) {
        this.seedParticle(i, field, rng, false, urban, weight)
        continue
      }

      const nextLon = this.rkOut[0]
      const nextLat = this.rkOut[1]
      this.lon[i] = nextLon
      this.lat[i] = nextLat
      this.speed[i] = this.rkOut[2]

      const nextHead = (this.head[i] + 1) % this.trailLen
      const slot = i * this.trailLen + nextHead
      this.histX[slot] = lonToMercatorX(nextLon)
      this.histY[slot] = latToMercatorY(nextLat)
      this.head[i] = nextHead
      if (this.len[i] < this.trailLen) this.len[i] += 1
    }
  }

  /**
   * Builds a deterministic curved streamline snapshot for `prefers-reduced-motion`
   * / `subtle` / `off` modes so the map stays informative at 0 rAF cost.
   */
  preintegrateStatic(
    field: WindField,
    zoom: number,
    viewport?: WindBounds | null,
    urban: UrbanWindGrid | null = null,
  ): void {
    const rng = mulberry32(0x5a17c0de)
    if (!this.computeSeedWindow(field, viewport)) {
      this.len.fill(0)
      return
    }
    const scale = zoomAdvectionScale(zoom)
    const weight = urban?.active ? urbanBlendWeight(zoom) : 0
    const dt = 0.045

    for (let i = 0; i < this.count; i += 1) {
      this.seedParticle(i, field, rng, false, urban, weight)
      /* Mid-life so every static streamline renders at full crisp lifecycle alpha. */
      this.age[i] = this.maxAge[i] * 0.5
      if (this.len[i] === 0) continue

      for (let step = 1; step < this.trailLen; step += 1) {
        if (
          !rk2StepInto(
            field,
            this.lat[i],
            this.lon[i],
            dt,
            scale,
            this.k1,
            this.k2,
            this.rkOut,
            urban,
            weight,
            4.2,
          )
        ) {
          break
        }
        const nextLon = this.rkOut[0]
        const nextLat = this.rkOut[1]
        this.lon[i] = nextLon
        this.lat[i] = nextLat
        this.speed[i] = this.rkOut[2]
        const nextHead = (this.head[i] + 1) % this.trailLen
        const slot = i * this.trailLen + nextHead
        this.histX[slot] = lonToMercatorX(nextLon)
        this.histY[slot] = latToMercatorY(nextLat)
        this.head[i] = nextHead
        this.len[i] += 1
      }
    }
  }

  /**
   * Packs every active trail segment into an interleaved dynamic VBO buffer:
   * `[posX, posY, nextX, nextY, side, tailT, speedT, life]` x 4 vertices/segment.
   * Returns the number of packed segments (draw count = `segments * 6` indices).
   */
  packRibbonVertices(out: Float32Array): number {
    let segmentCount = 0
    let offset = 0
    const trailLen = this.trailLen
    const histX = this.histX
    const histY = this.histY
    const lenArr = this.len
    const headArr = this.head
    const ageArr = this.age
    const maxAgeArr = this.maxAge
    const speedArr = this.speed
    const count = this.count

    for (let i = 0; i < count; i += 1) {
      const length = lenArr[i]
      if (length < 2) continue

      const life = lifeAlpha(ageArr[i], maxAgeArr[i])
      if (life <= 0.005) continue

      const spd = speedNorm(speedArr[i])
      const base = i * trailLen
      let cur = headArr[i] - (length - 1)
      if (cur < 0) cur += trailLen
      const denom = length - 1
      const invDenom = 1 / denom

      for (let s = 0; s < denom; s += 1) {
        let nxt = cur + 1
        if (nxt === trailLen) nxt = 0
        const idx0 = base + cur
        const idx1 = base + nxt
        cur = nxt

        const x0 = histX[idx0]
        const y0 = histY[idx0]
        const x1 = histX[idx1]
        const y1 = histY[idx1]

        /* Guard antimeridian/reseed jumps so no screen-wide slash can ever appear. */
        if (Math.abs(x1 - x0) > 0.1 || Math.abs(y1 - y0) > 0.1) continue

        const t0 = s * invDenom
        const t1 = (s + 1) * invDenom

        /* Vertex 0: p0, side -1 */
        out[offset] = x0
        out[offset + 1] = y0
        out[offset + 2] = x1
        out[offset + 3] = y1
        out[offset + 4] = -1
        out[offset + 5] = t0
        out[offset + 6] = spd
        out[offset + 7] = life

        /* Vertex 1: p0, side +1 */
        out[offset + 8] = x0
        out[offset + 9] = y0
        out[offset + 10] = x1
        out[offset + 11] = y1
        out[offset + 12] = 1
        out[offset + 13] = t0
        out[offset + 14] = spd
        out[offset + 15] = life

        /* Vertex 2: p1, flipped tangent (p1->p0), side +1 matches bottom-right */
        out[offset + 16] = x1
        out[offset + 17] = y1
        out[offset + 18] = x0
        out[offset + 19] = y0
        out[offset + 20] = 1
        out[offset + 21] = t1
        out[offset + 22] = spd
        out[offset + 23] = life

        /* Vertex 3: p1, flipped tangent (p1->p0), side -1 matches top-right */
        out[offset + 24] = x1
        out[offset + 25] = y1
        out[offset + 26] = x0
        out[offset + 27] = y0
        out[offset + 28] = -1
        out[offset + 29] = t1
        out[offset + 30] = spd
        out[offset + 31] = life

        offset += 32
        segmentCount += 1
      }
    }

    return segmentCount
  }
}
