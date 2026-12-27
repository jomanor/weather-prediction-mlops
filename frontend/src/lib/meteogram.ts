import type { Prediction, WeatherPoint, WindRoseSector } from '@/api/schemas'
import { SECTOR_COUNT } from '@/lib/analytics'
import { clamp, compassPoint, isNum } from '@/lib/format'
import { forecastTargetMs, latestRun } from '@/lib/predictions'

/**
 * Pure Beaufort speed-band classification, enhanced Wind Rose aggregation
 * (with calm donut, 5 stacked Beaufort bands & resultant vector), and
 * synchronized 4-band Meteogram timeline builder.
 */

const SECTOR_WIDTH = 360 / SECTOR_COUNT
const DEG2RAD = Math.PI / 180
const RAD2DEG = 180 / Math.PI

export interface BeaufortBand {
  readonly id: 'calm' | 'breeze' | 'moderate' | 'strong' | 'gale'
  readonly label: string
  readonly minKmh: number
  readonly maxKmh: number
  readonly beaufort: string
  readonly token: string
}

/**
 * 5 editorial Beaufort bands using existing design tokens (automatic light/dark
 * parity, colour-blind safe, zero rainbow slop).
 */
export const BEAUFORT_BANDS: readonly BeaufortBand[] = [
  {
    id: 'calm',
    label: 'Calma',
    minKmh: 0,
    maxKmh: 5,
    beaufort: 'Bft 0–1',
    token: 'var(--line-strong)',
  },
  {
    id: 'breeze',
    label: 'Brisa',
    minKmh: 5,
    maxKmh: 15,
    beaufort: 'Bft 2–3',
    token: 'var(--wind-1)',
  },
  {
    id: 'moderate',
    label: 'Moderado',
    minKmh: 15,
    maxKmh: 30,
    beaufort: 'Bft 4',
    token: 'var(--rain-3)',
  },
  {
    id: 'strong',
    label: 'Fuerte',
    minKmh: 30,
    maxKmh: 50,
    beaufort: 'Bft 5–6',
    token: 'var(--warn)',
  },
  {
    id: 'gale',
    label: 'Temporal',
    minKmh: 50,
    maxKmh: Infinity,
    beaufort: 'Bft 7+',
    token: 'var(--bad)',
  },
] as const

export function beaufortBandIndex(speedKmh: number | null | undefined): number {
  if (!isNum(speedKmh) || speedKmh < 5) return 0
  if (speedKmh < 15) return 1
  if (speedKmh < 30) return 2
  if (speedKmh < 50) return 3
  return 4
}

export type BeaufortTuple = readonly [number, number, number, number, number]

export interface WindSpeedBandsObject {
  calm?: number | null
  light?: number | null
  moderate?: number | null
  strong?: number | null
  gale?: number | null
}

export interface ExtendedWindRoseSector extends Omit<WindRoseSector, 'bands'> {
  avg_speed?: number | null
  max_speed?: number | null
  bands?: readonly number[] | WindSpeedBandsObject | null
}

function parseBandCounts(
  raw: ExtendedWindRoseSector['bands'],
): [number, number, number, number, number] | null {
  if (!raw) return null
  if (Array.isArray(raw) && raw.length === 5) {
    return [
      Math.max(0, Math.trunc(raw[0] ?? 0)),
      Math.max(0, Math.trunc(raw[1] ?? 0)),
      Math.max(0, Math.trunc(raw[2] ?? 0)),
      Math.max(0, Math.trunc(raw[3] ?? 0)),
      Math.max(0, Math.trunc(raw[4] ?? 0)),
    ]
  }
  if (typeof raw === 'object' && !Array.isArray(raw)) {
    const obj = raw as WindSpeedBandsObject
    return [
      Math.max(0, Math.trunc(obj.calm ?? 0)),
      Math.max(0, Math.trunc(obj.light ?? 0)),
      Math.max(0, Math.trunc(obj.moderate ?? 0)),
      Math.max(0, Math.trunc(obj.strong ?? 0)),
      Math.max(0, Math.trunc(obj.gale ?? 0)),
    ]
  }
  return null
}

export interface WindRoseMeta {
  calm_count?: number | null
  total_observations?: number | null
  vector_direction?: number | null
  vector_speed?: number | null
}

export interface EnhancedWindRosePetal {
  sector: number
  label: string
  count: number
  bands: BeaufortTuple
  meanSpeed: number | null
  maxSpeed: number | null
  dominantBand: number
}

export interface EnhancedWindRoseModel {
  petals: EnhancedWindRosePetal[]
  maxCount: number
  total: number
  directionalTotal: number
  calmCount: number
  calmPct: number
  maxSpeed: number | null
  /** Resultant prevailing origin direction (0..360° clockwise from North). */
  vectorDirection: number | null
  vectorSpeed: number | null
  /** Directional steadiness R = vectorSpeed / scalarMeanSpeed in [0, 1]. */
  steadiness: number | null
  steadinessLabel: string | null
  hasBandBreakdown: boolean
}

export function describeSteadiness(steadiness: number | null): string | null {
  if (!isNum(steadiness)) return null
  if (steadiness >= 0.7) return 'Dirección muy constante'
  if (steadiness >= 0.4) return 'Dirección moderada'
  return 'Viento variable'
}

function dominantBandOf(bands: BeaufortTuple, meanSpeed: number | null): number {
  let bestIndex = -1
  let bestCount = 0
  for (let i = 0; i < bands.length; i += 1) {
    if (bands[i] > bestCount) {
      bestCount = bands[i]
      bestIndex = i
    }
  }
  return bestIndex >= 0 ? bestIndex : beaufortBandIndex(meanSpeed)
}

/**
 * Build an exact 5-band Beaufort WindRoseModel directly from hourly observations
 * (`/weather/series`), separating calms (`< 5 km/h`) into the center donut and
 * computing exact sector gusts and resultant mean wind vector.
 */
export function buildWindRoseFromPoints(points: readonly WeatherPoint[]): EnhancedWindRoseModel {
  const counts = Array.from({ length: SECTOR_COUNT }, () => 0)
  const bands: [number, number, number, number, number][] = Array.from(
    { length: SECTOR_COUNT },
    () => [0, 0, 0, 0, 0],
  )
  const speedSum = Array.from({ length: SECTOR_COUNT }, () => 0)
  const maxPerSector: (number | null)[] = Array.from({ length: SECTOR_COUNT }, () => null)

  let calmCount = 0
  let uSum = 0
  let vSum = 0
  let scalarSpeedSum = 0
  let vectorN = 0
  let globalMax: number | null = null

  for (const point of points) {
    if (!isNum(point.wind_speed)) continue
    const speed = Math.max(0, point.wind_speed)
    globalMax = globalMax === null ? speed : Math.max(globalMax, speed)

    if (speed < 5) {
      calmCount += 1
      continue
    }
    if (!isNum(point.wind_direction)) continue

    const normDeg = ((point.wind_direction % 360) + 360) % 360
    const sectorIdx = Math.round(normDeg / SECTOR_WIDTH) % SECTOR_COUNT
    const bandIdx = beaufortBandIndex(speed)

    counts[sectorIdx] += 1
    bands[sectorIdx][bandIdx] += 1
    speedSum[sectorIdx] += speed
    const prevMax = maxPerSector[sectorIdx]
    maxPerSector[sectorIdx] = prevMax === null ? speed : Math.max(prevMax, speed)

    const rad = normDeg * DEG2RAD
    uSum += -speed * Math.sin(rad)
    vSum += -speed * Math.cos(rad)
    scalarSpeedSum += speed
    vectorN += 1
  }

  const petals: EnhancedWindRosePetal[] = counts.map((count, index) => {
    const meanSpeed = count > 0 ? speedSum[index] / count : null
    const tuple: BeaufortTuple = [
      bands[index][0],
      bands[index][1],
      bands[index][2],
      bands[index][3],
      bands[index][4],
    ]
    return {
      sector: index,
      label: compassPoint(index * SECTOR_WIDTH),
      count,
      bands: tuple,
      meanSpeed,
      maxSpeed: maxPerSector[index],
      dominantBand: dominantBandOf(tuple, meanSpeed),
    }
  })

  const directionalTotal = counts.reduce((sum, c) => sum + c, 0)
  const total = directionalTotal + calmCount
  const maxCount = counts.reduce((m, c) => Math.max(m, c), 0)
  const calmPct = total > 0 ? (calmCount / total) * 100 : 0

  let vectorDirection: number | null = null
  let vectorSpeed: number | null = null
  let steadiness: number | null = null
  if (vectorN > 0) {
    const uMean = uSum / vectorN
    const vMean = vSum / vectorN
    vectorSpeed = Math.hypot(uMean, vMean)
    if (vectorSpeed > 0.05) {
      vectorDirection = ((Math.atan2(-uMean, -vMean) * RAD2DEG) + 360) % 360
    }
    const scalarMean = scalarSpeedSum / vectorN
    steadiness = scalarMean > 0 ? clamp(vectorSpeed / scalarMean, 0, 1) : null
  }

  return {
    petals,
    maxCount,
    total,
    directionalTotal,
    calmCount,
    calmPct,
    maxSpeed: globalMax,
    vectorDirection,
    vectorSpeed,
    steadiness,
    steadinessLabel: describeSteadiness(steadiness),
    hasBandBreakdown: directionalTotal > 0,
  }
}

/**
 * Normalize `/analytics/wind-rose` payloads into `EnhancedWindRoseModel`.
 * Uses exact `bands` / `max_speed` / `calm_count` when provided by an upgraded
 * backend, and gracefully derives Beaufort class and sector-weighted vector on
 * legacy payloads while keeping 100% compatibility with existing counts.
 */
export function buildEnhancedWindRose(
  sectors: readonly ExtendedWindRoseSector[],
  meta?: WindRoseMeta,
): EnhancedWindRoseModel {
  const counts = Array.from({ length: SECTOR_COUNT }, () => 0)
  const speedSum = Array.from({ length: SECTOR_COUNT }, () => 0)
  const speedCount = Array.from({ length: SECTOR_COUNT }, () => 0)
  const maxPerSector: (number | null)[] = Array.from({ length: SECTOR_COUNT }, () => null)
  const bands: [number, number, number, number, number][] = Array.from(
    { length: SECTOR_COUNT },
    () => [0, 0, 0, 0, 0],
  )
  let hasRealBands = false
  let derivedCalmFromBands = 0

  for (const sector of sectors) {
    const index = ((Math.round(sector.sector) % SECTOR_COUNT) + SECTOR_COUNT) % SECTOR_COUNT
    const rawCount = Math.max(0, Math.trunc(sector.count))
    const sectorSpeed = isNum(sector.mean_speed)
      ? sector.mean_speed
      : isNum(sector.avg_speed)
        ? sector.avg_speed
        : null

    const parsedBands = parseBandCounts(sector.bands)
    if (parsedBands) {
      hasRealBands = true
      derivedCalmFromBands += parsedBands[0]
      const movingCount = parsedBands[1] + parsedBands[2] + parsedBands[3] + parsedBands[4]
      counts[index] += movingCount
      for (let b = 1; b < 5; b += 1) {
        bands[index][b] += parsedBands[b]
      }
      if (movingCount > 0 && sectorSpeed !== null) {
        speedSum[index] += sectorSpeed * movingCount
        speedCount[index] += movingCount
      }
    } else {
      counts[index] += rawCount
      if (rawCount > 0 && sectorSpeed !== null) {
        speedSum[index] += sectorSpeed * rawCount
        speedCount[index] += rawCount
      }
    }

    if (isNum(sector.max_speed)) {
      const prev = maxPerSector[index]
      maxPerSector[index] = prev === null ? sector.max_speed : Math.max(prev, sector.max_speed)
    }
  }

  let uSum = 0
  let vSum = 0
  let scalarSum = 0
  let weightedN = 0

  const petals: EnhancedWindRosePetal[] = counts.map((count, index) => {
    const meanSpeed = speedCount[index] > 0 ? speedSum[index] / speedCount[index] : null
    if (!hasRealBands && count > 0) {
      const bandIdx = beaufortBandIndex(meanSpeed)
      bands[index][bandIdx] = count
    }
    const tuple: BeaufortTuple = [
      bands[index][0],
      bands[index][1],
      bands[index][2],
      bands[index][3],
      bands[index][4],
    ]
    if (count > 0 && meanSpeed !== null) {
      const rad = index * SECTOR_WIDTH * DEG2RAD
      uSum += -meanSpeed * Math.sin(rad) * count
      vSum += -meanSpeed * Math.cos(rad) * count
      scalarSum += meanSpeed * count
      weightedN += count
    }
    return {
      sector: index,
      label: compassPoint(index * SECTOR_WIDTH),
      count,
      bands: tuple,
      meanSpeed,
      maxSpeed: maxPerSector[index],
      dominantBand: dominantBandOf(tuple, meanSpeed),
    }
  })

  const directionalTotal = counts.reduce((sum, c) => sum + c, 0)
  const calmCount = isNum(meta?.calm_count)
    ? Math.max(0, Math.trunc(meta.calm_count))
    : derivedCalmFromBands
  const total = isNum(meta?.total_observations)
    ? Math.max(directionalTotal + calmCount, Math.trunc(meta.total_observations))
    : directionalTotal + calmCount
  const calmPct = total > 0 ? (calmCount / total) * 100 : 0
  const maxCount = counts.reduce((m, c) => Math.max(m, c), 0)

  const candidateSpeeds = petals
    .flatMap((petal) => [petal.maxSpeed, petal.meanSpeed])
    .filter(isNum)
  const maxSpeed = candidateSpeeds.length > 0 ? Math.max(...candidateSpeeds) : null

  let vectorDirection = isNum(meta?.vector_direction) ? meta.vector_direction : null
  let vectorSpeed = isNum(meta?.vector_speed) ? meta.vector_speed : null
  let steadiness: number | null = null

  if (weightedN > 0) {
    const uMean = uSum / weightedN
    const vMean = vSum / weightedN
    const derivedSpeed = Math.hypot(uMean, vMean)
    if (vectorSpeed === null) vectorSpeed = derivedSpeed
    if (vectorDirection === null && derivedSpeed > 0.05) {
      vectorDirection = ((Math.atan2(-uMean, -vMean) * RAD2DEG) + 360) % 360
    }
    const scalarMean = scalarSum / weightedN
    steadiness = scalarMean > 0 ? clamp(vectorSpeed / scalarMean, 0, 1) : null
  }

  return {
    petals,
    maxCount,
    total,
    directionalTotal,
    calmCount,
    calmPct,
    maxSpeed,
    vectorDirection,
    vectorSpeed,
    steadiness,
    steadinessLabel: describeSteadiness(steadiness),
    hasBandBreakdown: hasRealBands,
  }
}

/* ------------------------------------------------------------------------- *
 * Synchronized 4-Band Meteogram Timeline Builder
 * ------------------------------------------------------------------------- */

export interface MeteogramRow {
  ts: number
  iso: string
  kind: 'observed' | 'forecast'
  temperature: number | null
  apparentTemperature: number | null
  precipitation: number | null
  cloudCover: number | null
  windSpeed: number | null
  windDirection: number | null
  isDay: 0 | 1 | null
  predictedTemperature: number | null
  tempLower: number | null
  tempUpper: number | null
  predictedRain: number | null
  horizonHours: number | null
}

export interface NightSpan {
  startTs: number
  endTs: number
}

export interface MeteogramModel {
  rows: MeteogramRow[]
  nowTs: number | null
  minTs: number
  maxTs: number
  tempMinC: number
  tempMaxC: number
  rainMaxMm: number
  nightSpans: NightSpan[]
  windStride: number
  hasForecast: boolean
  hasApparent: boolean
  hasCloud: boolean
  hasRain: boolean
  hasWind: boolean
}

function estimateIsDayFromIso(iso: string): 0 | 1 {
  const date = new Date(iso)
  const utcHour = date.getUTCHours()
  /* Approximate Spanish daylight window for forecast rows without an explicit flag. */
  return utcHour >= 7 && utcHour <= 19 ? 1 : 0
}

/**
 * Merge observed hourly points and latest ML forecast run into one ascending
 * timeline powering the 4-band synchronized Meteogram SVG.
 */
export function buildMeteogramData(
  points: readonly WeatherPoint[],
  predictions: readonly Prediction[] = [],
): MeteogramModel {
  const sortedPoints = [...points]
    .filter((point) => Number.isFinite(new Date(point.observed_at).getTime()))
    .sort((a, b) => new Date(a.observed_at).getTime() - new Date(b.observed_at).getTime())

  const rows: MeteogramRow[] = []
  let nowTs: number | null = null

  for (const point of sortedPoints) {
    const ts = new Date(point.observed_at).getTime()
    nowTs = ts
    rows.push({
      ts,
      iso: point.observed_at,
      kind: 'observed',
      temperature: isNum(point.temperature) ? point.temperature : null,
      apparentTemperature: isNum(point.apparent_temperature) ? point.apparent_temperature : null,
      precipitation: isNum(point.precipitation) ? Math.max(0, point.precipitation) : null,
      cloudCover: isNum(point.cloud_cover) ? clamp(point.cloud_cover, 0, 100) : null,
      windSpeed: isNum(point.wind_speed) ? Math.max(0, point.wind_speed) : null,
      windDirection: isNum(point.wind_direction) ? ((point.wind_direction % 360) + 360) % 360 : null,
      isDay: point.is_day === 0 || point.is_day === 1 ? point.is_day : null,
      predictedTemperature: null,
      tempLower: null,
      tempUpper: null,
      predictedRain: null,
      horizonHours: null,
    })
  }

  const run = latestRun([...predictions])
  let hasForecast = false

  for (const pred of run) {
    const targetMs = forecastTargetMs(pred)
    if (targetMs === null) continue
    if (nowTs !== null && targetMs <= nowTs) continue
    if (!isNum(pred.predicted_temperature) && !isNum(pred.predicted_rain)) continue
    hasForecast = true
    const iso = new Date(targetMs).toISOString()
    rows.push({
      ts: targetMs,
      iso,
      kind: 'forecast',
      temperature: null,
      apparentTemperature: null,
      precipitation: null,
      cloudCover: null,
      windSpeed: null,
      windDirection: null,
      isDay: estimateIsDayFromIso(iso),
      predictedTemperature: isNum(pred.predicted_temperature) ? pred.predicted_temperature : null,
      tempLower: isNum(pred.temp_lower) ? pred.temp_lower : null,
      tempUpper: isNum(pred.temp_upper) ? pred.temp_upper : null,
      predictedRain: isNum(pred.predicted_rain) ? clamp(pred.predicted_rain, 0, 1) : null,
      horizonHours: pred.horizon_hours,
    })
  }

  rows.sort((a, b) => a.ts - b.ts)

  if (rows.length === 0) {
    return {
      rows: [],
      nowTs: null,
      minTs: 0,
      maxTs: 1,
      tempMinC: 0,
      tempMaxC: 25,
      rainMaxMm: 2,
      nightSpans: [],
      windStride: 1,
      hasForecast: false,
      hasApparent: false,
      hasCloud: false,
      hasRain: false,
      hasWind: false,
    }
  }

  let tempMin = Infinity
  let tempMax = -Infinity
  let rainMax = 0
  let hasApparent = false
  let hasCloud = false
  let hasRain = false
  let hasWind = false

  for (const row of rows) {
    for (const t of [
      row.temperature,
      row.apparentTemperature,
      row.predictedTemperature,
      row.tempLower,
      row.tempUpper,
    ]) {
      if (t !== null) {
        if (t < tempMin) tempMin = t
        if (t > tempMax) tempMax = t
      }
    }
    if (row.apparentTemperature !== null) hasApparent = true
    if (row.cloudCover !== null) hasCloud = true
    if (row.precipitation !== null) {
      if (row.precipitation > 0) hasRain = true
      if (row.precipitation > rainMax) rainMax = row.precipitation
    }
    if (row.predictedRain !== null && row.predictedRain > 0) hasRain = true
    if (row.windSpeed !== null) hasWind = true
  }

  const tempMinC = Number.isFinite(tempMin) ? Math.floor(tempMin - 1.5) : 0
  const rawTempMax = Number.isFinite(tempMax) ? Math.ceil(tempMax + 1.5) : 25
  const tempMaxC = rawTempMax === tempMinC ? tempMinC + 4 : rawTempMax
  const rainMaxMm = Math.max(1, rainMax * 1.2)

  /* Contiguous nighttime columns (`isDay === 0`) for subtle Yr.no day/night shading. */
  const nightSpans: NightSpan[] = []
  let activeNightStart: number | null = null
  for (let i = 0; i < rows.length; i += 1) {
    const row = rows[i]
    const prevTs = i > 0 ? rows[i - 1].ts : row.ts
    const nextTs = i < rows.length - 1 ? rows[i + 1].ts : row.ts
    const halfLeft = (row.ts - prevTs) / 2
    const halfRight = (nextTs - row.ts) / 2

    if (row.isDay === 0) {
      if (activeNightStart === null) activeNightStart = row.ts - halfLeft
      if (i === rows.length - 1 || rows[i + 1].isDay !== 0) {
        nightSpans.push({ startTs: activeNightStart, endTs: row.ts + halfRight })
        activeNightStart = null
      }
    }
  }

  const observedWindCount = rows.filter((r) => r.kind === 'observed' && r.windSpeed !== null).length
  const windStride = Math.max(1, Math.ceil(observedWindCount / 16))

  const minTs = rows[0].ts
  const maxTs = rows[rows.length - 1].ts === minTs ? minTs + 3_600_000 : rows[rows.length - 1].ts

  return {
    rows,
    nowTs,
    minTs,
    maxTs,
    tempMinC,
    tempMaxC,
    rainMaxMm,
    nightSpans,
    windStride,
    hasForecast,
    hasApparent,
    hasCloud,
    hasRain,
    hasWind,
  }
}
