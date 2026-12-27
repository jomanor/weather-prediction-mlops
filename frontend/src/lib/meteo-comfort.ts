import type { WeatherPoint } from '@/api/schemas'
import { clamp, formatNumber, isNum, temperatureUnit, type UnitSystem } from '@/lib/format'
import { convertTemperatureDelta } from '@/lib/regions'

/**
 * Pure thermal comfort and dew-point physics (Alduchov & Eskridge, 1996).
 *
 * Relative humidity swings wildly with temperature across a single afternoon,
 * whereas dew point directly tracks how easily sweat evaporates — the scale
 * WeatherSpark and Apple Weather use to express real mugginess.
 */

export const DEW_POINT_GAUGE_MAX_C = 28

/** Alduchov-Eskridge (1996) Magnus-Tetens dew point in °C. */
export function dewPointCelsius(tempC: number, relativeHumidity: number): number | null {
  if (!Number.isFinite(tempC) || !Number.isFinite(relativeHumidity)) return null
  const rh = clamp(relativeHumidity, 1, 100)
  const a = 17.625
  const b = 243.04
  const gamma = Math.log(rh / 100) + (a * tempC) / (b + tempC)
  return (b * gamma) / (a - gamma)
}

export type ComfortBandId = 'dry' | 'comfortable' | 'humid' | 'muggy'

export interface ComfortSegment {
  id: ComfortBandId
  label: string
  minC: number
  maxC: number
  widthPct: number
  token: string
}

/** Four proportional discrete WeatherSpark bands spanning 0..28 °C dew point. */
export const COMFORT_SEGMENTS: readonly ComfortSegment[] = [
  {
    id: 'dry',
    label: 'Seco',
    minC: 0,
    maxC: 10,
    widthPct: (10 / DEW_POINT_GAUGE_MAX_C) * 100,
    token: 'var(--rain-3)',
  },
  {
    id: 'comfortable',
    label: 'Agradable',
    minC: 10,
    maxC: 16,
    widthPct: (6 / DEW_POINT_GAUGE_MAX_C) * 100,
    token: 'var(--ok)',
  },
  {
    id: 'humid',
    label: 'Húmedo',
    minC: 16,
    maxC: 20,
    widthPct: (4 / DEW_POINT_GAUGE_MAX_C) * 100,
    token: 'var(--warn)',
  },
  {
    id: 'muggy',
    label: 'Bochorno',
    minC: 20,
    maxC: 28,
    widthPct: (8 / DEW_POINT_GAUGE_MAX_C) * 100,
    token: 'var(--bad)',
  },
]

export interface ComfortDescriptor {
  id: ComfortBandId
  label: string
  summary: string
  tone: 'accent' | 'ok' | 'warn' | 'bad'
  /** Normalized [0..1] marker position along the 0..28 °C dew-point gauge. */
  gaugeRatio: number
}

export function describeDewPointComfort(dewPointC: number): ComfortDescriptor {
  const gaugeRatio = clamp(dewPointC / DEW_POINT_GAUGE_MAX_C, 0, 1)
  if (dewPointC < 10) {
    return {
      id: 'dry',
      label: 'Seco',
      summary: 'Aire seco y ligero',
      tone: 'accent',
      gaugeRatio,
    }
  }
  if (dewPointC < 16) {
    return {
      id: 'comfortable',
      label: 'Agradable',
      summary: 'Ambiente muy cómodo',
      tone: 'ok',
      gaugeRatio,
    }
  }
  if (dewPointC < 20) {
    return {
      id: 'humid',
      label: 'Húmedo',
      summary: 'Humedad ambiental notable',
      tone: 'warn',
      gaugeRatio,
    }
  }
  return {
    id: 'muggy',
    label: dewPointC >= 24 ? 'Sofocante' : 'Bochorno',
    summary: dewPointC >= 24 ? 'Humedad muy pesada y sofocante' : 'Aire pesado y pegajoso',
    tone: 'bad',
    gaugeRatio,
  }
}

/** Plain-Spanish explanation of why feels-like temperature differs from air temperature. */
export function explainApparentDelta(
  tempC: number,
  apparentC: number,
  units: UnitSystem = 'metric',
): string {
  const diff = apparentC - tempC
  if (Math.abs(diff) < 0.6) return 'Sensación muy parecida a la temperatura real'
  const absLabel = `${formatNumber(convertTemperatureDelta(Math.abs(diff), units), 1)} ${temperatureUnit(units)}`
  return diff < 0
    ? `El viento y el aire fresco restan ${absLabel}`
    : `La humedad y el sol suman ${absLabel}`
}

/** Warn when air temperature approaches the dew point (condensation / fog risk). */
export function dewPointSpreadNote(tempC: number, dewPointC: number): string | null {
  const spread = tempC - dewPointC
  if (!Number.isFinite(spread)) return null
  if (spread <= 2.0) return 'Posible rocío o niebla por saturación'
  return null
}

export interface ComfortPoint {
  ts: number
  iso: string
  temperature: number | null
  apparent: number | null
  dewPoint: number | null
  humidity: number | null
}

export interface ComfortSeries {
  rows: ComfortPoint[]
  latest: ComfortPoint | null
  minTempC: number
  maxTempC: number
}

/** Build chronological thermal comfort rows from raw station observations. */
export function buildComfortSeries(points: readonly WeatherPoint[]): ComfortSeries {
  const rows: ComfortPoint[] = []
  let minTempC = Infinity
  let maxTempC = -Infinity

  const sorted = [...points].sort(
    (a, b) => new Date(a.observed_at).getTime() - new Date(b.observed_at).getTime(),
  )

  for (const point of sorted) {
    const ts = new Date(point.observed_at).getTime()
    if (!Number.isFinite(ts)) continue
    const temp = isNum(point.temperature) ? point.temperature : null
    const apparent = isNum(point.apparent_temperature) ? point.apparent_temperature : null
    const humidity = isNum(point.humidity) ? point.humidity : null
    const dewPoint =
      temp !== null && humidity !== null ? dewPointCelsius(temp, humidity) : null

    if (temp === null && apparent === null && dewPoint === null) continue

    for (const v of [temp, apparent, dewPoint]) {
      if (v !== null) {
        if (v < minTempC) minTempC = v
        if (v > maxTempC) maxTempC = v
      }
    }

    rows.push({
      ts,
      iso: point.observed_at,
      temperature: temp,
      apparent,
      dewPoint,
      humidity,
    })
  }

  if (!Number.isFinite(minTempC) || !Number.isFinite(maxTempC)) {
    return { rows: [], latest: null, minTempC: 0, maxTempC: 30 }
  }

  const paddedMin = Math.floor(minTempC - 1.5)
  const paddedMax = Math.ceil(maxTempC + 1.5)

  return {
    rows,
    latest: rows.length > 0 ? rows[rows.length - 1] : null,
    minTempC: paddedMin,
    maxTempC: paddedMax === paddedMin ? paddedMin + 4 : paddedMax,
  }
}
