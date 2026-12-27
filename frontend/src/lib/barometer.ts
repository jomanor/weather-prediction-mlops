import type { WeatherPoint } from '@/api/schemas'
import { clamp, EMPTY, formatNumber, formatSigned, isNum, type UnitSystem } from '@/lib/format'

/**
 * Pure barometric analysis following WMO 3-hour synoptic tendency thresholds.
 * Translates raw hPa deltas into clear, plain-Spanish weather consequences.
 */

export const BAROMETER_MIN_HPA = 985
export const BAROMETER_MAX_HPA = 1040
export const STANDARD_PRESSURE_HPA = 1013.25
const HPA_TO_INHG = 0.02953
const HOUR_MS = 3_600_000

export type PressureTendencyId =
  | 'falling-fast'
  | 'falling'
  | 'steady'
  | 'rising'
  | 'rising-fast'
  | 'unknown'

export interface BarographPoint {
  ts: number
  iso: string
  hpa: number
}

export interface PressureAnalysis {
  currentHpa: number | null
  currentIso: string | null
  previous3hHpa: number | null
  delta3hHpa: number | null
  delta24hHpa: number | null
  min24hHpa: number | null
  max24hHpa: number | null
  tendency: PressureTendencyId
  badgeLabel: string
  synopticNote: string
  regimeLabel: string
  tone: 'ok' | 'warn' | 'bad' | 'accent' | 'neutral'
  trace: BarographPoint[]
}

export function convertPressure(hpa: number, units: UnitSystem): number {
  return units === 'imperial' ? hpa * HPA_TO_INHG : hpa
}

export function pressureUnit(units: UnitSystem): string {
  return units === 'imperial' ? 'inHg' : 'hPa'
}

export function formatPressureValue(
  hpa: number | null | undefined,
  units: UnitSystem = 'metric',
): string {
  if (!isNum(hpa)) return EMPTY
  return units === 'imperial'
    ? formatNumber(convertPressure(hpa, units), 2)
    : formatNumber(hpa, 1)
}

export function formatPressureDelta(
  deltaHpa: number | null | undefined,
  units: UnitSystem = 'metric',
): string {
  if (!isNum(deltaHpa)) return EMPTY
  return units === 'imperial'
    ? `${formatSigned(deltaHpa * HPA_TO_INHG, 2)} inHg`
    : `${formatSigned(deltaHpa, 1)} hPa`
}

/** Map a sea-level pressure in [985..1040 hPa] to the 240° barometer dial [-120°..+120°]. */
export function pressureToAngle(hpa: number): number {
  const ratio = clamp((hpa - BAROMETER_MIN_HPA) / (BAROMETER_MAX_HPA - BAROMETER_MIN_HPA), 0, 1)
  return -120 + ratio * 240
}

export function classifyPressureTendency(delta3hHpa: number | null): {
  tendency: PressureTendencyId
  badgeLabel: string
  synopticNote: string
  tone: 'ok' | 'warn' | 'bad' | 'accent' | 'neutral'
} {
  if (!isNum(delta3hHpa)) {
    return {
      tendency: 'unknown',
      badgeLabel: 'Sin referencia 3 h',
      synopticNote: 'Hacen falta al menos 3 horas de lecturas para estimar la tendencia',
      tone: 'neutral',
    }
  }
  if (delta3hHpa <= -2.0) {
    return {
      tendency: 'falling-fast',
      badgeLabel: 'Bajando rápido',
      synopticNote: 'Cambio de tiempo cercano: más viento o lluvia',
      tone: 'bad',
    }
  }
  if (delta3hHpa <= -0.6) {
    return {
      tendency: 'falling',
      badgeLabel: 'Bajando',
      synopticNote: 'Posible aumento de nubes o inestabilidad',
      tone: 'warn',
    }
  }
  if (delta3hHpa < 0.6) {
    return {
      tendency: 'steady',
      badgeLabel: 'Estable',
      synopticNote: 'Sin grandes cambios a corto plazo',
      tone: 'ok',
    }
  }
  if (delta3hHpa < 2.0) {
    return {
      tendency: 'rising',
      badgeLabel: 'Subiendo',
      synopticNote: 'Tiempo más tranquilo y despejado',
      tone: 'ok',
    }
  }
  return {
    tendency: 'rising-fast',
    badgeLabel: 'Subiendo rápido',
    synopticNote: 'Entrada firme de altas presiones',
    tone: 'accent',
  }
}

export function classifyPressureRegime(currentHpa: number | null): string {
  if (!isNum(currentHpa)) return 'Sin lectura'
  if (currentHpa < 1005) return 'Bajas presiones (borrasca)'
  if (currentHpa <= 1020) return 'Presión normal'
  return 'Altas presiones (anticiclón)'
}

function findPointNear(
  trace: readonly BarographPoint[],
  targetTs: number,
  maxDriftMs: number,
): BarographPoint | null {
  let best: BarographPoint | null = null
  let bestDiff = Infinity
  for (const point of trace) {
    const diff = Math.abs(point.ts - targetTs)
    if (diff <= maxDriftMs && diff < bestDiff) {
      best = point
      bestDiff = diff
    }
  }
  return best
}

/** Analyze barometric state, 3h tendency, and 24h barograph range from hourly observations. */
export function analyzePressure(points: readonly WeatherPoint[]): PressureAnalysis {
  const trace: BarographPoint[] = []
  for (const point of points) {
    if (!isNum(point.pressure)) continue
    const ts = new Date(point.observed_at).getTime()
    if (!Number.isFinite(ts)) continue
    trace.push({ ts, iso: point.observed_at, hpa: point.pressure })
  }
  trace.sort((a, b) => a.ts - b.ts)

  if (trace.length === 0) {
    return {
      currentHpa: null,
      currentIso: null,
      previous3hHpa: null,
      delta3hHpa: null,
      delta24hHpa: null,
      min24hHpa: null,
      max24hHpa: null,
      ...classifyPressureTendency(null),
      regimeLabel: classifyPressureRegime(null),
      trace: [],
    }
  }

  const latest = trace[trace.length - 1]
  const cutoff24h = latest.ts - 24 * HOUR_MS
  const last24h = trace.filter((entry) => entry.ts >= cutoff24h)
  const displayTrace = last24h.length >= 2 ? last24h : trace

  /* Look for a reference reading ~3 hours earlier (tolerance ±95 min so slight
     ingest jitter still computes an honest 3h tendency, excluding `latest` itself). */
  const earlierPoints = trace.slice(0, -1)
  const ref3h = findPointNear(earlierPoints, latest.ts - 3 * HOUR_MS, 95 * 60_000)
  const ref24h = findPointNear(earlierPoints, latest.ts - 24 * HOUR_MS, 3 * HOUR_MS)

  const delta3hHpa = ref3h ? latest.hpa - ref3h.hpa : null
  const delta24hHpa = ref24h ? latest.hpa - ref24h.hpa : null

  let min24hHpa = Infinity
  let max24hHpa = -Infinity
  for (const entry of displayTrace) {
    if (entry.hpa < min24hHpa) min24hHpa = entry.hpa
    if (entry.hpa > max24hHpa) max24hHpa = entry.hpa
  }

  return {
    currentHpa: latest.hpa,
    currentIso: latest.iso,
    previous3hHpa: ref3h?.hpa ?? null,
    delta3hHpa,
    delta24hHpa,
    min24hHpa: Number.isFinite(min24hHpa) ? min24hHpa : null,
    max24hHpa: Number.isFinite(max24hHpa) ? max24hHpa : null,
    ...classifyPressureTendency(delta3hHpa),
    regimeLabel: classifyPressureRegime(latest.hpa),
    trace: displayTrace,
  }
}
