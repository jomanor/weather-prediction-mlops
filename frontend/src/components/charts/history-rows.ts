import type { Prediction, WeatherPoint } from '@/api/schemas'
import {
  clamp,
  convertPrecipitation,
  convertTemperature,
  convertWind,
  isNum,
  type UnitSystem,
} from '@/lib/format'
import { forecastTargetMs, latestRun } from '@/lib/predictions'

/** One merged timeline row: observations, peer comparison and ML forecasts share the hour. */
export interface HistoryChartRow {
  ts: number
  temperature: number | null
  precipitation: number | null
  wind: number | null
  /** Predicted temperature in the active unit system. */
  model: number | null
  /** Calibrated ML rain probability in percent (`0..100`). */
  rain_prob: number | null
  /** Interval band, stacked: transparent base + model-tinted size. */
  band_base: number | null
  band_size: number | null
  /** Optional compared station observed temperature in the active unit system. */
  compare_temperature: number | null
}

export interface HistoryChartData {
  rows: HistoryChartRow[]
  temperatureDomain: [number, number]
  /** Tick step for the temperature label, in the unit being displayed. */
  temperatureStep: number
  precipitationMax: number
  windDomain: [number, number]
  hasInterval: boolean
  hasModel: boolean
  hasRainProb: boolean
  /** True when observed precipitation exceeds trace rain (> 0.02 in display unit). */
  hasObservedRain: boolean
  /** True when at least one row carries a non-null precipitation reading. */
  hasPrecipitationData: boolean
  hasWind: boolean
  hasCompare: boolean
}

/**
 * Merges observed history, optional peer station comparison and latest-run ML
 * temperature + rain predictions onto one ascending timeline.
 *
 * The merge is per timestamp on purpose: interleaving observed and predicted
 * rows would break observed lines at alternating nulls (`connectNulls` is off
 * for observations), so an hour bucket carries every signal for that instant.
 */
export function buildHistoryChartData(
  points: WeatherPoint[],
  predictions: Prediction[],
  units: UnitSystem,
  comparePoints: WeatherPoint[] = [],
): HistoryChartData {
  const rows = new globalThis.Map<number, HistoryChartRow>()
  const bucket = (ts: number): HistoryChartRow => {
    const existing = rows.get(ts)
    if (existing) return existing
    const created: HistoryChartRow = {
      ts,
      temperature: null,
      precipitation: null,
      wind: null,
      model: null,
      rain_prob: null,
      band_base: null,
      band_size: null,
      compare_temperature: null,
    }
    rows.set(ts, created)
    return created
  }

  for (const point of points) {
    const ts = new Date(point.observed_at).getTime()
    if (!Number.isFinite(ts)) continue
    const row = bucket(ts)
    if (isNum(point.temperature)) row.temperature = convertTemperature(point.temperature, units)
    if (isNum(point.precipitation)) {
      row.precipitation = convertPrecipitation(point.precipitation, units)
    }
    if (isNum(point.wind_speed)) {
      row.wind = convertWind(point.wind_speed, units)
    }
  }

  let hasCompare = false
  for (const point of comparePoints) {
    const ts = new Date(point.observed_at).getTime()
    if (!Number.isFinite(ts) || !isNum(point.temperature)) continue
    const row = bucket(ts)
    row.compare_temperature = convertTemperature(point.temperature, units)
    hasCompare = true
  }

  /* The `/predictions/{city}` query returns prediction *history* (oldest ->
     newest), so only the newest source run is plotted: mixing runs would draw
     the model line across days of past inferences and drag the x-domain back.
     Each row is placed at the instant it forecasts — `source_timestamp` plus
     `horizon_hours` — not at `prediction_timestamp` (when inference ran). The
     domain may therefore extend into the future by up to the max horizon. */
  let hasInterval = false
  let hasModel = false
  let hasRainProb = false
  for (const prediction of latestRun(predictions)) {
    const ts = forecastTargetMs(prediction)
    if (ts === null) continue
    const predictedTemp = prediction.predicted_temperature
    const predictedRain = prediction.predicted_rain
    if (!isNum(predictedTemp) && !isNum(predictedRain)) continue
    const row = bucket(ts)
    if (isNum(predictedTemp)) {
      row.model = convertTemperature(predictedTemp, units)
      hasModel = true
      if (isNum(prediction.temp_lower) && isNum(prediction.temp_upper)) {
        const lower = convertTemperature(prediction.temp_lower, units)
        const upper = convertTemperature(prediction.temp_upper, units)
        row.band_base = lower
        /* Inverted intervals clamp to zero width rather than drawing backwards. */
        row.band_size = Math.max(0, upper - lower)
        hasInterval = true
      }
    }
    if (isNum(predictedRain)) {
      row.rain_prob = clamp(predictedRain * 100, 0, 100)
      hasRainProb = true
    }
  }

  const sorted = [...rows.values()].sort((a, b) => a.ts - b.ts)

  /*
   * A forecast bucket with a gap on both sides draws nothing but a dot for the
   * non-connecting temperature line: Recharts emits a zero-length subpath
   * (`M x,y Z`) that renders as a stray point between the observation and the
   * model curve. Drop interior isolated temperature forecast points; the ends
   * of a run stay, and `rain_prob` keeps every horizon because it connects
   * horizons with explicit forecast markers.
   */
  for (const key of ['model', 'band_base', 'band_size'] as const) {
    for (let index = 1; index < sorted.length - 1; index += 1) {
      const previous = sorted[index - 1][key]
      const next = sorted[index + 1][key]
      if (sorted[index][key] !== null && previous === null && next === null) {
        sorted[index][key] = null
      }
    }
  }

  const temperatureValues = sorted
    .flatMap((row) =>
      row.band_base !== null && row.band_size !== null
        ? [
            row.temperature,
            row.model,
            row.compare_temperature,
            row.band_base,
            row.band_base + row.band_size,
          ]
        : [row.temperature, row.model, row.compare_temperature],
    )
    .filter((value): value is number => value !== null)
  let temperatureDomain: [number, number] = [0, 1]
  /* The step is in the displayed unit: 5 °C reads well, 9 °F does not, so the
     imperial scale ticks every 10 °F. Rounding the domain to the same step lets
     the tick count divide the span into whole steps (-5, 0, 5, 10, 15, 20). */
  const temperatureStep = units === 'imperial' ? 10 : 5
  if (temperatureValues.length) {
    const min = Math.min(...temperatureValues)
    const max = Math.max(...temperatureValues)
    const pad = Math.max((max - min) * 0.15, 1)
    temperatureDomain = [
      Math.floor((min - pad) / temperatureStep) * temperatureStep,
      Math.ceil((max + pad) / temperatureStep) * temperatureStep,
    ]
  }

  /* 1 mm floor, or 0.1 in: an all-dry window must not claim a 1.2 in range, and
     the floor has to be wide enough to label at the imperial 2 dp. */
  const rainFloor = units === 'imperial' ? 0.1 : 1
  const precipitationMax =
    Math.max(rainFloor, ...sorted.map((row) => row.precipitation ?? 0)) * 1.2
  const hasObservedRain = sorted.some((row) => (row.precipitation ?? 0) > 0.02)
  const hasPrecipitationData = sorted.some((row) => row.precipitation !== null)

  const winds = sorted.map((row) => row.wind).filter((value): value is number => value !== null)
  const hasWind = winds.length > 0
  let windDomain: [number, number] = [0, 1]
  if (winds.length) {
    const min = Math.min(...winds)
    const max = Math.max(...winds)
    const pad = Math.max((max - min) * 0.15, 1)
    windDomain = [Math.max(0, Math.floor(min - pad)), Math.ceil(max + pad)]
  }

  return {
    rows: sorted,
    temperatureDomain,
    temperatureStep,
    precipitationMax,
    windDomain,
    hasInterval,
    hasModel,
    hasRainProb,
    hasObservedRain,
    hasPrecipitationData,
    hasWind,
    hasCompare,
  }
}
