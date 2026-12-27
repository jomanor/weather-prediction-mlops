import { describe, expect, it } from 'vitest'

import { currentWeatherSchema, predictionSchema, type Prediction, type WeatherPoint } from '@/api/schemas'
import { buildHistoryChartData } from '@/components/charts/history-rows'

const TS = '2026-09-25T10:00:00Z'

function point(
  observed_at: string,
  temperature: number | null,
  overrides: Partial<{ precipitation: number | null; wind_speed: number | null; city: string }> = {},
): WeatherPoint {
  return currentWeatherSchema.parse({
    city: overrides.city ?? 'Madrid',
    observed_at,
    temperature,
    precipitation: overrides.precipitation ?? null,
    wind_speed: overrides.wind_speed ?? null,
  })
}

function prediction(input: {
  prediction_timestamp: string
  predicted_temperature: number | null
  predicted_rain?: number | null
  source_timestamp?: string
  horizon_hours?: number
  temp_lower?: number | null
  temp_upper?: number | null
  interval_level?: number | null
}): Prediction {
  return predictionSchema.parse({
    city: 'Madrid',
    source_timestamp: '2026-09-25T09:00:00Z',
    ...input,
  })
}

describe('buildHistoryChartData', () => {
  it('merges an observation and a prediction on the same hour into one row', () => {
    const { rows, hasModel, hasInterval } = buildHistoryChartData(
      [point(TS, 21)],
      [prediction({ prediction_timestamp: TS, predicted_temperature: 22 })],
      'metric',
    )
    expect(rows).toHaveLength(1)
    expect(rows[0].temperature).toBeCloseTo(21)
    expect(rows[0].model).toBeCloseTo(22)
    expect(hasModel).toBe(true)
    // Legacy prediction: no lower/upper, so no band.
    expect(hasInterval).toBe(false)
    expect(rows[0].band_base).toBeNull()
    expect(rows[0].band_size).toBeNull()
  })

  it('plots a prediction at its target time source + horizon, not when inference ran', () => {
    const { rows } = buildHistoryChartData(
      [],
      [
        prediction({
          source_timestamp: '2026-09-25T09:00:00Z',
          horizon_hours: 3,
          prediction_timestamp: '2026-09-25T09:05:00Z',
          predicted_temperature: 22,
        }),
      ],
      'metric',
    )
    expect(rows).toHaveLength(1)
    expect(rows[0].ts).toBe(new Date('2026-09-25T12:00:00Z').getTime())
    expect(rows[0].model).toBeCloseTo(22)
  })

  it('keeps only the newest source run when handed prediction history', () => {
    const { rows } = buildHistoryChartData(
      [],
      [
        // Older run, target 09:00.
        prediction({
          source_timestamp: '2026-09-25T08:00:00Z',
          horizon_hours: 1,
          prediction_timestamp: '2026-09-25T08:05:00Z',
          predicted_temperature: 10,
        }),
        // Newer run, target 11:00.
        prediction({
          source_timestamp: '2026-09-25T10:00:00Z',
          horizon_hours: 1,
          prediction_timestamp: '2026-09-25T10:05:00Z',
          predicted_temperature: 20,
        }),
      ],
      'metric',
    )
    expect(rows.map((row) => row.ts)).toEqual([new Date('2026-09-25T11:00:00Z').getTime()])
    expect(rows[0].model).toBeCloseTo(20)
  })

  it('plots one model point per horizon of the newest run', () => {
    const { rows } = buildHistoryChartData(
      [],
      [
        prediction({
          source_timestamp: '2026-09-25T09:00:00Z',
          horizon_hours: 1,
          prediction_timestamp: '2026-09-25T09:05:00Z',
          predicted_temperature: 21,
          predicted_rain: 0.25,
        }),
        prediction({
          source_timestamp: '2026-09-25T09:00:00Z',
          horizon_hours: 6,
          prediction_timestamp: '2026-09-25T09:05:00Z',
          predicted_temperature: 24,
          predicted_rain: 0.78,
        }),
      ],
      'metric',
    )
    expect(rows.map((row) => row.ts)).toEqual([
      new Date('2026-09-25T10:00:00Z').getTime(),
      new Date('2026-09-25T15:00:00Z').getTime(),
    ])
    expect(rows.map((row) => row.model)).toEqual([21, 24])
    expect(rows.map((row) => row.rain_prob)).toEqual([25, 78])
  })

  it('derives band_base and band_size from temp_lower/temp_upper', () => {
    const { rows, hasInterval } = buildHistoryChartData(
      [point(TS, 21)],
      [
        prediction({
          prediction_timestamp: TS,
          predicted_temperature: 22.1,
          temp_lower: 20.1,
          temp_upper: 24.1,
          interval_level: 0.8,
        }),
      ],
      'metric',
    )
    expect(hasInterval).toBe(true)
    expect(rows[0].band_base).toBeCloseTo(20.1)
    expect(rows[0].band_size).toBeCloseTo(4.0)
  })

  it('clamps an inverted interval to zero width instead of drawing backwards', () => {
    const { rows } = buildHistoryChartData(
      [point(TS, 21)],
      [
        prediction({
          prediction_timestamp: TS,
          predicted_temperature: 22,
          temp_lower: 25,
          temp_upper: 20,
        }),
      ],
      'metric',
    )
    expect(rows[0].band_base).toBeCloseTo(25)
    expect(rows[0].band_size).toBe(0)
  })

  it('ignores a prediction without a predicted temperature or rain probability', () => {
    const { rows, hasModel, hasRainProb } = buildHistoryChartData(
      [point(TS, 21)],
      [prediction({ prediction_timestamp: '2026-09-25T11:00:00Z', predicted_temperature: null })],
      'metric',
    )
    expect(hasModel).toBe(false)
    expect(hasRainProb).toBe(false)
    expect(rows).toHaveLength(1)
  })

  it('plots predicted_rain as 0..100 percent even when predicted_temperature is null', () => {
    const { rows, hasModel, hasRainProb } = buildHistoryChartData(
      [point(TS, 21)],
      [
        prediction({
          source_timestamp: '2026-09-25T09:00:00Z',
          horizon_hours: 1,
          prediction_timestamp: '2026-09-25T09:05:00Z',
          predicted_temperature: null,
          predicted_rain: 0.74,
        }),
      ],
      'metric',
    )
    expect(hasModel).toBe(false)
    expect(hasRainProb).toBe(true)
    expect(rows[0].rain_prob).toBeCloseTo(74)
  })

  it('clamps predicted_rain probabilities to [0, 100] percent', () => {
    const { rows } = buildHistoryChartData(
      [],
      [
        prediction({
          source_timestamp: '2026-09-25T09:00:00Z',
          horizon_hours: 1,
          prediction_timestamp: '2026-09-25T09:05:00Z',
          predicted_temperature: 20,
          predicted_rain: -0.2,
        }),
        prediction({
          source_timestamp: '2026-09-25T09:00:00Z',
          horizon_hours: 3,
          prediction_timestamp: '2026-09-25T09:05:00Z',
          predicted_temperature: 21,
          predicted_rain: 1.4,
        }),
      ],
      'metric',
    )
    expect(rows.map((row) => row.rain_prob)).toEqual([0, 100])
  })

  it('converts interval bounds with the unit system', () => {
    const { rows } = buildHistoryChartData(
      [point(TS, 21)],
      [
        prediction({
          prediction_timestamp: TS,
          predicted_temperature: 22,
          temp_lower: 0,
          temp_upper: 10,
        }),
      ],
      'imperial',
    )
    expect(rows[0].band_base).toBeCloseTo(32)
    expect(rows[0].band_size).toBeCloseTo(18)
  })

  it('drops an interior temperature forecast point with gaps on both sides while keeping rain_prob markers', () => {
    /* One run, horizons 1 and 6: the 1 h temp target sits alone between
       observations and is cleared, while rain_prob retains every horizon so
       the dotted probability curve and markers stay intact. */
    const { rows } = buildHistoryChartData(
      [point('2026-09-25T08:00:00Z', 20), point('2026-09-25T11:00:00Z', 22)],
      [
        prediction({
          source_timestamp: '2026-09-25T09:00:00Z',
          horizon_hours: 1,
          prediction_timestamp: '2026-09-25T09:05:00Z',
          predicted_temperature: 21,
          predicted_rain: 0.42,
        }),
        prediction({
          source_timestamp: '2026-09-25T09:00:00Z',
          horizon_hours: 6,
          prediction_timestamp: '2026-09-25T09:05:00Z',
          predicted_temperature: 24,
          predicted_rain: 0.68,
        }),
      ],
      'metric',
    )
    expect(rows.map((row) => row.model)).toEqual([null, null, null, 24])
    expect(rows.map((row) => row.rain_prob)).toEqual([null, 42, null, 68])
  })

  it('merges optional peer comparison station temperatures and expands temperatureDomain', () => {
    const { rows, hasCompare, temperatureDomain } = buildHistoryChartData(
      [point(TS, 15)],
      [],
      'metric',
      [point(TS, 31, { city: 'Sevilla' })],
    )
    expect(hasCompare).toBe(true)
    expect(rows).toHaveLength(1)
    expect(rows[0].temperature).toBeCloseTo(15)
    expect(rows[0].compare_temperature).toBeCloseTo(31)
    expect(temperatureDomain[1]).toBeGreaterThanOrEqual(35)
  })

  it('reports rain and wind presence flags accurately', () => {
    const dry = buildHistoryChartData(
      [point(TS, 20, { precipitation: 0, wind_speed: 12 })],
      [],
      'metric',
    )
    expect(dry.hasPrecipitationData).toBe(true)
    expect(dry.hasObservedRain).toBe(false)
    expect(dry.hasWind).toBe(true)

    const wet = buildHistoryChartData(
      [point(TS, 20, { precipitation: 2.4, wind_speed: null })],
      [],
      'metric',
    )
    expect(wet.hasPrecipitationData).toBe(true)
    expect(wet.hasObservedRain).toBe(true)
    expect(wet.hasWind).toBe(false)
  })

  it('sorts the merged timeline ascending (oldest first)', () => {
    const { rows } = buildHistoryChartData(
      [point('2026-09-25T12:00:00Z', 23), point('2026-09-25T10:00:00Z', 21)],
      [],
      'metric',
    )
    expect(rows.map((row) => row.ts)).toEqual([
      new Date('2026-09-25T10:00:00Z').getTime(),
      new Date('2026-09-25T12:00:00Z').getTime(),
    ])
  })
})
