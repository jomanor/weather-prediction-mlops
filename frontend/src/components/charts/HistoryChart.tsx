import { useCallback, useEffect, useMemo, useState } from 'react'

import type { Prediction, WeatherPoint } from '@/api/schemas'
import { usePreferences } from '@/app/preferences'
import {
  TimeSeriesChart,
  type TimeSeriesAxis,
  type TimeSeriesSeries,
} from '@/components/charts/TimeSeriesChart'
import { buildHistoryChartData, type HistoryChartRow } from '@/components/charts/history-rows'
import { EmptyState } from '@/components/ui/Feedback'
import { SERIES_DASH, type ChartPalette } from '@/lib/chart-theme'
import {
  EMPTY,
  formatDateTimeMs,
  formatMetric,
  formatMetricTick,
  formatNumber,
  formatPercent,
  metricForSeries,
  metricUnit,
  PRECISION,
} from '@/lib/format'

export type HistoryVariable = 'temperature' | 'precipitation' | 'wind'

export type HistorySeriesId =
  | 'temperature'
  | 'model'
  | 'band'
  | 'precipitation'
  | 'rain_prob'
  | 'wind'
  | 'compare'

export const HISTORY_SERIES_STORAGE_KEY = 'meteoml.station-chart.series.v1'

const PERSISTABLE_SERIES: readonly HistorySeriesId[] = [
  'temperature',
  'model',
  'band',
  'precipitation',
  'rain_prob',
  'wind',
]

const ALL_SERIES: readonly HistorySeriesId[] = [...PERSISTABLE_SERIES, 'compare']

/** Y-axis gutters: wide enough for signed ticks ("-5") and unit captions without clipping. */
const AXIS_LEFT = 54
const AXIS_LEFT_SECONDARY = 48
const AXIS_RIGHT_RAIN = 50
const AXIS_RIGHT_PROB = 44
const RAIN_PROB_TICKS = [0, 25, 50, 75, 100]

/* The domain is a whole multiple of the step, so the ticks stay evenly spaced. */
function temperatureTickCount([low, high]: [number, number], step: number): number {
  return Math.min(7, Math.max(3, Math.round((high - low) / step) + 1))
}

function defaultHiddenFor(
  preset: HistoryVariable | undefined,
  defaultVisibleSeries: readonly HistorySeriesId[] | undefined,
): HistorySeriesId[] {
  if (defaultVisibleSeries && defaultVisibleSeries.length > 0) {
    const visible = new Set<HistorySeriesId>(defaultVisibleSeries)
    return ALL_SERIES.filter((id) => !visible.has(id))
  }
  if (preset === 'wind') {
    return ALL_SERIES.filter((id) => id !== 'wind')
  }
  if (preset === 'precipitation') {
    return ALL_SERIES.filter((id) => id !== 'precipitation' && id !== 'rain_prob')
  }
  /* Unified default: temperature + ML temp forecast + 80% CI + observed rain +
     ML rain probability (%) + comparison overlay all ON; wind 1 click away. */
  return ['wind']
}

function readStoredHidden(): HistorySeriesId[] | null {
  try {
    const raw = localStorage.getItem(HISTORY_SERIES_STORAGE_KEY)
    if (!raw) return null
    const parsed: unknown = JSON.parse(raw)
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return null
    const record = parsed as Record<string, unknown>
    if (record.version !== 1 || !Array.isArray(record.hidden)) return null
    return record.hidden.filter((entry): entry is HistorySeriesId =>
      (PERSISTABLE_SERIES as readonly unknown[]).includes(entry),
    )
  } catch {
    return null
  }
}

function writeStoredHidden(hidden: readonly HistorySeriesId[]): void {
  try {
    const filtered = hidden.filter((id) => id !== 'compare')
    localStorage.setItem(
      HISTORY_SERIES_STORAGE_KEY,
      JSON.stringify({ version: 1, hidden: filtered }),
    )
  } catch {
    /* Storage blocked or full: keep the in-memory toggle state without throwing. */
  }
}

interface HistoryChartProps {
  points: WeatherPoint[]
  /** Model predictions: temp point + 80% conformal band and rain probability (%). */
  predictions?: Prediction[]
  /** Optional peer station observations overlaid when comparing stations. */
  comparePoints?: WeatherPoint[]
  compareCity?: string
  height?: number | string
  palette: ChartPalette
  /** Explicit initial visible series set (ad-hoc customizable via legend chips). */
  defaultVisibleSeries?: readonly HistorySeriesId[]
  /** Optional backward-compatible preset; pre-configures initial series without any toggle bar. */
  variable?: HistoryVariable
  /** Optional backward-compatible alias for `variable`. */
  metric?: HistoryVariable
  /** Nominal interval level (0–1), shown in the band legend entry. */
  intervalLevel?: number | null
  /** Persist user legend chip selections to localStorage (used on `/estaciones`). */
  persistSeries?: boolean
  /** Restores the page window; the chart's own zoom reset forwards to it. */
  onReset?: () => void
}

/**
 * Unified, ad-hoc customizable station chart: observed temperature, ML temp
 * prediction + conformal 80% uncertainty band, observed rain (mm), ML rain
 * probability (%), wind speed (km/h) and optional station comparison live on
 * one synchronized timeline controlled by clickable header legend chips.
 */
export function HistoryChart({
  points,
  predictions = [],
  comparePoints = [],
  compareCity = '',
  height = 260,
  palette,
  defaultVisibleSeries,
  variable,
  metric,
  intervalLevel = null,
  persistSeries = false,
  onReset,
}: HistoryChartProps) {
  const { units } = usePreferences()
  const legacyPreset = variable ?? metric
  const presetKey = defaultVisibleSeries
    ? `custom:${defaultVisibleSeries.join(',')}`
    : (legacyPreset ?? 'unified')

  const {
    rows,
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
  } = useMemo(
    () => buildHistoryChartData(points, predictions, units, comparePoints),
    [points, predictions, units, comparePoints],
  )

  const bandLabel =
    intervalLevel !== null ? `IC ${formatPercent(intervalLevel * 100, 0)}` : 'IC'

  const series = useMemo<TimeSeriesSeries[]>(() => {
    const entries: TimeSeriesSeries[] = [
      {
        key: 'temperature',
        toggle: 'temperature',
        dataKey: 'temperature',
        name: 'Temperatura',
        kind: 'line',
        color: palette.observed,
        strokeWidth: 1.75,
        axis: 'temperature',
      },
    ]

    if (hasModel) {
      entries.push({
        key: 'model',
        toggle: 'model',
        dataKey: 'model',
        name: 'Pred. temp.',
        kind: 'line',
        color: palette.model,
        dash: SERIES_DASH.model,
        strokeWidth: 1.75,
        dot: { r: 2.5, strokeWidth: 1.5, fill: palette.panel, stroke: palette.model },
        axis: 'temperature',
      })
    }

    if (hasInterval) {
      /* One legend group, two stacked areas: transparent base lifts the shaded
         corridor to [lower, upper]. Drawn first under lines by TimeSeriesChart. */
      entries.push({
        key: 'band_base',
        toggle: 'band',
        dataKey: 'band_base',
        name: bandLabel,
        kind: 'area',
        color: palette.model,
        fillOpacity: 0,
        stackId: 'interval',
        legend: false,
        tooltip: false,
        axis: 'temperature',
      })
      entries.push({
        key: 'band_size',
        toggle: 'band',
        dataKey: 'band_size',
        name: bandLabel,
        kind: 'area',
        color: palette.model,
        fillOpacity: 0.16,
        stackId: 'interval',
        axis: 'temperature',
      })
    }

    if (hasPrecipitationData || legacyPreset === 'precipitation') {
      entries.push({
        key: 'precipitation',
        toggle: 'precipitation',
        dataKey: 'precipitation',
        name: 'Lluvia obs.',
        kind: 'bar',
        color: palette.rain,
        fillOpacity: 0.45,
        axis: 'rain',
      })
    }

    if (hasRainProb) {
      entries.push({
        key: 'rain_prob',
        toggle: 'rain_prob',
        dataKey: 'rain_prob',
        name: 'Pred. lluvia (%)',
        kind: 'line',
        color: palette.residualNegative,
        dash: SERIES_DASH.aemet,
        strokeWidth: 1.75,
        dot: {
          r: 3,
          strokeWidth: 1.5,
          fill: palette.panel,
          stroke: palette.residualNegative,
        },
        connectNulls: true,
        axis: 'rain_prob',
      })
    }

    if (hasWind || legacyPreset === 'wind') {
      entries.push({
        key: 'wind',
        toggle: 'wind',
        dataKey: 'wind',
        name: 'Viento',
        kind: 'line',
        color: palette.ok,
        dash: '6 3',
        strokeWidth: 1.5,
        axis: 'wind',
      })
    }

    if (hasCompare && compareCity) {
      entries.push({
        key: 'compare',
        toggle: 'compare',
        dataKey: 'compare_temperature',
        name: compareCity,
        kind: 'line',
        color: palette.aemet,
        dash: '5 2',
        strokeWidth: 1.5,
        axis: 'temperature',
      })
    }

    return entries
  }, [
    palette,
    hasModel,
    hasInterval,
    bandLabel,
    hasPrecipitationData,
    hasRainProb,
    hasWind,
    hasCompare,
    compareCity,
    legacyPreset,
  ])

  const defaultHidden = useMemo(
    () => defaultHiddenFor(legacyPreset, defaultVisibleSeries),
    [legacyPreset, defaultVisibleSeries],
  )

  const [visibility, setVisibility] = useState<{ key: string; hidden: HistorySeriesId[] }>(() => ({
    key: presetKey,
    hidden: (persistSeries ? readStoredHidden() : null) ?? defaultHidden,
  }))

  useEffect(() => {
    if (persistSeries) return
    setVisibility((current) =>
      current.key === presetKey ? current : { key: presetKey, hidden: defaultHidden },
    )
  }, [presetKey, defaultHidden, persistSeries])

  const availableIds = useMemo(
    () => [
      ...new Set(
        series.filter((entry) => entry.legend !== false).map((entry) => entry.toggle as HistorySeriesId),
      ),
    ],
    [series],
  )

  /* Guard against an all-hidden state when a stored selection or preset hides
     every currently available signal (e.g. a station payload with no wind). */
  const rawHidden =
    !persistSeries && visibility.key !== presetKey ? defaultHidden : visibility.hidden
  const effectiveHidden = useMemo(() => {
    const visibleCount = availableIds.filter((id) => !rawHidden.includes(id)).length
    if (visibleCount > 0 || availableIds.length === 0) return rawHidden
    return rawHidden.filter((id) => id !== availableIds[0])
  }, [availableIds, rawHidden])

  const handleToggleSeries = useCallback(
    (id: string) => {
      const seriesId = id as HistorySeriesId
      setVisibility((current) => {
        const base =
          !persistSeries && current.key !== presetKey ? defaultHidden : current.hidden
        const currentlyHidden = base.includes(seriesId)
        const visibleGroups = availableIds.filter((group) => !base.includes(group))
        if (!currentlyHidden && visibleGroups.length <= 1) return current
        const nextHidden = currentlyHidden
          ? base.filter((group) => group !== seriesId)
          : [...base, seriesId]
        if (persistSeries) writeStoredHidden(nextHidden)
        return { key: presetKey, hidden: nextHidden }
      })
    },
    [availableIds, defaultHidden, persistSeries, presetKey],
  )

  const axes = useMemo<TimeSeriesAxis[]>(() => {
    const isVisible = (id: HistorySeriesId) =>
      availableIds.includes(id) && !effectiveHidden.includes(id)

    const visibleTemp =
      isVisible('temperature') || isVisible('model') || isVisible('band') || isVisible('compare')
    const visibleRainProb = isVisible('rain_prob')
    const visiblePrecip = isVisible('precipitation')
    const visibleWind = isVisible('wind')

    const makeTempAxis = (orientation: 'left' | 'right', width: number): TimeSeriesAxis => ({
      id: 'temperature',
      orientation,
      width,
      domain: temperatureDomain,
      tickCount: temperatureTickCount(temperatureDomain, temperatureStep),
      tickFormatter: (value: number) => formatMetricTick(value, 'temperature'),
      label: metricUnit('temperature', units),
    })

    const makeRainAxis = (
      orientation: 'left' | 'right',
      width: number,
      hide = false,
    ): TimeSeriesAxis => ({
      id: 'rain',
      orientation,
      width,
      domain: [0, precipitationMax],
      tickFormatter: (value: number) =>
        formatMetricTick(value, 'precipitation', units === 'imperial' ? 2 : 1),
      label: metricUnit('precipitation', units),
      hide,
    })

    const makeRainProbAxis = (orientation: 'left' | 'right', width: number): TimeSeriesAxis => ({
      id: 'rain_prob',
      orientation,
      width,
      domain: [0, 100],
      ticks: RAIN_PROB_TICKS,
      tickFormatter: (value: number) => formatNumber(value, 0),
      label: '%',
    })

    const makeWindAxis = (orientation: 'left' | 'right', width: number): TimeSeriesAxis => ({
      id: 'wind',
      orientation,
      width,
      domain: windDomain,
      tickFormatter: (value: number) => formatMetricTick(value, 'wind'),
      label: metricUnit('wind', units),
    })

    const result: TimeSeriesAxis[] = []
    const added = new Set<string>()

    /* Primary left axis follows the strongest visible signal so single-series
       views always anchor cleanly on the left margin. */
    if (visibleTemp) {
      result.push(makeTempAxis('left', AXIS_LEFT))
      added.add('temperature')
    } else if (visibleWind) {
      result.push(makeWindAxis('left', AXIS_LEFT))
      added.add('wind')
    } else if (visibleRainProb) {
      result.push(makeRainProbAxis('left', AXIS_RIGHT_PROB))
      added.add('rain_prob')
    } else if (visiblePrecip) {
      result.push(makeRainAxis('left', AXIS_LEFT))
      added.add('rain')
    }

    if (visibleRainProb && !added.has('rain_prob')) {
      result.push(makeRainProbAxis('right', AXIS_RIGHT_PROB))
      added.add('rain_prob')
    }

    if (visiblePrecip && !added.has('rain')) {
      /* On completely dry windows when another axis already frames the plot,
         keep the rain scale bound for bars and tooltips without drawing an
         empty 0..1.2 mm tick gutter. */
      const hideEmptyRainAxis = !hasObservedRain && result.length > 0
      result.push(makeRainAxis('right', AXIS_RIGHT_RAIN, hideEmptyRainAxis))
      added.add('rain')
    }

    if (visibleWind && !added.has('wind')) {
      const hasVisibleRight = result.some((axis) => axis.orientation === 'right' && !axis.hide)
      result.push(
        hasVisibleRight
          ? makeWindAxis('left', AXIS_LEFT_SECONDARY)
          : makeWindAxis('right', AXIS_RIGHT_RAIN),
      )
      added.add('wind')
    }

    if (result.length === 0) {
      result.push(makeTempAxis('left', AXIS_LEFT))
    }

    return result
  }, [
    availableIds,
    effectiveHidden,
    temperatureDomain,
    temperatureStep,
    precipitationMax,
    windDomain,
    hasObservedRain,
    units,
  ])

  return (
    <TimeSeriesChart
      rows={rows}
      palette={palette}
      axes={axes}
      series={series}
      height={height}
      seriesKey={presetKey}
      hidden={effectiveHidden}
      onToggleSeries={handleToggleSeries}
      legendPosition="top"
      legendLabel="Personalizar series del gráfico"
      xTickFormatter={(value: number) => formatDateTimeMs(Number(value))}
      tooltip={{
        title: (label) => formatDateTimeMs(Number(label)),
        format: (entry) => {
          if (entry.value === null || entry.value === undefined) return EMPTY
          if (entry.dataKey === 'band_size') {
            const row = entry.payload as HistoryChartRow | undefined
            if (row?.band_base != null && row.band_size != null) {
              return `${formatMetric(row.band_base, 'temperature', units)} – ${formatMetric(
                row.band_base + row.band_size,
                'temperature',
                units,
              )}`
            }
            return EMPTY
          }
          if (entry.dataKey === 'rain_prob') {
            return formatPercent(entry.value as number, PRECISION.percent)
          }
          if (entry.dataKey === 'compare_temperature') {
            return formatMetric(entry.value as number, 'temperature', units)
          }
          if (entry.dataKey === 'precipitation') {
            return formatMetric(
              entry.value as number,
              'precipitation',
              units,
              units === 'imperial' ? 2 : PRECISION.precipitation,
            )
          }
          const metric = metricForSeries(entry.dataKey)
          return formatMetric(entry.value as number, metric, units)
        },
      }}
      empty={
        <EmptyState
          title="Sin observaciones en el rango"
          description="Prueba una ventana más amplia."
        />
      }
      onReset={onReset}
    />
  )
}
