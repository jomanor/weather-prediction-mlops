import { useMemo } from 'react'

import type { Prediction, WeatherPoint } from '@/api/schemas'
import {
  TimeSeriesChart,
  type TimeSeriesAxis,
  type TimeSeriesSeries,
} from '@/components/charts/TimeSeriesChart'
import { buildHistoryChartData, type HistoryChartRow } from '@/components/charts/history-rows'
import { usePreferences } from '@/app/preferences'
import { EmptyState } from '@/components/ui/Feedback'
import {
  SERIES_DASH,
  type ChartPalette,
} from '@/lib/chart-theme'
import {
  formatDateTimeMs,
  formatMetric,
  formatMetricTick,
  formatPercent,
  metricForSeries,
  metricUnit,
} from '@/lib/format'

export type HistoryVariable = 'temperature' | 'precipitation' | 'wind'

/** Y-axis gutters: the left scale, plus the rain scale on the temperature view. */
/* Wide enough for a three-character tick ("-5") plus its margin; 46 clipped
   the minus sign against the panel edge. */
const AXIS_LEFT = 54
const AXIS_RIGHT_RAIN = 52

/* The domain is a whole multiple of the step, so the ticks stay evenly spaced. */
function temperatureTickCount([low, high]: [number, number], step: number): number {
  return Math.min(7, Math.max(3, Math.round((high - low) / step) + 1))
}

interface HistoryChartProps {
  points: WeatherPoint[]
  /** Model predictions; temperature intervals draw the uncertainty band. */
  predictions?: Prediction[]
  height?: number | string
  palette: ChartPalette
  /** Selected observed variable; `temperature` also overlays precipitation. */
  variable?: HistoryVariable
  /** Nominal interval level (0–1), shown in the band legend entry. */
  intervalLevel?: number | null
  /** Restores the page window; the chart's own zoom reset forwards to it. */
  onReset?: () => void
}

/**
 * Station history: the observed variable, the model overlay and its interval
 * band on one timeline. Interaction and chrome come from `TimeSeriesChart`,
 * which the benchmark view uses too.
 */
export function HistoryChart({
  points,
  predictions = [],
  height = 260,
  palette,
  variable = 'temperature',
  intervalLevel = null,
  onReset,
}: HistoryChartProps) {
  const { units } = usePreferences()

  const {
    rows,
    temperatureDomain,
    temperatureStep,
    precipitationMax,
    windDomain,
    hasInterval,
    hasModel,
  } = useMemo(() => buildHistoryChartData(points, predictions, units), [points, predictions, units])

  /* A rain series that is zero across the whole window adds an empty right axis
     and a legend entry that says nothing ("Precipitación 0,0"). Only claim it
     when something actually fell. */
  const hasPrecipitation = useMemo(
    () => rows.some((row) => (row.precipitation ?? 0) > 0.02),
    [rows],
  )

  const bandLabel = intervalLevel !== null ? `Banda ${formatPercent(intervalLevel * 100, 0)}` : 'Banda'

  const series = useMemo<TimeSeriesSeries[]>(() => {
    const entries: TimeSeriesSeries[] = []

    if (variable === 'temperature') {
      entries.push({
        key: 'temperature',
        toggle: 'temperature',
        dataKey: 'temperature',
        name: 'Temperatura',
        kind: 'line',
        color: palette.observed,
        axis: 'value',
      })
      if (hasModel) {
        entries.push({
          key: 'model',
          toggle: 'model',
          dataKey: 'model',
          name: 'Modelo',
          kind: 'line',
          color: palette.model,
          dash: SERIES_DASH.model,
          axis: 'value',
        })
      }
      if (hasPrecipitation) {
        entries.push({
          key: 'precipitation',
          toggle: 'precipitation',
          dataKey: 'precipitation',
          name: 'Precipitación',
          kind: 'bar',
          color: palette.rain,
          fillOpacity: 0.45,
          axis: 'rain',
        })
      }
      if (hasInterval) {
        /* One legend group, two stacked areas: the transparent base lifts the
           tinted size area to [lower, upper]. Listed last for the legend, drawn
           first (fills go under lines) by TimeSeriesChart. */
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
          axis: 'value',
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
          tooltip: false,
          axis: 'value',
        })
      }
    } else if (variable === 'precipitation') {
      entries.push({
        key: 'precipitation',
        toggle: 'precipitation',
        dataKey: 'precipitation',
        name: 'Precipitación',
        kind: 'bar',
        color: palette.rain,
        fillOpacity: 0.6,
        axis: 'value',
      })
    } else {
      entries.push({
        key: 'wind',
        toggle: 'wind',
        dataKey: 'wind',
        name: 'Viento',
        kind: 'line',
        color: palette.observed,
        axis: 'value',
      })
    }

    return entries
  }, [variable, palette, hasModel, hasPrecipitation, hasInterval, bandLabel])

  const axes = useMemo<TimeSeriesAxis[]>(() => {
    if (variable === 'temperature') {
      return [
        {
          id: 'value',
          width: AXIS_LEFT,
          domain: temperatureDomain,
          tickCount: temperatureTickCount(temperatureDomain, temperatureStep),
          tickFormatter: (value: number) => formatMetricTick(value, 'temperature'),
          label: metricUnit('temperature', units),
        },
        ...(hasPrecipitation
          ? [
              {
                id: 'rain',
                orientation: 'right' as const,
                width: AXIS_RIGHT_RAIN,
                domain: [0, precipitationMax] as [number, number],
                tickFormatter: (value: number) =>
                  formatMetricTick(value, 'precipitation', units === 'imperial' ? 2 : 1),
                label: metricUnit('precipitation', units),
              },
            ]
          : []),
      ]
    }
    return [
      {
        id: 'value',
        width: AXIS_LEFT,
        domain: variable === 'precipitation' ? [0, precipitationMax] : windDomain,
        tickFormatter: (value: number) => formatMetricTick(value, variable),
        label: metricUnit(variable, units),
      },
    ]
  }, [variable, units, temperatureDomain, temperatureStep, precipitationMax, windDomain, hasPrecipitation])

  return (
    <TimeSeriesChart
      rows={rows}
      palette={palette}
      axes={axes}
      series={series}
      height={height}
      seriesKey={variable}
      xTickFormatter={(value: number) => formatDateTimeMs(Number(value))}
      tooltip={{
        title: (label) => formatDateTimeMs(Number(label)),
        format: (entry) => {
          if (entry.value === null) return '—'
          if (entry.dataKey === 'band_size') {
            const row = entry.payload as HistoryChartRow | undefined
            if (row?.band_base != null && row.band_size != null) {
              return `${formatMetric(row.band_base, 'temperature', units)} – ${formatMetric(
                row.band_base + row.band_size,
                'temperature',
                units,
              )}`
            }
          }
          const metric = metricForSeries(entry.dataKey)
          return formatMetric(entry.value as number, metric, units)
        },
      }}
      empty={
        <EmptyState
          title="Sin observaciones en el rango"
          description="Elige una ventana más amplia en el selector para buscar observaciones anteriores."
        />
      }
      onReset={onReset}
    />
  )
}
