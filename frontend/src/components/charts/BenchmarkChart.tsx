import { useMemo } from 'react'

import type { SeriesPoint } from '@/api/schemas'
import {
  TimeSeriesChart,
  type TimeSeriesAxis,
  type TimeSeriesSeries,
} from '@/components/charts/TimeSeriesChart'
import { usePreferences } from '@/app/preferences'
import { EmptyState } from '@/components/ui/Feedback'
import {
  SERIES_DASH,
  SERIES_LABELS,
  SERIES_WIDTH,
  type ChartPalette,
} from '@/lib/chart-theme'
import {
  convertTemperature,
  formatDateTimeMs,
  formatMetric,
  formatMetricTick,
  isNum,
  metricUnit,
} from '@/lib/format'

interface BenchmarkChartProps {
  points: SeriesPoint[]
  height?: number
  palette: ChartPalette
  /** Restores the page window; the chart's own zoom reset forwards to it. */
  onReset?: () => void
}

/**
 * Observed vs ML model vs AEMET on one temperature axis, through the same
 * `TimeSeriesChart` as the station history: one zoom toolbar, one brush, one
 * tooltip and one interactive legend.
 *
 * The series are drawn with monotone interpolation and connect across missing
 * samples. AEMET publishes on a coarser grid than the hourly observations, so a
 * broken line there reads as missing data at every second hour; the tooltip
 * still shows "—" on a row without a value, so the join is visible without
 * pretending the sample exists.
 */
export function BenchmarkChart({ points, height = 280, palette, onReset }: BenchmarkChartProps) {
  const { units } = usePreferences()

  const { rows, valueDomain, hasValues } = useMemo(() => {
    const mapped = points
      .map((point) => ({
        ts: new Date(point.timestamp).getTime(),
        observed: isNum(point.observed) ? convertTemperature(point.observed, units) : null,
        model: isNum(point.model) ? convertTemperature(point.model, units) : null,
        aemet: isNum(point.aemet) ? convertTemperature(point.aemet, units) : null,
      }))
      .filter((row) => Number.isFinite(row.ts))

    const values = mapped.flatMap((row) =>
      [row.observed, row.model, row.aemet].filter((value): value is number => value !== null),
    )
    if (!values.length) {
      return { rows: mapped, valueDomain: [0, 1] as [number, number], hasValues: false }
    }

    const min = Math.min(...values)
    const max = Math.max(...values)
    const pad = Math.max((max - min) * 0.15, 1)
    return {
      rows: mapped,
      valueDomain: [Math.floor(min - pad), Math.ceil(max + pad)] as [number, number],
      hasValues: true,
    }
  }, [points, units])

  const series = useMemo<TimeSeriesSeries[]>(() => {
    const entries: TimeSeriesSeries[] = [
      {
        key: 'observed',
        toggle: 'observed',
        dataKey: 'observed',
        name: SERIES_LABELS.observed,
        kind: 'line',
        color: palette.observed,
        dash: SERIES_DASH.observed,
        strokeWidth: SERIES_WIDTH,
      },
      {
        key: 'model',
        toggle: 'model',
        dataKey: 'model',
        name: SERIES_LABELS.model,
        kind: 'line',
        color: palette.model,
        dash: SERIES_DASH.model,
        strokeWidth: SERIES_WIDTH,
      },
    ]
    /* The API labels AEMET coverage in `aemet.available`; a series with no
       values at all would only add a dead legend entry. */
    if (rows.some((row) => row.aemet !== null)) {
      entries.push({
        key: 'aemet',
        toggle: 'aemet',
        dataKey: 'aemet',
        name: SERIES_LABELS.aemet,
        kind: 'line',
        color: palette.aemet,
        dash: SERIES_DASH.aemet,
        strokeWidth: SERIES_WIDTH,
      })
    }
    return entries
  }, [rows, palette])

  const axes = useMemo<TimeSeriesAxis[]>(
    () => [
      {
        id: 'value',
        width: 54,
        domain: valueDomain,
        tickFormatter: (value: number) => formatMetricTick(value, 'temperature'),
        label: metricUnit('temperature', units),
      },
    ],
    [valueDomain, units],
  )

  if (!hasValues) {
    return (
      <div style={{ minHeight: height }} className="flex items-center justify-center">
        <EmptyState
          title="Sin datos comparables"
          description="No hay observaciones ni predicciones con temperatura en esta ventana temporal."
        />
      </div>
    )
  }

  return (
    <TimeSeriesChart
      rows={rows}
      palette={palette}
      axes={axes}
      series={series}
      height={height}
      seriesKey="benchmark"
      connectNulls
      xTickFormatter={(value: number) => formatDateTimeMs(Number(value))}
      tooltip={{
        title: (label) => formatDateTimeMs(Number(label)),
        format: (entry) =>
          entry.value === null
            ? '—'
            : formatMetric(entry.value as number, 'temperature', units),
      }}
      empty={
        <EmptyState
          title="Sin datos comparables"
          description="No hay observaciones ni predicciones con temperatura en esta ventana temporal."
        />
      }
      onReset={onReset}
      legendLabel="Series del benchmark"
    />
  )
}
