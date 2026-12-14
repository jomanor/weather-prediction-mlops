import { Minus, Plus } from 'lucide-react'
import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import {
  Area,
  Bar,
  CartesianGrid,
  ComposedChart,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

import { ChartBrush } from '@/components/charts/ChartBrush'
import { brushIndexes } from '@/components/charts/chart-brush'
import { ChartTooltip, type TooltipEntry } from '@/components/charts/ChartTooltip'
import { EdgeAwareTick } from '@/components/charts/EdgeAwareTick'
import { SeriesLegend, type LegendItem } from '@/components/charts/SeriesLegend'
import { unionDomain } from '@/components/charts/chart-zoom'
import { useChartZoom } from '@/components/charts/useChartZoom'
import { Button } from '@/components/ui/Button'
import { useCoarsePointer } from '@/hooks/useCoarsePointer'
import { useChartSync, type TimeDomain } from '@/hooks/useChartSync'
import {
  CHART_MARGIN,
  SERIES_WIDTH,
  chartAxisLabel,
  chartAxisProps,
  chartGridProps,
  chartLineCursor,
  type ChartPalette,
} from '@/lib/chart-theme'

/** One row of a time series: epoch ms plus the numeric columns the series read. */
export interface TimeSeriesRow {
  ts: number
}

/** Curve shape for every connected series. See the note on `curve` below. */
export type TimeSeriesCurve = 'monotone' | 'linear'

export interface TimeSeriesAxis {
  id: string
  /** Right-hand axes are usually a second metric (rain on the temperature view). */
  orientation?: 'left' | 'right'
  width: number
  domain: [number, number]
  tickFormatter: (value: number) => string
  /** Unit shown as the rotated axis title. */
  label: string
  tickCount?: number
}

/**
 * One rendered column. Entries sharing a `toggle` switch together: a stacked
 * band is an invisible base plus a tinted area under one legend entry.
 */
export interface TimeSeriesSeries {
  /** Stable React key for this rendered entry. */
  key: string
  /** Legend group; entries with the same toggle hide/show together. */
  toggle: string
  dataKey: string
  name: string
  kind: 'line' | 'area' | 'bar'
  color: string
  /** Y axis id; defaults to the first (left) axis. */
  axis?: string
  dash?: string
  strokeWidth?: number
  stackId?: string
  fillOpacity?: number
  /** Support entries (a band base, a hidden reference) stay out of the legend. */
  legend?: false
  /** Support entries stay out of the tooltip too. */
  tooltip?: false
}

export interface TimeSeriesTooltip {
  title: (label: string | number | undefined) => ReactNode
  format: (entry: TooltipEntry) => ReactNode
}

interface TimeSeriesChartProps {
  rows: TimeSeriesRow[]
  palette: ChartPalette
  /** Direct children of the chart, in axis order (left first). */
  axes: TimeSeriesAxis[]
  /** Legend order; fills are drawn under bars, bars under lines. */
  series: TimeSeriesSeries[]
  /** Plot height: a pixel number, or a CSS length such as `clamp(240px, 38vh, 440px)`
   * so a tall viewport is not left with dead space below the card. */
  height?: number | string
  /** Visibility resets when this changes (e.g. the selected station variable). */
  seriesKey?: string
  tooltip: TimeSeriesTooltip
  xTickFormatter: (value: number) => string
  /** Rendered instead of the plot when there is nothing to draw. */
  empty: ReactNode
  /** Restores the page window on reset; defaults to clearing the shared domain. */
  onReset?: () => void
  /** Draw across missing samples (`true`) or break the line at a gap. */
  connectNulls?: boolean
  legendLabel?: string
  /**
   * Interpolation. `monotone` is the default: it joins the samples with one
   * smooth curve per run, preserves local extrema and never overshoots, so the
   * chart cannot invent a temperature above or below the measured values —
   * unlike a cardinal/spline curve, which rings past the end points.
   */
  curve?: TimeSeriesCurve
}

const AXIS_LEFT = 46

/** Draw order: translucent fills, then columns, then lines on top. */
const KIND_ORDER: Record<TimeSeriesSeries['kind'], number> = { area: 0, bar: 1, line: 2 }

/**
 * The one time-series plot in the app. Station's observed/model history and the
 * benchmark comparison both render through it, so zoom, range selection,
 * tooltip, series toggles and chart chrome cannot drift apart.
 *
 * The chart owns its view: `bounds` is the widest reachable window (the page
 * window unioned with the data extent) and the local `view` is what the user
 * zoomed/brushed to. Every change is also published to the shared chart domain,
 * so sibling charts on the same page (the residual plot) follow the same range.
 */
export function TimeSeriesChart({
  rows,
  palette,
  axes,
  series,
  height = 280,
  seriesKey = '',
  tooltip,
  xTickFormatter,
  empty,
  onReset,
  connectNulls = false,
  legendLabel = 'Series del gráfico',
  curve = 'monotone',
}: TimeSeriesChartProps) {
  const coarse = useCoarsePointer()
  const { domain, resetToken, setDomain } = useChartSync()

  /* Visibility is keyed by the series set: a different variable has different
     series, so stale hidden ids must not carry over (and no effect is needed to
     clear them between renders). */
  const [visibility, setVisibility] = useState<{ key: string; hidden: string[] }>({
    key: seriesKey,
    hidden: [],
  })
  const hidden = visibility.key === seriesKey ? visibility.hidden : []
  /* A different series set is a different view: dropping the stored selection
     also stops a stale hidden group from reapplying when the user switches
     back to a variable they had toggled before. */
  useEffect(() => {
    setVisibility((current) =>
      current.key === seriesKey ? current : { key: seriesKey, hidden: [] },
    )
  }, [seriesKey])
  const dataBounds = useMemo<TimeDomain | null>(
    () => (rows.length > 0 ? [rows[0].ts, rows[rows.length - 1].ts] : null),
    [rows],
  )
  const [base, setBase] = useState<TimeDomain | null>(null)
  const [view, setView] = useState<TimeDomain | null>(null)

  const dataStart = dataBounds ? dataBounds[0] : null
  const dataEnd = dataBounds ? dataBounds[1] : null
  /* Latch the widest reachable window when the page window resets. `domain` is
     read here, not tracked: a zoom writes it too and re-latching would undo the
     zoom. */
  useEffect(() => {
    setBase(unionDomain(domain, dataBounds))
    setView(null)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [resetToken, dataStart, dataEnd])

  const bounds = base ?? unionDomain(domain, dataBounds)
  const current = view ?? bounds

  /* Switching the station variable changes the series set, so the window the
     old series was zoomed to no longer applies. */
  const previousSeriesKey = useRef(seriesKey)
  useEffect(() => {
    if (previousSeriesKey.current === seriesKey) return
    previousSeriesKey.current = seriesKey
    setView(null)
    setDomain(null)
  }, [seriesKey, setDomain])

  const publish = (next: TimeDomain | null) => {
    if (next) {
      setView(next)
      setDomain(next)
      return
    }
    setView(null)
    if (onReset) onReset()
    else setDomain(null)
  }

  /* Plot gutters feed the pointer→time mapping, so a wheel notch zooms around
     the cursor rather than around the chart edge. Derived from the axes rather
     than duplicated by every caller, so the two can never disagree. */
  const insetLeft = (axes.find((axis) => axis.orientation !== 'right')?.width ?? AXIS_LEFT) + CHART_MARGIN.left
  const insetRight = (axes.find((axis) => axis.orientation === 'right')?.width ?? 0) + CHART_MARGIN.right
  const insets = { left: insetLeft, right: insetRight }
  const zoom = useChartZoom({ view: current, bounds, onChange: publish, insets })

  /* Hidden groups still need an entry so they can be switched back on; the
     icon reads "off" through SeriesLegend's inactive state. */
  const legend: LegendItem[] = series
    .filter((entry) => entry.legend !== false)
    .filter((entry, index, all) => all.findIndex((item) => item.toggle === entry.toggle) === index)
    .map((entry) => ({
      id: entry.toggle,
      label: entry.name,
      color: entry.color,
      dash: entry.dash,
      active: !hidden.includes(entry.toggle),
    }))
  const toggle = (id: string) => {
    const groups = [
      ...new Set(series.filter((entry) => entry.legend !== false).map((entry) => entry.toggle)),
    ]
    const visibleGroups = groups.filter((group) => !hidden.includes(group))
    /* Never hide the last visible series: an all-hidden plot is a dead end. */
    if (!hidden.includes(id) && visibleGroups.length <= 1) return
    setVisibility({
      key: seriesKey,
      hidden: hidden.includes(id) ? hidden.filter((group) => group !== id) : [...hidden, id],
    })
  }

  const ordered = useMemo(() => {
    const visible = series.filter((entry) => !hidden.includes(entry.toggle))
    /* Array.prototype.sort is stable, so entries of one kind keep legend order. */
    return [...visible].sort((a, b) => KIND_ORDER[a.kind] - KIND_ORDER[b.kind])
  }, [series, hidden])

  /* Identity of the data actually drawn (extent + sample count), so a new
     window or a new sample remounts the keyed layer and it crossfades at
     --motion-fast. An unrelated re-render of the parent does not. */
  const dataSignature = useMemo(
    () => `${rows.length}:${rows[0]?.ts ?? 0}:${rows.at(-1)?.ts ?? 0}`,
    [rows],
  )

  /* Hooks above run unconditionally; only now is it safe to stop rendering. */
  if (!bounds || !current) {
    return (
      <div style={{ minHeight: height }} className="flex items-center justify-center">
        {empty}
      </div>
    )
  }

  /* One sample cannot make a line, and an axis frame around nothing reads as a
     broken chart. Say what is missing instead of drawing an empty box. */
  if (rows.length < 2) {
    return (
      <div style={{ minHeight: height }} className="flex items-center justify-center px-6">
        <p className="max-w-xs text-center text-label text-fg-3">
          {rows.length === 1
            ? 'Con una sola observación todavía no hay tendencia. Vuelve cuando la ingesta haya acumulado más muestras.'
            : 'Sin observaciones en esta ventana.'}
        </p>
      </div>
    )
  }

  const axisProps = chartAxisProps(palette)
  const brush = brushIndexes(rows, current)

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 px-1">
        <div className="flex items-center gap-1" role="group" aria-label="Zoom del gráfico">
          <Button
            variant="ghost"
            size="icon"
            className="h-11 w-11"
            aria-label="Alejar"
            onClick={zoom.zoomOut}
            disabled={!zoom.zoomed}
          >
            <Minus className="h-4 w-4" aria-hidden />
          </Button>
          <Button
            variant="ghost"
            size="icon"
            className="h-11 w-11"
            aria-label="Acercar"
            onClick={zoom.zoomIn}
            disabled={!zoom.canZoomIn}
          >
            <Plus className="h-4 w-4" aria-hidden />
          </Button>
          <Button
            variant="ghost"
            size="sm"
            className="h-11 px-3"
            onClick={zoom.reset}
            disabled={!zoom.zoomed}
          >
            Restablecer
          </Button>
        </div>
        {/* Wheel and double-click do not exist on touch: keep those hints to
            devices that can actually perform them. */}
        <p className="hidden text-label text-fg-3 [@media(hover:hover)]:block">
          {coarse
            ? 'Arrastra para mover · usa +/− para zoom · tiradores: rango'
            : 'Rueda para zoom · arrastra para mover · doble clic para restablecer'}
        </p>
      </div>

      {/* Pointer surface: touch-action pan-y keeps the page scrolling
          vertically on touch; horizontal drags pan the plot. */}
      <div
        ref={zoom.surfaceRef}
        data-testid="chart-surface"
        className="cursor-grab touch-pan-y select-none active:cursor-grabbing"
        style={{ height }}
        {...zoom.handlers}
      >
        {/* Chart row (§3): the plot enters with opacity + a 4 px rise at
            --motion-chart. Nothing morphs a path afterwards: Recharts keeps
            `isAnimationActive={false}` on every series, and the only update
            motion is the opacity crossfade below. */}
        <div data-testid="chart-enter" className="motion-flat h-full transition-[opacity,transform] duration-[var(--motion-chart,320ms)] ease-[var(--ease-ui)] starting:translate-y-1 starting:opacity-0 motion-reduce:starting:translate-y-0">
          <div
            key={dataSignature}
            data-testid="chart-crossfade"
            className="h-full transition-opacity duration-[var(--motion-fast)] ease-[var(--ease-ui)] starting:opacity-0"
          >
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={rows} margin={CHART_MARGIN}>
                <CartesianGrid {...chartGridProps(palette)} />
                <XAxis
                  dataKey="ts"
                  type="number"
                  scale="time"
                  domain={current}
                  allowDataOverflow
                  /* Keep a tick at each end: when Recharts drops the extremes it
                     places the survivors mid-plot and their labels collide. */
                  interval="preserveStartEnd"
                  minTickGap={96}
                  tickFormatter={xTickFormatter}
                  {...axisProps}
                  tick={<EdgeAwareTick palette={palette} />}
                />

                {/* Axes are direct children: Recharts 2 collects them by walking
                    its children, and an axis in a Fragment was silently dropped. */}
                {axes.map((axis) => (
                  <YAxis
                    key={axis.id}
                    yAxisId={axis.id}
                    orientation={axis.orientation ?? 'left'}
                    domain={axis.domain}
                    width={axis.width}
                    tickCount={axis.tickCount}
                    tickFormatter={axis.tickFormatter}
                    label={chartAxisLabel(
                      palette,
                      axis.label,
                      axis.orientation === 'right' ? 'insideTopRight' : 'insideTopLeft',
                    )}
                    {...axisProps}
                  />
                ))}

                <Tooltip
                  cursor={chartLineCursor(palette)}
                  content={
                    <ChartTooltip
                      title={tooltip.title}
                      format={tooltip.format}
                    />
                  }
                />

                {ordered.map((entry) => {
                  const tooltipType = entry.tooltip === false ? ('none' as const) : undefined
                  const axis = entry.axis ?? axes[0]?.id

                  if (entry.kind === 'area') {
                    return (
                      <Area
                        key={entry.key}
                        yAxisId={axis}
                        type={curve}
                        dataKey={entry.dataKey}
                        name={entry.name}
                        stackId={entry.stackId}
                        stroke="none"
                        fill={entry.color}
                        fillOpacity={entry.fillOpacity ?? 0.16}
                        connectNulls={connectNulls}
                        isAnimationActive={false}
                        tooltipType={tooltipType}
                      />
                    )
                  }

                  if (entry.kind === 'bar') {
                    return (
                      <Bar
                        key={entry.key}
                        yAxisId={axis}
                        dataKey={entry.dataKey}
                        name={entry.name}
                        fill={entry.color}
                        fillOpacity={entry.fillOpacity ?? 0.6}
                        maxBarSize={14}
                        isAnimationActive={false}
                        tooltipType={tooltipType}
                      />
                    )
                  }

                  return (
                    <Line
                      key={entry.key}
                      yAxisId={axis}
                      type={curve}
                      dataKey={entry.dataKey}
                      name={entry.name}
                      stroke={entry.color}
                      strokeWidth={entry.strokeWidth ?? SERIES_WIDTH}
                      strokeDasharray={entry.dash}
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      dot={false}
                      activeDot={{ r: 3, strokeWidth: 0, fill: entry.color }}
                      connectNulls={connectNulls}
                      isAnimationActive={false}
                      tooltipType={tooltipType}
                    />
                  )
                })}

                {rows.length > 1 ? (
                  <ChartBrush
                    rows={rows}
                    palette={palette}
                    startIndex={brush.startIndex}
                    endIndex={brush.endIndex}
                    onSelect={setView}
                  />
                ) : null}
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <SeriesLegend items={legend} onToggle={toggle} label={legendLabel} className="px-1" />
    </div>
  )
}
