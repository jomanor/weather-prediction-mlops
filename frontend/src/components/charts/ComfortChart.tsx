import {
  useMemo,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
  type PointerEvent as ReactPointerEvent,
} from 'react'

import type { WeatherPoint } from '@/api/schemas'
import { usePreferences } from '@/app/preferences'
import { Badge } from '@/components/ui/Badge'
import { CHART_FONT, CHART_TABULAR_STYLE } from '@/lib/chart-theme'
import { cn } from '@/lib/cn'
import {
  clamp,
  convertTemperature,
  EMPTY,
  formatDateTimeMs,
  formatNumber,
  formatPercent,
  formatTemperature,
  formatTickDateTimeMs,
  isNum,
  temperatureUnit,
} from '@/lib/format'
import {
  COMFORT_SEGMENTS,
  buildComfortSeries,
  describeDewPointComfort,
  dewPointSpreadNote,
  explainApparentDelta,
} from '@/lib/meteo-comfort'

export interface ComfortChartProps {
  points: readonly WeatherPoint[]
  city?: string
  className?: string
}

const WIDTH = 460
const HEIGHT = 154
const LEFT = 38
const RIGHT = 448
const TOP = 14
const BOTTOM = 126
const PLOT_W = RIGHT - LEFT
const PLOT_H = BOTTOM - TOP

function polylinePath(coords: ReadonlyArray<{ x: number; y: number | null }>): string {
  const parts: string[] = []
  let open = false
  for (const pt of coords) {
    if (pt.y === null) {
      open = false
      continue
    }
    parts.push(`${open ? 'L' : 'M'} ${pt.x} ${pt.y}`)
    open = true
  }
  return parts.join(' ')
}

/**
 * Thermal Comfort & Dew Point view (WeatherSpark + Apple Weather inspired):
 * Air Temperature vs. Apparent Temperature vs. Dew Point + 4-band proportional
 * comfort gauge (`Seco / Agradable / Húmedo / Bochorno`).
 */
export function ComfortChart({ points, city, className }: ComfortChartProps) {
  const { units } = usePreferences()
  const series = useMemo(() => buildComfortSeries(points), [points])
  const [activeIndex, setActiveIndex] = useState<number | null>(null)

  const unit = temperatureUnit(units)

  if (series.rows.length === 0 || !series.latest) {
    return (
      <p className={cn('px-1 py-6 text-center text-body text-fg-3', className)}>
        Sin observaciones de temperatura y humedad para calcular el confort térmico.
      </p>
    )
  }

  const currentIdx =
    activeIndex !== null && activeIndex >= 0 && activeIndex < series.rows.length
      ? activeIndex
      : series.rows.length - 1
  const active = series.rows[currentIdx]
  const latest = series.latest

  const comfort =
    active.dewPoint !== null ? describeDewPointComfort(active.dewPoint) : null
  const deltaExplanation =
    active.temperature !== null && active.apparent !== null
      ? explainApparentDelta(active.temperature, active.apparent, units)
      : null
  const spreadWarning =
    active.temperature !== null && active.dewPoint !== null
      ? dewPointSpreadNote(active.temperature, active.dewPoint)
      : null

  const minTs = series.rows[0].ts
  const maxTs =
    series.rows[series.rows.length - 1].ts === minTs
      ? minTs + 3_600_000
      : series.rows[series.rows.length - 1].ts

  const xOf = (ts: number) => LEFT + ((ts - minTs) / Math.max(1, maxTs - minTs)) * PLOT_W
  const yOf = (c: number) => {
    const ratio = (c - series.minTempC) / Math.max(1, series.maxTempC - series.minTempC)
    return BOTTOM - clamp(ratio, 0, 1) * PLOT_H
  }

  const tempPath = polylinePath(
    series.rows.map((r) => ({ x: xOf(r.ts), y: r.temperature !== null ? yOf(r.temperature) : null })),
  )
  const apparentPath = polylinePath(
    series.rows.map((r) => ({ x: xOf(r.ts), y: r.apparent !== null ? yOf(r.apparent) : null })),
  )
  const dewPath = polylinePath(
    series.rows.map((r) => ({ x: xOf(r.ts), y: r.dewPoint !== null ? yOf(r.dewPoint) : null })),
  )

  /* Soft saturation band between Air Temp and Dew Point where both exist. */
  const spreadRows = series.rows.filter((r) => r.temperature !== null && r.dewPoint !== null)
  const spreadPolygon =
    spreadRows.length >= 2
      ? [
          ...spreadRows.map((r) => `${xOf(r.ts)},${yOf(r.temperature!)}`),
          ...[...spreadRows].reverse().map((r) => `${xOf(r.ts)},${yOf(r.dewPoint!)}`),
        ].join(' ')
      : null

  const yTicks = [
    series.minTempC,
    (series.minTempC + series.maxTempC) / 2,
    series.maxTempC,
  ]

  const resolveFromPointer = (event: ReactPointerEvent<SVGSVGElement>) => {
    const rect = event.currentTarget.getBoundingClientRect()
    if (rect.width <= 0) return
    const svgX = ((event.clientX - rect.left) / rect.width) * WIDTH
    const ratio = clamp((svgX - LEFT) / PLOT_W, 0, 1)
    const targetTs = minTs + ratio * (maxTs - minTs)
    let best = 0
    let bestDiff = Infinity
    for (let i = 0; i < series.rows.length; i += 1) {
      const diff = Math.abs(series.rows[i].ts - targetTs)
      if (diff < bestDiff) {
        bestDiff = diff
        best = i
      }
    }
    setActiveIndex(best)
  }

  const onKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (event.key === 'ArrowRight') {
      event.preventDefault()
      setActiveIndex(Math.min(series.rows.length - 1, currentIdx + 1))
    } else if (event.key === 'ArrowLeft') {
      event.preventDefault()
      setActiveIndex(Math.max(0, currentIdx - 1))
    } else if (event.key === 'Home') {
      event.preventDefault()
      setActiveIndex(0)
    } else if (event.key === 'End') {
      event.preventDefault()
      setActiveIndex(series.rows.length - 1)
    }
  }

  return (
    <div className={cn('min-w-0 space-y-3', className)}>
      {/* Hero Metric Trio + Comfort Badge */}
      <div className="flex flex-wrap items-start justify-between gap-2">
        <dl className="grid min-w-0 flex-1 grid-cols-3 gap-2">
          <div className="min-w-0 rounded-control border border-line bg-panel-2/40 px-2.5 py-2">
            <dt className="label truncate">Temperatura</dt>
            <dd className="nums mt-0.5 truncate text-numeric font-semibold text-fg">
              {formatTemperature(active.temperature, units)}
            </dd>
          </div>
          <div className="min-w-0 rounded-control border border-line bg-panel-2/40 px-2.5 py-2">
            <dt className="label truncate">Sensación</dt>
            <dd className="nums mt-0.5 truncate text-numeric font-semibold text-accent">
              {formatTemperature(active.apparent, units)}
            </dd>
          </div>
          <div className="min-w-0 rounded-control border border-line bg-panel-2/40 px-2.5 py-2">
            <dt className="label truncate">Punto de rocío</dt>
            <dd className="nums mt-0.5 truncate text-numeric font-semibold text-rain-4">
              {formatTemperature(active.dewPoint, units)}
            </dd>
          </div>
        </dl>
        {comfort ? (
          <Badge tone={comfort.tone} className="shrink-0">
            {comfort.label}
          </Badge>
        ) : null}
      </div>

      {/* Plain-Spanish explanation */}
      <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 text-caption text-fg-2">
        <span>
          {[comfort?.summary, deltaExplanation].filter(Boolean).join(' · ') ||
            `Última lectura ${formatDateTimeMs(latest.ts)}`}
        </span>
        {spreadWarning ? (
          <Badge tone="warn" dense>
            {spreadWarning}
          </Badge>
        ) : null}
      </div>

      {/* 4-segment discrete WeatherSpark Dew-Point Comfort Gauge (zero gradients) */}
      <div className="space-y-1">
        <div className="flex items-center justify-between text-caption text-fg-3">
          <span>Escala de punto de rocío ({unit})</span>
          <span className="nums">
            Humedad {isNum(active.humidity) ? formatPercent(active.humidity, 0) : EMPTY}
          </span>
        </div>
        <div
          data-testid="comfort-gauge"
          className="relative flex h-3 w-full overflow-visible rounded-chip border border-line bg-panel-2"
        >
          {COMFORT_SEGMENTS.map((segment, idx) => (
            <div
              key={segment.id}
              style={{
                width: `${segment.widthPct}%`,
                background: segment.token,
                opacity: comfort?.id === segment.id ? 0.65 : 0.25,
              }}
              className={cn(
                'h-full',
                idx === 0 && 'rounded-l-chip',
                idx === COMFORT_SEGMENTS.length - 1 && 'rounded-r-chip',
                idx > 0 && 'border-l border-panel',
              )}
              title={`${segment.label}: ${formatNumber(convertTemperature(segment.minC, units), 0)}–${formatNumber(convertTemperature(segment.maxC, units), 0)} ${unit}`}
            />
          ))}
          {comfort ? (
            <span
              aria-hidden="true"
              style={{ left: `${comfort.gaugeRatio * 100}%` }}
              className="pointer-events-none absolute top-1/2 h-4 w-1.5 -translate-x-1/2 -translate-y-1/2 rounded-chip bg-fg ring-2 ring-panel"
            />
          ) : null}
        </div>
        <div className="flex justify-between text-caption text-fg-3">
          {COMFORT_SEGMENTS.map((segment) => (
            <span
              key={segment.id}
              className={cn(comfort?.id === segment.id && 'font-semibold text-fg')}
            >
              {segment.label}
            </span>
          ))}
        </div>
      </div>

      {/* Synchronized 3-series SVG trace */}
      <div
        role="region"
        aria-label={`Evolución térmica y punto de rocío${city ? ` de ${city}` : ''}`}
        tabIndex={0}
        onKeyDown={onKeyDown}
        className="rounded-control border border-line bg-panel focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent"
      >
        <svg
          role="img"
          viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
          aria-label={`Gráfica de temperatura, sensación térmica y punto de rocío${city ? ` en ${city}` : ''}`}
          className="block h-auto w-full select-none"
          onPointerMove={resolveFromPointer}
          onPointerDown={resolveFromPointer}
          onPointerLeave={() => setActiveIndex(null)}
        >
          {yTicks.map((tickC, i) => {
            const y = yOf(tickC)
            return (
              <g key={`ctick-${i}`}>
                <line
                  x1={LEFT}
                  y1={y}
                  x2={RIGHT}
                  y2={y}
                  stroke="var(--grid)"
                  strokeDasharray="2 4"
                  strokeWidth={1}
                />
                <text
                  x={LEFT - 6}
                  y={y}
                  textAnchor="end"
                  dominantBaseline="central"
                  fontSize={11}
                  fontFamily={CHART_FONT}
                  fill="var(--fg-3)"
                  style={CHART_TABULAR_STYLE}
                >
                  {formatNumber(convertTemperature(tickC, units), 0)}°
                </text>
              </g>
            )
          })}

          {spreadPolygon ? (
            <polygon points={spreadPolygon} fill="var(--rain-2)" fillOpacity={0.18} />
          ) : null}

          {dewPath ? (
            <path d={dewPath} fill="none" stroke="var(--rain-4)" strokeWidth={1.5} />
          ) : null}
          {apparentPath ? (
            <path
              d={apparentPath}
              fill="none"
              stroke="var(--accent)"
              strokeWidth={1.4}
              strokeDasharray="4 2"
            />
          ) : null}
          {tempPath ? (
            <path d={tempPath} fill="none" stroke="var(--obs)" strokeWidth={1.75} />
          ) : null}

          {/* X-axis start / end ticks */}
          <text
            x={LEFT}
            y={HEIGHT - 8}
            textAnchor="start"
            fontSize={11}
            fontFamily={CHART_FONT}
            fill="var(--fg-3)"
            style={CHART_TABULAR_STYLE}
          >
            {formatTickDateTimeMs(series.rows[0].ts)}
          </text>
          <text
            x={RIGHT}
            y={HEIGHT - 8}
            textAnchor="end"
            fontSize={11}
            fontFamily={CHART_FONT}
            fill="var(--fg-3)"
            style={CHART_TABULAR_STYLE}
          >
            {formatTickDateTimeMs(series.rows[series.rows.length - 1].ts)}
          </text>

          {/* Scrub crosshair */}
          <line
            x1={xOf(active.ts)}
            y1={TOP}
            x2={xOf(active.ts)}
            y2={BOTTOM}
            stroke="var(--accent)"
            strokeWidth={1}
            strokeDasharray="2 2"
            className="pointer-events-none"
          />
          {active.temperature !== null ? (
            <circle
              cx={xOf(active.ts)}
              cy={yOf(active.temperature)}
              r={3}
              fill="var(--obs)"
              stroke="var(--panel)"
              strokeWidth={1.5}
              className="pointer-events-none"
            />
          ) : null}
          {active.dewPoint !== null ? (
            <circle
              cx={xOf(active.ts)}
              cy={yOf(active.dewPoint)}
              r={3}
              fill="var(--rain-4)"
              stroke="var(--panel)"
              strokeWidth={1.5}
              className="pointer-events-none"
            />
          ) : null}
        </svg>
      </div>

      {/* Interactive scrub readout */}
      <div
        data-testid="comfort-readout"
        aria-live="polite"
        className="nums flex flex-wrap items-center justify-between gap-x-3 gap-y-1 rounded-control border border-line bg-panel-2 px-3 py-1.5 text-caption"
      >
        <span className="font-semibold text-fg">{formatDateTimeMs(active.ts)}</span>
        <span className="flex flex-wrap items-center gap-x-3 gap-y-0.5 text-fg-2">
          <span>Temp {formatTemperature(active.temperature, units)}</span>
          <span className="text-accent">Sens. {formatTemperature(active.apparent, units)}</span>
          <span className="text-rain-4">Rocío {formatTemperature(active.dewPoint, units)}</span>
        </span>
      </div>
    </div>
  )
}
