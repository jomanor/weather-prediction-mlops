import {
  useMemo,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
  type PointerEvent as ReactPointerEvent,
} from 'react'

import type { Prediction, WeatherPoint } from '@/api/schemas'
import { usePreferences } from '@/app/preferences'
import { Badge } from '@/components/ui/Badge'
import { CHART_FONT, CHART_TABULAR_STYLE } from '@/lib/chart-theme'
import { cn } from '@/lib/cn'
import {
  clamp,
  compassPoint,
  convertPrecipitation,
  convertTemperature,
  convertWind,
  formatDateTimeMs,
  formatNumber,
  formatPercent,
  formatPrecipitation,
  formatTemperature,
  formatTickDateTimeMs,
  formatWind,
  isNum,
  metricUnit,
  temperatureUnit,
} from '@/lib/format'
import { BEAUFORT_BANDS, beaufortBandIndex, buildMeteogramData } from '@/lib/meteogram'

export interface MeteogramChartProps {
  points: readonly WeatherPoint[]
  predictions?: readonly Prediction[]
  city?: string
  className?: string
}

const WIDTH = 680
const HEIGHT = 326
const LEFT = 46
const RIGHT = 662
const PLOT_W = RIGHT - LEFT

const CLOUD_TOP = 14
const CLOUD_BOTTOM = 42
const TEMP_TOP = 58
const TEMP_BOTTOM = 184
const RAIN_TOP = 196
const RAIN_BOTTOM = 244
const WIND_Y = 266
const WIND_TEXT_Y = 285
const AXIS_Y = 310
const MIN_RAIN_LABEL_GAP_PX = 30

function cloudOpacity(cover: number): number {
  if (cover < 25) return 0.14
  if (cover < 55) return 0.3
  if (cover < 80) return 0.5
  return 0.72
}

/** Build contiguous SVG polyline path segments, breaking cleanly on missing values. */
function segmentedPath(points: ReadonlyArray<{ x: number; y: number | null }>): string {
  const parts: string[] = []
  let open = false
  for (const pt of points) {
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
 * Synchronized 4-band Meteogram (Meteoblue / Yr.no inspired):
 * Band A: Cloud ceiling ribbon · Band B: Observed Temp + ML forecast + 80% CI + night shading
 * Band C: Observed Rain (mm) + ML Rain probability (%) · Band D: Directional Wind arrows.
 */
export function MeteogramChart({
  points,
  predictions = [],
  city,
  className,
}: MeteogramChartProps) {
  const { units } = usePreferences()
  const model = useMemo(() => buildMeteogramData(points, predictions), [points, predictions])

  const [showApparent, setShowApparent] = useState(false)
  const [activeIndex, setActiveIndex] = useState<number | null>(null)

  const tempUnit = temperatureUnit(units)
  const windUnitLabel = metricUnit('wind', units)
  const rainUnitLabel = metricUnit('precipitation', units)

  if (model.rows.length === 0) {
    return (
      <p className={cn('px-1 py-6 text-center text-body text-fg-3', className)}>
        Sin observaciones suficientes.
      </p>
    )
  }

  const xOf = (ts: number) =>
    LEFT + ((ts - model.minTs) / Math.max(1, model.maxTs - model.minTs)) * PLOT_W

  const yTemp = (celsius: number) => {
    const ratio = (celsius - model.tempMinC) / Math.max(1, model.tempMaxC - model.tempMinC)
    return TEMP_BOTTOM - clamp(ratio, 0, 1) * (TEMP_BOTTOM - TEMP_TOP)
  }

  const yRainMm = (mm: number) => {
    const ratio = clamp(mm / model.rainMaxMm, 0, 1)
    return RAIN_BOTTOM - ratio * (RAIN_BOTTOM - RAIN_TOP)
  }

  const yRainProb = (prob: number) => {
    const ratio = clamp(prob, 0, 1)
    return RAIN_BOTTOM - ratio * (RAIN_BOTTOM - RAIN_TOP)
  }

  const tempTicks: number[] = []
  const tickCount = 4
  for (let i = 0; i <= tickCount; i += 1) {
    const c = model.tempMinC + ((model.tempMaxC - model.tempMinC) * i) / tickCount
    tempTicks.push(c)
  }

  const observedTempPath = segmentedPath(
    model.rows.map((row) => ({
      x: xOf(row.ts),
      y: row.temperature !== null ? yTemp(row.temperature) : null,
    })),
  )

  const apparentPath = showApparent
    ? segmentedPath(
        model.rows.map((row) => ({
          x: xOf(row.ts),
          y: row.apparentTemperature !== null ? yTemp(row.apparentTemperature) : null,
        })),
      )
    : ''

  /* Connect last observed temperature smoothly to the ML forecast curve. */
  const lastObservedRow = [...model.rows]
    .reverse()
    .find((row) => row.kind === 'observed' && row.temperature !== null)
  const forecastRows = model.rows.filter(
    (row) => row.kind === 'forecast' && row.predictedTemperature !== null,
  )
  const forecastPathPoints: Array<{ x: number; y: number | null }> = []
  if (lastObservedRow && lastObservedRow.temperature !== null && forecastRows.length > 0) {
    forecastPathPoints.push({
      x: xOf(lastObservedRow.ts),
      y: yTemp(lastObservedRow.temperature),
    })
  }
  for (const row of forecastRows) {
    forecastPathPoints.push({
      x: xOf(row.ts),
      y: row.predictedTemperature !== null ? yTemp(row.predictedTemperature) : null,
    })
  }
  const forecastTempPath = segmentedPath(forecastPathPoints)

  /* 80% Conformal Interval polygon over forecast horizons. */
  const ciRows = forecastRows.filter((row) => row.tempLower !== null && row.tempUpper !== null)
  const ciPolygonPoints =
    ciRows.length >= 2
      ? [
          ...ciRows.map((row) => `${xOf(row.ts)},${yTemp(row.tempUpper!)}`),
          ...[...ciRows].reverse().map((row) => `${xOf(row.ts)},${yTemp(row.tempLower!)}`),
        ].join(' ')
      : null

  const barWidth = clamp(PLOT_W / Math.max(12, model.rows.length) - 2, 4, 16)

  /* Peak-prioritized rain bar labels with >= 30 px horizontal clearance so
     consecutive observed `mm` or forecast `%` bars never collide. */
  const rainLabelXByTs = new Map<number, number>()
  const rainLabelCandidates: Array<{ ts: number; x: number; priority: number }> = []
  for (const row of model.rows) {
    if (
      row.kind === 'observed' &&
      row.precipitation !== null &&
      row.precipitation > 0 &&
      row.precipitation >= model.rainMaxMm * 0.45
    ) {
      rainLabelCandidates.push({
        ts: row.ts,
        x: clamp(xOf(row.ts), LEFT + 14, RIGHT - 14),
        priority: row.precipitation / Math.max(0.1, model.rainMaxMm),
      })
    } else if (
      row.kind === 'forecast' &&
      row.predictedRain !== null &&
      row.predictedRain * 100 >= 15
    ) {
      rainLabelCandidates.push({
        ts: row.ts,
        x: clamp(xOf(row.ts), LEFT + 14, RIGHT - 14),
        priority: row.predictedRain,
      })
    }
  }
  rainLabelCandidates.sort((a, b) => b.priority - a.priority || a.x - b.x)
  const placedRainXs: number[] = []
  for (const candidate of rainLabelCandidates) {
    if (placedRainXs.every((px) => Math.abs(px - candidate.x) >= MIN_RAIN_LABEL_GAP_PX)) {
      placedRainXs.push(candidate.x)
      rainLabelXByTs.set(candidate.ts, candidate.x)
    }
  }

  /* Evenly spaced X-axis timestamps (5 ticks). */
  const xTickIndices: number[] = []
  const xTickCount = Math.min(5, model.rows.length)
  if (xTickCount === 1) {
    xTickIndices.push(0)
  } else {
    for (let i = 0; i < xTickCount; i += 1) {
      xTickIndices.push(Math.round((i / (xTickCount - 1)) * (model.rows.length - 1)))
    }
  }

  /* Directional wind arrows sampled by adaptive stride so icons never collide. */
  const windSamples = model.rows.filter(
    (row, idx) => row.kind === 'observed' && row.windSpeed !== null && idx % model.windStride === 0,
  )

  const defaultIndex =
    lastObservedRow !== undefined
      ? model.rows.indexOf(lastObservedRow)
      : model.rows.length - 1
  const currentIndex =
    activeIndex !== null && activeIndex >= 0 && activeIndex < model.rows.length
      ? activeIndex
      : defaultIndex
  const activeRow = model.rows[currentIndex]

  const resolveIndexFromPointer = (event: ReactPointerEvent<SVGSVGElement>) => {
    const rect = event.currentTarget.getBoundingClientRect()
    if (rect.width <= 0) return
    const svgX = ((event.clientX - rect.left) / rect.width) * WIDTH
    const clampedX = clamp(svgX, LEFT, RIGHT)
    const ratio = (clampedX - LEFT) / PLOT_W
    const targetTs = model.minTs + ratio * (model.maxTs - model.minTs)
    let closest = 0
    let bestDiff = Infinity
    for (let i = 0; i < model.rows.length; i += 1) {
      const diff = Math.abs(model.rows[i].ts - targetTs)
      if (diff < bestDiff) {
        bestDiff = diff
        closest = i
      }
    }
    setActiveIndex(closest)
  }

  const onKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (event.key === 'ArrowRight') {
      event.preventDefault()
      setActiveIndex(Math.min(model.rows.length - 1, currentIndex + 1))
    } else if (event.key === 'ArrowLeft') {
      event.preventDefault()
      setActiveIndex(Math.max(0, currentIndex - 1))
    } else if (event.key === 'Home') {
      event.preventDefault()
      setActiveIndex(0)
    } else if (event.key === 'End') {
      event.preventDefault()
      setActiveIndex(model.rows.length - 1)
    }
  }

  const activeX = xOf(activeRow.ts)
  const activeTempY =
    activeRow.temperature !== null
      ? yTemp(activeRow.temperature)
      : activeRow.predictedTemperature !== null
        ? yTemp(activeRow.predictedTemperature)
        : null

  const freezingInDomain = model.tempMinC <= 0 && model.tempMaxC >= 0

  return (
    <div className={cn('min-w-0 max-w-full space-y-2.5', className)}>
      {/* Synchronized readout bar + optional Sensación overlay toggle */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div
          data-testid="meteogram-readout"
          aria-live="polite"
          className="flex min-h-9 min-w-0 flex-1 flex-wrap items-center gap-x-3 gap-y-1 rounded-control border border-line bg-panel-2 px-3 py-1.5 text-caption"
        >
          {activeRow.kind === 'observed' ? (
            <>
              <span className="nums font-semibold text-fg">
                {formatDateTimeMs(activeRow.ts)}
              </span>
              <span className="nums text-fg">
                {formatTemperature(activeRow.temperature, units)}
                {isNum(activeRow.apparentTemperature)
                  ? ` (sens. ${formatTemperature(activeRow.apparentTemperature, units)})`
                  : ''}
              </span>
              {isNum(activeRow.cloudCover) ? (
                <span className="nums text-fg-2">
                  Nubes {formatPercent(activeRow.cloudCover, 0)}
                </span>
              ) : null}
              {isNum(activeRow.precipitation) ? (
                <span className="nums text-rain-4">
                  Lluvia {formatPrecipitation(activeRow.precipitation, units)}
                </span>
              ) : null}
              {isNum(activeRow.windSpeed) ? (
                <span className="nums text-fg-2">
                  Viento {formatWind(activeRow.windSpeed, units)}{' '}
                  {compassPoint(activeRow.windDirection)}
                </span>
              ) : null}
            </>
          ) : (
            <>
              <Badge tone="model" dense>
                Predicción +{activeRow.horizonHours ?? '?'} h
              </Badge>
              <span className="nums font-semibold text-fg">
                {formatDateTimeMs(activeRow.ts)}
              </span>
              <span className="nums text-model">
                {formatTemperature(activeRow.predictedTemperature, units)}
                {isNum(activeRow.tempLower) && isNum(activeRow.tempUpper)
                  ? ` (IC 80%: ${formatTemperature(activeRow.tempLower, units)}–${formatTemperature(activeRow.tempUpper, units)})`
                  : ''}
              </span>
              {isNum(activeRow.predictedRain) ? (
                <span className="nums text-rain-4">
                  Prob. lluvia {formatPercent(activeRow.predictedRain * 100, 0)}
                </span>
              ) : null}
            </>
          )}
        </div>

        {model.hasApparent ? (
          <button
            type="button"
            aria-pressed={showApparent}
            onClick={() => setShowApparent((on) => !on)}
            className={cn(
              'motion-ui min-h-8 shrink-0 cursor-pointer rounded-control border px-2.5 py-1 text-caption font-medium pointer-coarse:min-h-11',
              showApparent
                ? 'border-accent bg-accent-soft text-fg'
                : 'border-line bg-panel text-fg-2 hover:border-line-strong hover:text-fg',
            )}
          >
            Sensación
          </button>
        ) : null}
      </div>

      {/* Responsive 4-band SVG container (scales cleanly without horizontal scroll) */}
      <div
        role="region"
        aria-label={`Meteograma${city ? ` de ${city}` : ''}`}
        tabIndex={0}
        onKeyDown={onKeyDown}
        className="min-w-0 max-w-full overflow-hidden rounded-control border border-line bg-panel focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent"
      >
        <svg
          role="img"
          viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
          aria-label={`Meteograma sincronizado de nubes, temperatura, lluvia y viento${city ? ` para ${city}` : ''}`}
          className="block h-auto w-full min-w-0 select-none"
          onPointerMove={resolveIndexFromPointer}
          onPointerDown={resolveIndexFromPointer}
          onPointerLeave={() => setActiveIndex(null)}
        >
          {/* Shared nighttime column shading across Bands A–C */}
          {model.nightSpans.map((span, idx) => {
            const x1 = clamp(xOf(span.startTs), LEFT, RIGHT)
            const x2 = clamp(xOf(span.endTs), LEFT, RIGHT)
            if (x2 <= x1) return null
            return (
              <rect
                key={`night-${idx}`}
                x={x1}
                y={CLOUD_TOP}
                width={x2 - x1}
                height={RAIN_BOTTOM - CLOUD_TOP}
                fill="var(--panel-2)"
                fillOpacity={0.55}
              />
            )
          })}

          {/* Horizontal band dividers */}
          <line x1={LEFT} y1={CLOUD_BOTTOM + 4} x2={RIGHT} y2={CLOUD_BOTTOM + 4} stroke="var(--line)" strokeWidth={0.75} />
          <line x1={LEFT} y1={RAIN_TOP - 6} x2={RIGHT} y2={RAIN_TOP - 6} stroke="var(--line)" strokeWidth={0.75} />
          <line x1={LEFT} y1={RAIN_BOTTOM + 6} x2={RIGHT} y2={RAIN_BOTTOM + 6} stroke="var(--line)" strokeWidth={0.75} />

          {/* Left gutter band labels */}
          <text x={LEFT - 6} y={CLOUD_TOP + 16} textAnchor="end" fontSize={11} fontFamily={CHART_FONT} fill="var(--fg-3)">
            Nubes
          </text>
          <text x={LEFT - 6} y={TEMP_TOP - 8} textAnchor="end" fontSize={11} fontWeight={600} fontFamily={CHART_FONT} fill="var(--fg-2)">
            {tempUnit}
          </text>
          <text x={LEFT - 6} y={RAIN_TOP + 14} textAnchor="end" fontSize={11} fontFamily={CHART_FONT} fill="var(--fg-3)">
            {rainUnitLabel}
          </text>
          <text x={LEFT - 6} y={WIND_Y + 4} textAnchor="end" fontSize={11} fontFamily={CHART_FONT} fill="var(--fg-3)">
            {windUnitLabel}
          </text>

          {/* Band A — Cloud ceiling bars */}
          {model.rows.map((row) => {
            if (row.cloudCover === null || row.cloudCover <= 0) return null
            const h = (row.cloudCover / 100) * (CLOUD_BOTTOM - CLOUD_TOP - 2)
            return (
              <rect
                key={`cloud-${row.ts}`}
                x={xOf(row.ts) - barWidth / 2}
                y={CLOUD_TOP}
                width={barWidth}
                height={Math.max(2, h)}
                rx={1}
                fill="var(--fg-3)"
                fillOpacity={cloudOpacity(row.cloudCover)}
              />
            )
          })}

          {/* Band B — Temperature grid, 0 °C rule, CI corridor, observed & ML curves */}
          {tempTicks.map((tickC, idx) => {
            const y = yTemp(tickC)
            return (
              <g key={`temp-tick-${idx}`}>
                <line
                  x1={LEFT}
                  y1={y}
                  x2={RIGHT}
                  y2={y}
                  stroke="var(--grid)"
                  strokeDasharray="2 4"
                  strokeWidth={1}
                />
                {idx > 0 && idx < tempTicks.length ? (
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
                    {formatNumber(convertTemperature(tickC, units), 0)}
                  </text>
                ) : null}
              </g>
            )
          })}

          {freezingInDomain ? (
            <line
              x1={LEFT}
              y1={yTemp(0)}
              x2={RIGHT}
              y2={yTemp(0)}
              stroke="var(--rain-4)"
              strokeDasharray="3 2"
              strokeWidth={1}
              strokeOpacity={0.7}
            />
          ) : null}

          {ciPolygonPoints ? (
            <polygon points={ciPolygonPoints} fill="var(--model)" fillOpacity={0.16} />
          ) : null}

          {observedTempPath ? (
            <path
              d={observedTempPath}
              fill="none"
              stroke="var(--obs)"
              strokeWidth={1.75}
              strokeLinejoin="round"
              strokeLinecap="round"
            />
          ) : null}

          {apparentPath ? (
            <path
              d={apparentPath}
              fill="none"
              stroke="var(--accent)"
              strokeWidth={1.25}
              strokeDasharray="2 2"
            />
          ) : null}

          {forecastTempPath ? (
            <path
              d={forecastTempPath}
              fill="none"
              stroke="var(--model)"
              strokeWidth={1.75}
              strokeDasharray="4 3"
              strokeLinejoin="round"
            />
          ) : null}

          {/* Vertical "Ahora" transition marker between observed history and ML forecast */}
          {model.nowTs !== null && model.hasForecast ? (
            <g>
              <line
                x1={xOf(model.nowTs)}
                y1={CLOUD_TOP}
                x2={xOf(model.nowTs)}
                y2={RAIN_BOTTOM}
                stroke="var(--line-strong)"
                strokeDasharray="2 2"
                strokeWidth={1}
              />
              <text
                x={clamp(xOf(model.nowTs), LEFT + 24, RIGHT - 24)}
                y={TEMP_TOP - 4}
                textAnchor="middle"
                fontSize={11}
                fontWeight={600}
                fontFamily={CHART_FONT}
                fill="var(--fg-2)"
              >
                Ahora
              </text>
            </g>
          ) : null}

          {/* Band C — Observed rain bars (mm) & ML rain probability bars (%) */}
          {model.rows.map((row) => {
            if (row.kind === 'observed' && row.precipitation !== null && row.precipitation > 0) {
              const y = yRainMm(row.precipitation)
              const h = Math.max(2, RAIN_BOTTOM - y)
              return (
                <g key={`rain-obs-${row.ts}`}>
                  <rect
                    x={xOf(row.ts) - barWidth / 2}
                    y={y}
                    width={barWidth}
                    height={h}
                    rx={1.5}
                    fill="var(--rain-4)"
                  />
                  {rainLabelXByTs.has(row.ts) ? (
                    <text
                      data-rain-label="observed"
                      x={rainLabelXByTs.get(row.ts)}
                      y={Math.max(RAIN_TOP + 8, y - 3)}
                      textAnchor="middle"
                      fontSize={11}
                      fontFamily={CHART_FONT}
                      fill="var(--rain-4)"
                      style={CHART_TABULAR_STYLE}
                    >
                      {formatNumber(convertPrecipitation(row.precipitation, units), 1)}
                    </text>
                  ) : null}
                </g>
              )
            }
            if (row.kind === 'forecast' && row.predictedRain !== null && row.predictedRain > 0.02) {
              const y = yRainProb(row.predictedRain)
              const h = Math.max(2, RAIN_BOTTOM - y)
              const pct = row.predictedRain * 100
              return (
                <g key={`rain-ml-${row.ts}`}>
                  <rect
                    x={xOf(row.ts) - barWidth / 2}
                    y={y}
                    width={barWidth}
                    height={h}
                    rx={1.5}
                    fill="var(--rain-3)"
                    fillOpacity={0.35}
                    stroke="var(--rain-4)"
                    strokeWidth={1}
                  />
                  {rainLabelXByTs.has(row.ts) ? (
                    <text
                      data-rain-label="forecast"
                      x={rainLabelXByTs.get(row.ts)}
                      y={Math.max(RAIN_TOP + 8, y - 3)}
                      textAnchor="middle"
                      fontSize={11}
                      fontFamily={CHART_FONT}
                      fill="var(--rain-4)"
                      style={CHART_TABULAR_STYLE}
                    >
                      {formatPercent(pct, 0)}
                    </text>
                  ) : null}
                </g>
              )
            }
            return null
          })}

          {/* Band D — Directional Wind arrows + integer speed */}
          {windSamples.map((row) => {
            const x = xOf(row.ts)
            const speed = row.windSpeed ?? 0
            const dir = row.windDirection ?? 0
            const color = BEAUFORT_BANDS[beaufortBandIndex(speed)].token
            return (
              <g key={`wind-${row.ts}`} transform={`translate(${x}, ${WIND_Y})`}>
                <g transform={`rotate(${dir})`}>
                  <path
                    d="M 0 -5 L 0 5 M -3 1 L 0 5 L 3 1"
                    fill="none"
                    stroke={color}
                    strokeWidth={1.5}
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </g>
                <text
                  x={0}
                  y={WIND_TEXT_Y - WIND_Y}
                  textAnchor="middle"
                  fontSize={11}
                  fontFamily={CHART_FONT}
                  fill="var(--fg-2)"
                  style={CHART_TABULAR_STYLE}
                >
                  {formatNumber(convertWind(speed, units), 0)}
                </text>
              </g>
            )
          })}

          {/* Shared X-axis timestamps */}
          {xTickIndices.map((idx, i) => {
            const row = model.rows[idx]
            const x = xOf(row.ts)
            const anchor = i === 0 ? 'start' : i === xTickIndices.length - 1 ? 'end' : 'middle'
            return (
              <text
                key={`x-tick-${row.ts}-${i}`}
                x={x}
                y={AXIS_Y}
                textAnchor={anchor}
                fontSize={11}
                fontFamily={CHART_FONT}
                fill="var(--fg-3)"
                style={CHART_TABULAR_STYLE}
              >
                {formatTickDateTimeMs(row.ts)}
              </text>
            )
          })}

          {/* Synchronized vertical crosshair & active point marker */}
          <line
            x1={activeX}
            y1={CLOUD_TOP}
            x2={activeX}
            y2={WIND_TEXT_Y + 4}
            stroke="var(--accent)"
            strokeWidth={1}
            strokeDasharray="2 2"
            className="pointer-events-none"
          />
          {activeTempY !== null ? (
            <circle
              cx={activeX}
              cy={activeTempY}
              r={3.5}
              fill={activeRow.kind === 'forecast' ? 'var(--model)' : 'var(--obs)'}
              stroke="var(--panel)"
              strokeWidth={1.5}
              className="pointer-events-none"
            />
          ) : null}
        </svg>
      </div>

      {/* Compact legend */}
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 px-1 text-caption text-fg-3">
        <span className="inline-flex items-center gap-1.5">
          <span aria-hidden="true" className="inline-block h-0.5 w-3.5 bg-obs" />
          Temp. observada
        </span>
        {model.hasForecast ? (
          <span className="inline-flex items-center gap-1.5">
            <span aria-hidden="true" className="inline-block h-0.5 w-3.5 border-t-2 border-dashed border-model" />
            Predicción ML e IC 80%
          </span>
        ) : null}
        <span className="inline-flex items-center gap-1.5">
          <span aria-hidden="true" className="inline-block h-2.5 w-2.5 rounded-chip bg-rain-4" />
          Lluvia ({rainUnitLabel}) y prob. ML (%)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span aria-hidden="true" className="inline-block h-2.5 w-2.5 rounded-chip bg-panel-2 border border-line" />
          Noche
        </span>
      </div>
    </div>
  )
}
