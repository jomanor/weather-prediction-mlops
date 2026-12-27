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
  formatDateTimeMs,
  formatNumber,
  formatPressure,
  formatTickDateTimeMs,
  isNum,
} from '@/lib/format'
import {
  BAROMETER_MAX_HPA,
  BAROMETER_MIN_HPA,
  STANDARD_PRESSURE_HPA,
  analyzePressure,
  convertPressure,
  formatPressureDelta,
  formatPressureValue,
  pressureToAngle,
  pressureUnit,
} from '@/lib/barometer'

export interface BarometerGaugeProps {
  points: readonly WeatherPoint[]
  city?: string
  className?: string
}

const DIAL_W = 260
const DIAL_H = 158
const CX = 130
const CY = 114
const R = 84

const TRACE_W = 360
const TRACE_H = 84
const TRACE_LEFT = 8
const TRACE_RIGHT = 352
const TRACE_TOP = 10
const TRACE_BOTTOM = 62

function polar(angleDeg: number, radius: number) {
  const rad = ((angleDeg - 90) * Math.PI) / 180
  return { x: CX + radius * Math.cos(rad), y: CY + radius * Math.sin(rad) }
}

function arcPath(startAngle: number, endAngle: number, radius: number): string {
  const start = polar(startAngle, radius)
  const end = polar(endAngle, radius)
  const largeArc = endAngle - startAngle > 180 ? 1 : 0
  return `M ${start.x} ${start.y} A ${radius} ${radius} 0 ${largeArc} 1 ${end.x} ${end.y}`
}

const MAJOR_HPA_TICKS = [990, 1000, 1013, 1025, 1035] as const

/**
 * Editorial SVG Barometer (`985..1040 hPa`) with WMO 3-hour synoptic tendency
 * badge in plain Spanish and an interactive 24-hour barograph trace.
 */
export function BarometerGauge({ points, city, className }: BarometerGaugeProps) {
  const { units } = usePreferences()
  const analysis = useMemo(() => analyzePressure(points), [points])
  const [activeIndex, setActiveIndex] = useState<number | null>(null)

  const unit = pressureUnit(units)

  if (analysis.currentHpa === null) {
    return (
      <p className={cn('px-1 py-6 text-center text-body text-fg-3', className)}>
        Sin lecturas de presión atmosférica en esta ventana.
      </p>
    )
  }

  const needleAngle = pressureToAngle(analysis.currentHpa)
  const needleTip = polar(needleAngle, R - 14)
  const needleTail = polar(needleAngle + 180, 12)
  const prev3hDot =
    analysis.previous3hHpa !== null ? polar(pressureToAngle(analysis.previous3hHpa), R) : null
  const standardAngle = pressureToAngle(STANDARD_PRESSURE_HPA)
  const stdOuter = polar(standardAngle, R + 7)
  const stdLeft = polar(standardAngle - 2.5, R + 12)
  const stdRight = polar(standardAngle + 2.5, R + 12)

  /* 24h Barograph geometry */
  const trace = analysis.trace
  const minTs = trace[0].ts
  const maxTs = trace[trace.length - 1].ts === minTs ? minTs + 3_600_000 : trace[trace.length - 1].ts
  const minP = (analysis.min24hHpa ?? analysis.currentHpa) - 1.5
  const maxP = (analysis.max24hHpa ?? analysis.currentHpa) + 1.5
  const spanP = Math.max(3, maxP - minP)

  const tx = (ts: number) =>
    TRACE_LEFT + ((ts - minTs) / Math.max(1, maxTs - minTs)) * (TRACE_RIGHT - TRACE_LEFT)
  const ty = (hpa: number) =>
    TRACE_BOTTOM - clamp((hpa - minP) / spanP, 0, 1) * (TRACE_BOTTOM - TRACE_TOP)

  const traceLine = trace
    .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${tx(pt.ts)} ${ty(pt.hpa)}`)
    .join(' ')
  const traceArea =
    trace.length >= 2
      ? `${traceLine} L ${tx(trace[trace.length - 1].ts)} ${TRACE_BOTTOM} L ${tx(trace[0].ts)} ${TRACE_BOTTOM} Z`
      : ''

  const currentIdx =
    activeIndex !== null && activeIndex >= 0 && activeIndex < trace.length
      ? activeIndex
      : trace.length - 1
  const activePoint = trace[currentIdx]
  const showStandardLine = STANDARD_PRESSURE_HPA >= minP && STANDARD_PRESSURE_HPA <= maxP

  const resolveTracePointer = (event: ReactPointerEvent<SVGSVGElement>) => {
    const rect = event.currentTarget.getBoundingClientRect()
    if (rect.width <= 0) return
    const svgX = ((event.clientX - rect.left) / rect.width) * TRACE_W
    const ratio = clamp((svgX - TRACE_LEFT) / (TRACE_RIGHT - TRACE_LEFT), 0, 1)
    const targetTs = minTs + ratio * (maxTs - minTs)
    let closest = 0
    let bestDiff = Infinity
    for (let i = 0; i < trace.length; i += 1) {
      const diff = Math.abs(trace[i].ts - targetTs)
      if (diff < bestDiff) {
        bestDiff = diff
        closest = i
      }
    }
    setActiveIndex(closest)
  }

  const onTraceKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (event.key === 'ArrowRight') {
      event.preventDefault()
      setActiveIndex(Math.min(trace.length - 1, currentIdx + 1))
    } else if (event.key === 'ArrowLeft') {
      event.preventDefault()
      setActiveIndex(Math.max(0, currentIdx - 1))
    } else if (event.key === 'Home') {
      event.preventDefault()
      setActiveIndex(0)
    } else if (event.key === 'End') {
      event.preventDefault()
      setActiveIndex(trace.length - 1)
    }
  }

  return (
    <div className={cn('flex min-w-0 flex-col gap-3', className)}>
      {/* Editorial 240° SVG Arc Barometer */}
      <div className="flex flex-col items-center">
        <svg
          role="img"
          viewBox={`0 0 ${DIAL_W} ${DIAL_H}`}
          aria-label={`Barómetro${city ? ` de ${city}` : ''}: ${formatPressure(analysis.currentHpa, units)}, tendencia ${analysis.badgeLabel}`}
          className="h-40 w-full max-w-[16.5rem]"
        >
          {/* Three discrete pressure regime arc tracks */}
          <path
            d={arcPath(pressureToAngle(BAROMETER_MIN_HPA), pressureToAngle(1005), R)}
            fill="none"
            stroke="var(--bad)"
            strokeOpacity={0.38}
            strokeWidth={7}
            strokeLinecap="butt"
          />
          <path
            d={arcPath(pressureToAngle(1005), pressureToAngle(1020), R)}
            fill="none"
            stroke="var(--line-strong)"
            strokeOpacity={0.55}
            strokeWidth={7}
            strokeLinecap="butt"
          />
          <path
            d={arcPath(pressureToAngle(1020), pressureToAngle(BAROMETER_MAX_HPA), R)}
            fill="none"
            stroke="var(--accent)"
            strokeOpacity={0.45}
            strokeWidth={7}
            strokeLinecap="butt"
          />

          {/* Radial ticks every 5 hPa */}
          {Array.from({ length: 12 }, (_, i) => BAROMETER_MIN_HPA + i * 5).map((hpa) => {
            const angle = pressureToAngle(hpa)
            const isMajor = hpa % 10 === 0
            const p1 = polar(angle, R - (isMajor ? 8 : 5))
            const p2 = polar(angle, R + 3)
            return (
              <line
                key={hpa}
                x1={p1.x}
                y1={p1.y}
                x2={p2.x}
                y2={p2.y}
                stroke="var(--fg-3)"
                strokeWidth={isMajor ? 1.25 : 0.75}
              />
            )
          })}

          {/* Standard sea-level 1013 hPa marker triangle */}
          <polygon
            points={`${stdOuter.x},${stdOuter.y} ${stdLeft.x},${stdLeft.y} ${stdRight.x},${stdRight.y}`}
            fill="var(--fg-2)"
          />

          {/* Major numeric dial labels */}
          {MAJOR_HPA_TICKS.map((hpa) => {
            const pt = polar(pressureToAngle(hpa), R - 19)
            const label =
              units === 'imperial'
                ? formatNumber(convertPressure(hpa, units), 1)
                : formatNumber(hpa, 0)
            return (
              <text
                key={`lbl-${hpa}`}
                x={pt.x}
                y={pt.y}
                textAnchor="middle"
                dominantBaseline="central"
                fontSize={11}
                fontFamily={CHART_FONT}
                fill="var(--fg-3)"
                style={CHART_TABULAR_STYLE}
              >
                {label}
              </text>
            )
          })}

          {/* 3-hour reference ghost dot on rim */}
          {prev3hDot ? (
            <circle
              cx={prev3hDot.x}
              cy={prev3hDot.y}
              r={3.5}
              fill="var(--panel)"
              stroke="var(--fg-2)"
              strokeWidth={1.5}
            />
          ) : null}

          {/* Barometer needle */}
          <line
            x1={needleTail.x}
            y1={needleTail.y}
            x2={needleTip.x}
            y2={needleTip.y}
            stroke="var(--fg)"
            strokeWidth={2}
            strokeLinecap="round"
          />
          <circle cx={CX} cy={CY} r={4} fill="var(--fg)" stroke="var(--panel)" strokeWidth={1.5} />

          {/* Center readout figure */}
          <text
            x={CX}
            y={CY + 24}
            textAnchor="middle"
            fontSize={18}
            fontWeight={600}
            fontFamily={CHART_FONT}
            fill="var(--fg)"
            style={CHART_TABULAR_STYLE}
          >
            {formatPressureValue(analysis.currentHpa, units)}
          </text>
          <text
            x={CX}
            y={CY + 38}
            textAnchor="middle"
            fontSize={11}
            fontFamily={CHART_FONT}
            fill="var(--fg-3)"
            style={CHART_TABULAR_STYLE}
          >
            {isNum(analysis.delta3hHpa)
              ? `${unit} · ${formatPressureDelta(analysis.delta3hHpa, units)} / 3 h`
              : unit}
          </text>
        </svg>
      </div>

      {/* Plain-Spanish synoptic tendency strip */}
      <div className="space-y-1.5 rounded-control border border-line bg-panel-2/40 px-3 py-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <Badge tone={analysis.tone}>{analysis.badgeLabel}</Badge>
          <Badge tone="neutral" dense>
            {analysis.regimeLabel}
          </Badge>
        </div>
        <p className="text-caption text-fg-2">{analysis.synopticNote}</p>
      </div>

      {/* 24-hour Barograph trace */}
      <div className="space-y-1.5">
        <div className="nums flex items-center justify-between text-caption text-fg-3">
          <span>Barógrafo reciente</span>
          <span>
            Mín {formatPressure(analysis.min24hHpa, units)} · Máx{' '}
            {formatPressure(analysis.max24hHpa, units)}
          </span>
        </div>

        <div
          role="region"
          aria-label="Barógrafo de presión"
          tabIndex={0}
          onKeyDown={onTraceKeyDown}
          className="rounded-control border border-line bg-panel focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent"
        >
          <svg
            role="img"
            viewBox={`0 0 ${TRACE_W} ${TRACE_H}`}
            aria-label="Evolución reciente de presión atmosférica"
            className="block h-auto w-full select-none"
            onPointerMove={resolveTracePointer}
            onPointerDown={resolveTracePointer}
            onPointerLeave={() => setActiveIndex(null)}
          >
            {showStandardLine ? (
              <line
                x1={TRACE_LEFT}
                y1={ty(STANDARD_PRESSURE_HPA)}
                x2={TRACE_RIGHT}
                y2={ty(STANDARD_PRESSURE_HPA)}
                stroke="var(--line-strong)"
                strokeDasharray="2 3"
                strokeWidth={0.75}
              />
            ) : null}
            {traceArea ? <path d={traceArea} fill="var(--accent)" fillOpacity={0.09} /> : null}
            {traceLine ? (
              <path
                d={traceLine}
                fill="none"
                stroke="var(--obs)"
                strokeWidth={1.6}
                strokeLinejoin="round"
              />
            ) : null}

            <line
              x1={tx(activePoint.ts)}
              y1={TRACE_TOP}
              x2={tx(activePoint.ts)}
              y2={TRACE_BOTTOM}
              stroke="var(--accent)"
              strokeDasharray="2 2"
              strokeWidth={1}
              className="pointer-events-none"
            />
            <circle
              cx={tx(activePoint.ts)}
              cy={ty(activePoint.hpa)}
              r={3}
              fill="var(--obs)"
              stroke="var(--panel)"
              strokeWidth={1.5}
              className="pointer-events-none"
            />

            <text
              x={TRACE_LEFT}
              y={TRACE_H - 5}
              textAnchor="start"
              fontSize={11}
              fontFamily={CHART_FONT}
              fill="var(--fg-3)"
              style={CHART_TABULAR_STYLE}
            >
              {formatTickDateTimeMs(trace[0].ts)}
            </text>
            <text
              x={TRACE_RIGHT}
              y={TRACE_H - 5}
              textAnchor="end"
              fontSize={11}
              fontFamily={CHART_FONT}
              fill="var(--fg-3)"
              style={CHART_TABULAR_STYLE}
            >
              {formatTickDateTimeMs(trace[trace.length - 1].ts)}
            </text>
          </svg>
        </div>

        <div
          data-testid="barometer-readout"
          aria-live="polite"
          className="nums flex items-center justify-between gap-2 rounded-control border border-line bg-panel-2 px-3 py-1.5 text-caption"
        >
          <span className="font-semibold text-fg">{formatDateTimeMs(activePoint.ts)}</span>
          <span className="font-semibold text-fg">{formatPressure(activePoint.hpa, units)}</span>
        </div>
      </div>
    </div>
  )
}
