import { Sunrise, Sunset } from 'lucide-react'
import {
  useEffect,
  useMemo,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
  type PointerEvent as ReactPointerEvent,
} from 'react'

import { Badge } from '@/components/ui/Badge'
import { CHART_FONT, CHART_TABULAR_STYLE } from '@/lib/chart-theme'
import { cn } from '@/lib/cn'
import { clamp, formatNumber } from '@/lib/format'
import {
  computeSolarDay,
  formatDurationMinutes,
  formatSignedMinutes,
  formatTimeInZone,
  localMidnightUtcMs,
  sampleSolarCurve,
  solarPhaseMeta,
} from '@/lib/solar'

export interface SolarClockProps {
  latitude: number
  longitude: number
  city?: string
  /** Injectable reference clock for deterministic testing; defaults to live minute clock. */
  now?: Date
  className?: string
}

const WIDTH = 420
const HEIGHT = 172
const LEFT = 18
const RIGHT = 402
const PLOT_W = RIGHT - LEFT
const SKY_TOP = 18
const HORIZON_Y = 108
const NIGHT_BOTTOM = 152

/**
 * Pure NOAA astronomical Solar Clock & Daylight Arc (Apple Weather / SunCalc inspired).
 * Zero API calls: runs from station coordinates with interactive 24-hour scrubbing.
 */
export function SolarClock({ latitude, longitude, city, now, className }: SolarClockProps) {
  const [liveDate, setLiveDate] = useState<Date>(() => now ?? new Date())
  const [scrubIndex, setScrubIndex] = useState<number | null>(null)

  useEffect(() => {
    if (now) return
    const tick = () => {
      if (!document.hidden) setLiveDate(new Date())
    }
    const timer = window.setInterval(tick, 60_000)
    return () => window.clearInterval(timer)
  }, [now])

  const referenceDate = now ?? liveDate

  const summary = useMemo(
    () => computeSolarDay(referenceDate, latitude, longitude),
    [referenceDate, latitude, longitude],
  )

  const curve = useMemo(
    () => sampleSolarCurve(referenceDate, latitude, longitude, 48),
    [referenceDate, latitude, longitude],
  )

  const midnightMs = useMemo(
    () => localMidnightUtcMs(referenceDate, summary.timeZone),
    [referenceDate, summary.timeZone],
  )

  const maxAltScale = Math.max(35, summary.maxAltitudeDeg + 8)
  const minAltScale = Math.min(-24, Math.min(...curve.map((s) => s.altitudeDeg)) - 4)

  const xOfMinute = (minuteOfDay: number) => LEFT + (clamp(minuteOfDay, 0, 1440) / 1440) * PLOT_W

  const yOfAltitude = (altDeg: number) => {
    if (altDeg >= 0) {
      return HORIZON_Y - clamp(altDeg / maxAltScale, 0, 1) * (HORIZON_Y - SKY_TOP)
    }
    return HORIZON_Y + clamp(altDeg / minAltScale, 0, 1) * (NIGHT_BOTTOM - HORIZON_Y)
  }

  const xOfDate = (date: Date | null): number | null => {
    if (!date) return null
    const mins = (date.getTime() - midnightMs) / 60_000
    return xOfMinute(mins)
  }

  const fullPath = curve
    .map((sample, i) => `${i === 0 ? 'M' : 'L'} ${xOfMinute(sample.minuteOfDay)} ${yOfAltitude(sample.altitudeDeg)}`)
    .join(' ')

  /* Daytime filled dome where altitude >= -0.833°. */
  const daySamples = curve.filter((s) => s.altitudeDeg >= -0.833)
  const dayAreaPath =
    daySamples.length >= 2
      ? [
          `M ${xOfMinute(daySamples[0].minuteOfDay)} ${HORIZON_Y}`,
          ...daySamples.map(
            (s) => `L ${xOfMinute(s.minuteOfDay)} ${yOfAltitude(Math.max(0, s.altitudeDeg))}`,
          ),
          `L ${xOfMinute(daySamples[daySamples.length - 1].minuteOfDay)} ${HORIZON_Y} Z`,
        ].join(' ')
      : ''

  /* Elapsed daytime arc from sunrise up to current time. */
  const elapsedSamples = daySamples.filter((s) => s.minuteOfDay <= summary.currentMinuteOfDay)
  const elapsedDayPath =
    elapsedSamples.length >= 2
      ? elapsedSamples
          .map(
            (s, i) =>
              `${i === 0 ? 'M' : 'L'} ${xOfMinute(s.minuteOfDay)} ${yOfAltitude(s.altitudeDeg)}`,
          )
          .join(' ')
      : ''

  const nowX = xOfMinute(summary.currentMinuteOfDay)
  const nowY = yOfAltitude(summary.current.altitudeDeg)
  const sunAboveHorizon = summary.current.altitudeDeg >= -0.833

  const sunriseX = xOfDate(summary.sunrise)
  const noonX = xOfDate(summary.solarNoon)
  const sunsetX = xOfDate(summary.sunset)

  const inspectedSample =
    scrubIndex !== null && scrubIndex >= 0 && scrubIndex < curve.length
      ? curve[scrubIndex]
      : null

  const resolvePointer = (event: ReactPointerEvent<SVGSVGElement>) => {
    const rect = event.currentTarget.getBoundingClientRect()
    if (rect.width <= 0) return
    const svgX = ((event.clientX - rect.left) / rect.width) * WIDTH
    const ratio = clamp((svgX - LEFT) / PLOT_W, 0, 1)
    setScrubIndex(Math.round(ratio * (curve.length - 1)))
  }

  const onKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    const base =
      scrubIndex ?? Math.round((summary.currentMinuteOfDay / 1440) * (curve.length - 1))
    if (event.key === 'ArrowRight') {
      event.preventDefault()
      setScrubIndex(Math.min(curve.length - 1, base + 1))
    } else if (event.key === 'ArrowLeft') {
      event.preventDefault()
      setScrubIndex(Math.max(0, base - 1))
    } else if (event.key === 'Home') {
      event.preventDefault()
      setScrubIndex(0)
    } else if (event.key === 'End') {
      event.preventDefault()
      setScrubIndex(curve.length - 1)
    } else if (event.key === 'Escape') {
      setScrubIndex(null)
    }
  }

  const twilightBandBottom = yOfAltitude(-6)
  const activeMeta = inspectedSample ? solarPhaseMeta(inspectedSample.phase) : null

  return (
    <div className={cn('min-w-0 space-y-3', className)}>
      {/* Header status strip */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <Badge tone={summary.phaseTone}>{summary.phaseLabel}</Badge>
          <span className="nums text-caption font-medium text-fg">{summary.countdownLabel}</span>
        </div>
        <span className="nums text-caption text-fg-3">
          {formatSignedMinutes(summary.daylightDeltaVsYesterdayMinutes)} vs ayer
        </span>
      </div>

      {/* Interactive Solar Horizon SVG Arc */}
      <div
        role="region"
        aria-label={`Recorrido solar${city ? ` en ${city}` : ''}`}
        tabIndex={0}
        onKeyDown={onKeyDown}
        onDoubleClick={() => setScrubIndex(null)}
        className="rounded-control border border-line bg-panel focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent"
      >
        <svg
          role="img"
          viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
          aria-label={`Reloj solar${city ? ` de ${city}` : ''}: amanecer ${formatTimeInZone(summary.sunrise, summary.timeZone)}, atardecer ${formatTimeInZone(summary.sunset, summary.timeZone)}`}
          className="block h-auto w-full select-none"
          onPointerMove={resolvePointer}
          onPointerDown={resolvePointer}
          onPointerLeave={() => setScrubIndex(null)}
        >
          {/* Civil twilight band (0° to -6°) & Night band */}
          <rect
            x={LEFT}
            y={HORIZON_Y}
            width={PLOT_W}
            height={Math.max(4, twilightBandBottom - HORIZON_Y)}
            fill="var(--accent-soft)"
          />
          <rect
            x={LEFT}
            y={twilightBandBottom}
            width={PLOT_W}
            height={Math.max(4, NIGHT_BOTTOM - twilightBandBottom)}
            fill="var(--panel-2)"
            fillOpacity={0.55}
          />

          {/* Daylight dome fill */}
          {dayAreaPath ? <path d={dayAreaPath} fill="var(--warn)" fillOpacity={0.13} /> : null}

          {/* Full 24h dashed altitude curve */}
          <path
            d={fullPath}
            fill="none"
            stroke="var(--line-strong)"
            strokeWidth={1.25}
            strokeDasharray="3 3"
          />

          {/* Elapsed daytime arc */}
          {elapsedDayPath ? (
            <path
              d={elapsedDayPath}
              fill="none"
              stroke="var(--warn)"
              strokeWidth={2.25}
              strokeLinecap="round"
            />
          ) : null}

          {/* Horizon rule (0°) */}
          <line
            x1={LEFT}
            y1={HORIZON_Y}
            x2={RIGHT}
            y2={HORIZON_Y}
            stroke="var(--line-strong)"
            strokeWidth={1}
          />

          {/* Sunrise / Solar Noon / Sunset horizon ticks */}
          {sunriseX !== null ? (
            <g>
              <line x1={sunriseX} y1={HORIZON_Y - 4} x2={sunriseX} y2={HORIZON_Y + 4} stroke="var(--warn)" strokeWidth={1.5} />
              <text
                x={sunriseX}
                y={NIGHT_BOTTOM + 13}
                textAnchor="middle"
                fontSize={11}
                fontFamily={CHART_FONT}
                fill="var(--fg-2)"
                style={CHART_TABULAR_STYLE}
              >
                {formatTimeInZone(summary.sunrise, summary.timeZone)}
              </text>
            </g>
          ) : null}

          {noonX !== null ? (
            <g>
              <line
                x1={noonX}
                y1={yOfAltitude(summary.maxAltitudeDeg)}
                x2={noonX}
                y2={HORIZON_Y}
                stroke="var(--grid)"
                strokeDasharray="2 3"
                strokeWidth={1}
              />
              <text
                x={noonX}
                y={NIGHT_BOTTOM + 13}
                textAnchor="middle"
                fontSize={11}
                fontFamily={CHART_FONT}
                fill="var(--fg-3)"
                style={CHART_TABULAR_STYLE}
              >
                {formatTimeInZone(summary.solarNoon, summary.timeZone)}
              </text>
            </g>
          ) : null}

          {sunsetX !== null ? (
            <g>
              <line x1={sunsetX} y1={HORIZON_Y - 4} x2={sunsetX} y2={HORIZON_Y + 4} stroke="var(--warn)" strokeWidth={1.5} />
              <text
                x={sunsetX}
                y={NIGHT_BOTTOM + 13}
                textAnchor="middle"
                fontSize={11}
                fontFamily={CHART_FONT}
                fill="var(--fg-2)"
                style={CHART_TABULAR_STYLE}
              >
                {formatTimeInZone(summary.sunset, summary.timeZone)}
              </text>
            </g>
          ) : null}

          {/* Live sun position marker */}
          <circle
            data-testid="solar-live-dot"
            cx={nowX}
            cy={nowY}
            r={5}
            fill={sunAboveHorizon ? 'var(--warn)' : 'var(--panel)'}
            stroke={sunAboveHorizon ? 'var(--panel)' : 'var(--fg-3)'}
            strokeWidth={2}
          />

          {/* Interactive scrub cursor */}
          {inspectedSample ? (
            <g className="pointer-events-none">
              <line
                x1={xOfMinute(inspectedSample.minuteOfDay)}
                y1={SKY_TOP}
                x2={xOfMinute(inspectedSample.minuteOfDay)}
                y2={NIGHT_BOTTOM}
                stroke="var(--accent)"
                strokeWidth={1}
                strokeDasharray="2 2"
              />
              <circle
                cx={xOfMinute(inspectedSample.minuteOfDay)}
                cy={yOfAltitude(inspectedSample.altitudeDeg)}
                r={4}
                fill="var(--accent)"
                stroke="var(--panel)"
                strokeWidth={1.5}
              />
            </g>
          ) : null}
        </svg>
      </div>

      {/* Live or scrubbed solar angle readout */}
      <div
        data-testid="solar-readout"
        aria-live="polite"
        className="nums flex flex-wrap items-center justify-between gap-x-3 gap-y-1 rounded-control border border-line bg-panel-2 px-3 py-1.5 text-caption"
      >
        {inspectedSample && activeMeta ? (
          <>
            <span className="font-semibold text-fg">
              {formatTimeInZone(inspectedSample.date, summary.timeZone)} · {activeMeta.label}
            </span>
            <span className="text-fg-2">
              Altura {formatNumber(inspectedSample.altitudeDeg, 1)}° · {inspectedSample.compassLabel}
            </span>
          </>
        ) : (
          <>
            <span className="font-semibold text-fg">
              Ahora ({formatTimeInZone(referenceDate, summary.timeZone)})
            </span>
            <span className="text-fg-2">
              Altura {formatNumber(summary.current.altitudeDeg, 1)}° · {summary.current.compassLabel}
            </span>
          </>
        )}
      </div>

      {/* 4-column astronomical milestone footer */}
      <dl className="nums grid grid-cols-2 gap-2 sm:grid-cols-4">
        <div className="min-w-0 rounded-control border border-line bg-panel-2/40 px-2.5 py-2">
          <dt className="label flex items-center gap-1">
            <Sunrise aria-hidden="true" className="h-3.5 w-3.5 shrink-0 text-warn" />
            <span className="truncate">Amanecer</span>
          </dt>
          <dd className="mt-0.5 text-body font-semibold text-fg">
            {formatTimeInZone(summary.sunrise, summary.timeZone)}
          </dd>
          <dd className="text-caption text-fg-3">
            1ª luz {formatTimeInZone(summary.civilDawn, summary.timeZone)}
          </dd>
        </div>

        <div className="min-w-0 rounded-control border border-line bg-panel-2/40 px-2.5 py-2">
          <dt className="label truncate">Mediodía solar</dt>
          <dd className="mt-0.5 text-body font-semibold text-fg">
            {formatTimeInZone(summary.solarNoon, summary.timeZone)}
          </dd>
          <dd className="text-caption text-fg-3">
            Máx {formatNumber(summary.maxAltitudeDeg, 1)}°
          </dd>
        </div>

        <div className="min-w-0 rounded-control border border-line bg-panel-2/40 px-2.5 py-2">
          <dt className="label truncate">Hora dorada</dt>
          <dd className="mt-0.5 text-body font-semibold text-fg">
            {formatTimeInZone(summary.goldenEveningStart, summary.timeZone)}
          </dd>
          <dd className="text-caption text-fg-3">
            hasta {formatTimeInZone(summary.sunset, summary.timeZone)}
          </dd>
        </div>

        <div className="min-w-0 rounded-control border border-line bg-panel-2/40 px-2.5 py-2">
          <dt className="label flex items-center gap-1">
            <Sunset aria-hidden="true" className="h-3.5 w-3.5 shrink-0 text-warn" />
            <span className="truncate">Luz del día</span>
          </dt>
          <dd className="mt-0.5 text-body font-semibold text-fg">
            {formatDurationMinutes(summary.daylightMinutes)}
          </dd>
          <dd className="text-caption text-fg-3">
            Atardecer {formatTimeInZone(summary.sunset, summary.timeZone)}
          </dd>
        </div>
      </dl>
    </div>
  )
}
