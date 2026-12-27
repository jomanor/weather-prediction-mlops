import { useMemo, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from 'react'

import type { WeatherPoint } from '@/api/schemas'
import { usePreferences } from '@/app/preferences'
import { Badge } from '@/components/ui/Badge'
import { CHART_FONT, CHART_TABULAR_STYLE } from '@/lib/chart-theme'
import { cn } from '@/lib/cn'
import {
  compassPoint,
  convertWind,
  formatInteger,
  formatNumber,
  formatPercent,
  isNum,
  metricUnit,
} from '@/lib/format'
import {
  BEAUFORT_BANDS,
  buildEnhancedWindRose,
  buildWindRoseFromPoints,
  type EnhancedWindRoseModel,
  type EnhancedWindRosePetal,
  type ExtendedWindRoseSector,
  type WindRoseMeta,
} from '@/lib/meteogram'

/**
 * Editorial Wind Rose: 16 sectors of 22.5° stacked into 5 colour-blind-safe
 * Beaufort speed bands (`Calma / Brisa / Moderado / Fuerte / Temporal`), with
 * a Calm % center donut, resultant prevailing wind vector arrow & directional
 * steadiness, and interactive sector inspector.
 */

const SIZE = 300
const CENTER = SIZE / 2
const INNER_RADIUS = 25
const OUTER_RADIUS = 108
const LABEL_RADIUS = OUTER_RADIUS + 20
const RING_LABEL_ANGLE = 45
const SECTOR_SPAN = 360 / 16
const SECTOR_GAP = 3

interface Point {
  x: number
  y: number
}

export interface WindRoseRing {
  value: number
  fraction: number
}

export interface WindRoseProps {
  sectors?: readonly ExtendedWindRoseSector[]
  /** Optional raw hourly observations (24 h / 72 h / 7 d exact 5-band Beaufort stacks). */
  points?: readonly WeatherPoint[]
  /** Optional pre-built model (e.g. from `useWindRoseView`). */
  model?: EnhancedWindRoseModel | null
  /** Optional metadata returned by `/analytics/wind-rose`. */
  meta?: WindRoseMeta
  className?: string
}

/**
 * Compute clean, non-overlapping integer frequency rings for `maxCount`.
 * Uses nice integer step sizes (`1, 2, 2.5, 5` × 10^k) targeting 2–4 rings.
 */
export function computeWindRoseRings(maxCount: number): {
  scaleMax: number
  rings: WindRoseRing[]
} {
  if (!Number.isFinite(maxCount) || maxCount <= 0) {
    return { scaleMax: 1, rings: [{ value: 1, fraction: 1 }] }
  }
  const peak = Math.ceil(maxCount)
  if (peak === 1) {
    return { scaleMax: 1, rings: [{ value: 1, fraction: 1 }] }
  }
  if (peak === 2) {
    return {
      scaleMax: 2,
      rings: [
        { value: 1, fraction: 0.5 },
        { value: 2, fraction: 1 },
      ],
    }
  }

  const rawStep = peak / 3
  const magnitude = 10 ** Math.floor(Math.log10(rawStep))
  const candidates = [1, 2, 2.5, 5, 10]
    .map((mult) => mult * magnitude)
    .filter((step) => Number.isInteger(step) && step >= 1)

  let chosenStep = candidates[candidates.length - 1] ?? Math.ceil(rawStep)
  for (const step of candidates) {
    const count = Math.ceil(peak / step)
    if (count >= 2 && count <= 4) {
      chosenStep = step
      break
    }
  }

  const count = Math.max(1, Math.ceil(peak / chosenStep))
  const scaleMax = chosenStep * count
  const rings: WindRoseRing[] = Array.from({ length: count }, (_, index) => {
    const value = chosenStep * (index + 1)
    return { value, fraction: value / scaleMax }
  })
  return { scaleMax, rings }
}

/** Angle measured clockwise from north (0° = up). */
function polar(angle: number, radius: number): Point {
  const radians = ((angle - 90) * Math.PI) / 180
  return { x: CENTER + radius * Math.cos(radians), y: CENTER + radius * Math.sin(radians) }
}

function annularPetalPath(angle: number, r0: number, r1: number): string {
  const half = (SECTOR_SPAN - SECTOR_GAP) / 2
  const p0Start = polar(angle - half, r0)
  const p1Start = polar(angle - half, r1)
  const p1End = polar(angle + half, r1)
  const p0End = polar(angle + half, r0)
  return [
    `M ${p0Start.x} ${p0Start.y}`,
    `L ${p1Start.x} ${p1Start.y}`,
    `A ${r1} ${r1} 0 0 1 ${p1End.x} ${p1End.y}`,
    `L ${p0End.x} ${p0End.y}`,
    `A ${r0} ${r0} 0 0 0 ${p0Start.x} ${p0Start.y}`,
    'Z',
  ].join(' ')
}

function ringRadius(fraction: number): number {
  return INNER_RADIUS + fraction * (OUTER_RADIUS - INNER_RADIUS)
}

function bandTone(bandIndex: number): 'neutral' | 'accent' | 'warn' | 'bad' {
  if (bandIndex >= 4) return 'bad'
  if (bandIndex === 3) return 'warn'
  if (bandIndex === 2) return 'accent'
  return 'neutral'
}

export function WindRose({ sectors, points, model: suppliedModel, meta, className }: WindRoseProps) {
  const model = useMemo<EnhancedWindRoseModel>(() => {
    if (suppliedModel) return suppliedModel
    if (points && points.length > 0) return buildWindRoseFromPoints(points)
    return buildEnhancedWindRose(sectors ?? [], meta)
  }, [suppliedModel, points, sectors, meta])

  const { units } = usePreferences()
  const speed = (kmh: number) => formatNumber(convertWind(kmh, units), 1)
  const speedInt = (kmh: number) => formatNumber(convertWind(kmh, units), 0)
  const speedUnit = metricUnit('wind', units)

  const [hoveredSector, setHoveredSector] = useState<number | null>(null)
  const [focusedSector, setFocusedSector] = useState<number | null>(null)
  const [pinnedSector, setPinnedSector] = useState<number | null>(null)
  const [tabSector, setTabSector] = useState<number | null>(null)
  const pillRefs = useRef<Map<number, HTMLButtonElement>>(new Map())

  const populated = useMemo(
    () => model.petals.filter((petal) => petal.count > 0),
    [model.petals],
  )
  const ringScale = useMemo(() => computeWindRoseRings(model.maxCount), [model.maxCount])

  if (model.total === 0) {
    return (
      <p className={cn('px-1 py-6 text-center text-body text-fg-3', className)}>
        Sin observaciones de viento en la ventana seleccionada.
      </p>
    )
  }

  const allCalm = populated.length === 0 && model.calmCount > 0
  const dominant = allCalm ? null : dominantPetal(model.petals)
  const activeSectorId = hoveredSector ?? focusedSector ?? pinnedSector
  const activePetal =
    (activeSectorId !== null
      ? populated.find((petal) => petal.sector === activeSectorId)
      : null) ?? dominant
  const isUserSelected = activeSectorId !== null && activePetal !== null
  const activeShare = activePetal ? (activePetal.count / model.total) * 100 : 0
  const tabStopSector =
    tabSector !== null && populated.some((petal) => petal.sector === tabSector)
      ? tabSector
      : (dominant?.sector ?? 0)

  const onPillKeyDown = (event: ReactKeyboardEvent<HTMLButtonElement>, index: number) => {
    let nextIndex: number | null = null
    if (event.key === 'ArrowRight' || event.key === 'ArrowDown') {
      nextIndex = (index + 1) % populated.length
    } else if (event.key === 'ArrowLeft' || event.key === 'ArrowUp') {
      nextIndex = (index - 1 + populated.length) % populated.length
    } else if (event.key === 'Home') {
      nextIndex = 0
    } else if (event.key === 'End') {
      nextIndex = populated.length - 1
    }
    if (nextIndex === null) return
    event.preventDefault()
    const target = populated[nextIndex]
    setTabSector(target.sector)
    setFocusedSector(target.sector)
    pillRefs.current.get(target.sector)?.focus()
  }

  const ariaLabel = dominant
    ? `Rosa de los vientos con ${formatInteger(model.total)} observaciones; dirección dominante ${dominant.label}`
    : `Rosa de los vientos con ${formatInteger(model.total)} observaciones en calma`

  const hasVector =
    isNum(model.vectorDirection) && isNum(model.vectorSpeed) && model.vectorSpeed > 0.1

  return (
    <div className={cn('flex min-w-0 flex-col items-center gap-3', className)}>
      <svg
        role="img"
        viewBox={`0 0 ${SIZE} ${SIZE}`}
        className="h-64 w-full max-w-[18.75rem]"
        aria-label={ariaLabel}
        onMouseLeave={() => setHoveredSector(null)}
      >
        {/* Concentric integer frequency rings. */}
        {ringScale.rings.map((ring) => (
          <circle
            key={ring.value}
            cx={CENTER}
            cy={CENTER}
            r={ringRadius(ring.fraction)}
            fill="none"
            stroke="var(--line)"
            strokeWidth={0.75}
          />
        ))}

        {/* Cardinal crosshair rules from donut rim to outer ring. */}
        {[0, 90, 180, 270].map((angle) => {
          const inner = polar(angle, INNER_RADIUS)
          const edge = polar(angle, OUTER_RADIUS)
          return (
            <line
              key={angle}
              x1={inner.x}
              y1={inner.y}
              x2={edge.x}
              y2={edge.y}
              stroke="var(--line)"
              strokeWidth={0.75}
            />
          )
        })}

        {/* Stacked Beaufort speed-band annular petals. */}
        {populated.map((petal) => {
          const angle = petal.sector * SECTOR_SPAN
          const isHighlighted = activePetal?.sector === petal.sector && isUserSelected
          const fillOpacity = isUserSelected ? (isHighlighted ? 1 : 0.42) : 0.9
          const segments: Array<{ bandIndex: number; r0: number; r1: number }> = []
          let acc = 0

          for (let b = 0; b < BEAUFORT_BANDS.length; b += 1) {
            const count = petal.bands[b]
            if (count <= 0) continue
            const r0 = ringRadius(acc / ringScale.scaleMax)
            acc += count
            const r1 = Math.max(r0 + 3, ringRadius(acc / ringScale.scaleMax))
            segments.push({ bandIndex: b, r0, r1 })
          }

          return (
            <g
              key={petal.sector}
              data-testid={`wind-rose-sector-${petal.label}`}
              className="cursor-pointer"
              onMouseEnter={() => setHoveredSector(petal.sector)}
              onClick={() => {
                setTabSector(petal.sector)
                setPinnedSector((current) => (current === petal.sector ? null : petal.sector))
              }}
            >
              <title>
                {`${petal.label}: ${formatInteger(petal.count)} obs (${formatPercent(
                  (petal.count / model.total) * 100,
                  0,
                )}), ${
                  isNum(petal.meanSpeed) ? `${speed(petal.meanSpeed)} ${speedUnit}` : 'sin velocidad'
                }`}
              </title>
              {segments.map((seg) => (
                <path
                  key={seg.bandIndex}
                  d={annularPetalPath(angle, seg.r0, seg.r1)}
                  fill={BEAUFORT_BANDS[seg.bandIndex].token}
                  fillOpacity={fillOpacity}
                  stroke={isHighlighted ? 'var(--fg)' : 'var(--panel)'}
                  strokeWidth={isHighlighted ? 1.25 : 0.65}
                />
              ))}
            </g>
          )
        })}

        {/* Resultant prevailing wind vector arrow (meteorological origin bearing). */}
        {hasVector && model.vectorDirection !== null ? (
          <g data-testid="wind-rose-vector" className="pointer-events-none">
            {(() => {
              const dir = model.vectorDirection
              const inner = polar(dir, INNER_RADIUS + 2)
              const outer = polar(dir, OUTER_RADIUS + 5)
              const tip = polar(dir, OUTER_RADIUS - 3)
              const leftWing = polar(dir - 5, OUTER_RADIUS + 7)
              const rightWing = polar(dir + 5, OUTER_RADIUS + 7)
              return (
                <>
                  <line
                    x1={inner.x}
                    y1={inner.y}
                    x2={outer.x}
                    y2={outer.y}
                    stroke="var(--panel)"
                    strokeWidth={3.5}
                    strokeLinecap="round"
                  />
                  <line
                    x1={inner.x}
                    y1={inner.y}
                    x2={outer.x}
                    y2={outer.y}
                    stroke="var(--fg)"
                    strokeWidth={1.5}
                    strokeDasharray="3 2"
                  />
                  <polygon
                    points={`${tip.x},${tip.y} ${leftWing.x},${leftWing.y} ${rightWing.x},${rightWing.y}`}
                    fill="var(--fg)"
                    stroke="var(--panel)"
                    strokeWidth={1}
                  />
                </>
              )
            })()}
          </g>
        ) : null}

        {/* Calm % Center Donut. */}
        <g data-testid="wind-rose-calm-donut">
          <circle
            cx={CENTER}
            cy={CENTER}
            r={INNER_RADIUS}
            fill="var(--panel)"
            stroke="var(--line-strong)"
            strokeWidth={1}
          />
          <text
            x={CENTER}
            y={CENTER - 4}
            textAnchor="middle"
            dominantBaseline="central"
            fontSize={12}
            fontWeight={600}
            fontFamily={CHART_FONT}
            fill="var(--fg)"
            style={CHART_TABULAR_STYLE}
          >
            {formatPercent(model.calmPct, 0)}
          </text>
          <text
            x={CENTER}
            y={CENTER + 9}
            textAnchor="middle"
            dominantBaseline="central"
            fontSize={11}
            fontFamily={CHART_FONT}
            fill="var(--fg-3)"
          >
            calma
          </text>
        </g>

        {/* Ring tick labels drawn above petals along 45° NE diagonal with halo. */}
        {!allCalm
          ? ringScale.rings.map((ring) => {
              const anchor = polar(RING_LABEL_ANGLE, ringRadius(ring.fraction))
              return (
                <text
                  key={`ring-label-${ring.value}`}
                  data-testid="wind-rose-ring-tick"
                  x={anchor.x}
                  y={anchor.y}
                  textAnchor="middle"
                  dominantBaseline="central"
                  className="nums pointer-events-none"
                  fontSize={11}
                  fontFamily={CHART_FONT}
                  fill="var(--fg-2)"
                  style={{
                    ...CHART_TABULAR_STYLE,
                    paintOrder: 'stroke',
                    stroke: 'var(--panel)',
                    strokeWidth: 4,
                    strokeLinejoin: 'round',
                  }}
                >
                  {formatInteger(ring.value)}
                </text>
              )
            })
          : null}

        {/* Crisp 12 px cardinal labels. */}
        {(
          [
            ['N', 0],
            ['E', 90],
            ['S', 180],
            ['O', 270],
          ] as const
        ).map(([label, angle]) => {
          const point = polar(angle, LABEL_RADIUS)
          return (
            <text
              key={label}
              data-testid="wind-rose-cardinal"
              x={point.x}
              y={point.y}
              textAnchor="middle"
              dominantBaseline="central"
              fontSize={12}
              fontWeight={600}
              fontFamily={CHART_FONT}
              fill="var(--fg-2)"
            >
              {label}
            </text>
          )
        })}
      </svg>

      {/* Rich interactive sector inspector readout bar (hover, tap or keyboard). */}
      <div
        data-testid="wind-rose-readout"
        aria-live="polite"
        className="w-full space-y-1.5 rounded-control border border-line bg-panel-2 px-3 py-2 text-caption"
      >
        {activePetal ? (
          <>
            <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1">
              <span className="flex flex-wrap items-center gap-2">
                <span
                  aria-hidden="true"
                  className="inline-block h-2.5 w-2.5 shrink-0 rounded-chip"
                  style={{ background: BEAUFORT_BANDS[activePetal.dominantBand].token }}
                />
                <span className="text-fg-3">{isUserSelected ? 'Sector' : 'Dominante'}</span>
                <span className="font-semibold text-fg">{activePetal.label}</span>
                <Badge tone={bandTone(activePetal.dominantBand)} dense>
                  {BEAUFORT_BANDS[activePetal.dominantBand].label} ·{' '}
                  {BEAUFORT_BANDS[activePetal.dominantBand].beaufort}
                </Badge>
              </span>
              <span className="nums flex flex-wrap items-center gap-x-3 gap-y-0.5 text-fg">
                <span>
                  {formatInteger(activePetal.count)} obs ({formatPercent(activeShare, 0)})
                </span>
                <span className="font-semibold">
                  {isNum(activePetal.meanSpeed)
                    ? `${speed(activePetal.meanSpeed)} ${speedUnit}`
                    : 'Sin velocidad'}
                </span>
                {isNum(activePetal.maxSpeed) ? (
                  <span className="text-fg-2">
                    Máx {speed(activePetal.maxSpeed)} {speedUnit}
                  </span>
                ) : null}
              </span>
            </div>

            {model.hasBandBreakdown && activePetal.count > 0 ? (
              <div
                aria-label={`Distribución Beaufort del sector ${activePetal.label}`}
                className="flex h-1.5 w-full overflow-hidden rounded-chip bg-panel"
              >
                {BEAUFORT_BANDS.map((band, idx) => {
                  const n = activePetal.bands[idx]
                  if (n <= 0) return null
                  return (
                    <span
                      key={band.id}
                      style={{
                        width: `${(n / activePetal.count) * 100}%`,
                        background: band.token,
                      }}
                      title={`${band.label}: ${formatInteger(n)} obs`}
                    />
                  )
                })}
              </div>
            ) : null}

            {hasVector && model.vectorDirection !== null && isNum(model.vectorSpeed) ? (
              <div className="nums flex flex-wrap items-center justify-between gap-x-3 gap-y-0.5 text-fg-3">
                <span>
                  {`Dirección media: ${compassPoint(model.vectorDirection)} · ${speed(model.vectorSpeed)} ${speedUnit}`}
                </span>
                {model.steadinessLabel ? <span>{model.steadinessLabel}</span> : null}
              </div>
            ) : null}
          </>
        ) : (
          <div className="flex items-center justify-between gap-2 text-fg-2">
            <span className="font-semibold text-fg">Calma generalizada</span>
            <span className="nums">{formatInteger(model.calmCount)} obs bajo 5 km/h</span>
          </div>
        )}
      </div>

      {/* Touch- and keyboard-accessible sector buttons (single roving tab stop). */}
      {populated.length > 0 ? (
        <div
          role="group"
          aria-label="Sectores de viento"
          className="flex w-full flex-wrap justify-center gap-1"
        >
          {populated.map((petal, index) => {
            const isSelected = pinnedSector === petal.sector
            const isActive = activePetal?.sector === petal.sector && isUserSelected
            return (
              <button
                key={petal.sector}
                ref={(node) => {
                  if (node) pillRefs.current.set(petal.sector, node)
                  else pillRefs.current.delete(petal.sector)
                }}
                type="button"
                tabIndex={tabStopSector === petal.sector ? 0 : -1}
                aria-pressed={isSelected}
                aria-label={`Sector ${petal.label}: ${formatInteger(petal.count)} observaciones`}
                onMouseEnter={() => setHoveredSector(petal.sector)}
                onMouseLeave={() => setHoveredSector(null)}
                onFocus={() => {
                  setTabSector(petal.sector)
                  setFocusedSector(petal.sector)
                }}
                onBlur={() =>
                  setFocusedSector((current) => (current === petal.sector ? null : current))
                }
                onClick={() => {
                  setTabSector(petal.sector)
                  setPinnedSector((current) => (current === petal.sector ? null : petal.sector))
                }}
                onKeyDown={(event) => onPillKeyDown(event, index)}
                className={cn(
                  'motion-ui min-h-7 cursor-pointer rounded-chip border px-2 py-0.5 text-caption font-medium pointer-coarse:min-h-11 pointer-coarse:px-2.5',
                  'focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent',
                  isActive
                    ? 'border-accent bg-accent-soft text-fg'
                    : 'border-line bg-panel text-fg-2 hover:border-line-strong hover:text-fg',
                )}
              >
                {petal.label}
              </button>
            )
          })}
        </div>
      ) : null}

      {/* 5-band Beaufort legend converted cleanly into active units. */}
      <div
        aria-label="Escala de velocidad del viento"
        className="nums flex flex-wrap items-center justify-center gap-x-3 gap-y-1 text-caption text-fg-3"
      >
        {BEAUFORT_BANDS.map((band) => {
          const rangeLabel =
            band.maxKmh === Infinity
              ? `≥${speedInt(band.minKmh)}`
              : band.minKmh === 0
                ? `<${speedInt(band.maxKmh)}`
                : `${speedInt(band.minKmh)}–${speedInt(band.maxKmh)}`
          return (
            <span key={band.id} className="inline-flex items-center gap-1">
              <span
                aria-hidden="true"
                className="inline-block h-2.5 w-2.5 rounded-chip"
                style={{ background: band.token }}
              />
              <span>{band.label}</span>
              <span className="text-fg-3">{rangeLabel}</span>
            </span>
          )
        })}
        <span className="text-fg-2">{speedUnit}</span>
      </div>

      <ul className="sr-only">
        {model.petals.map((petal) => (
          <li key={petal.sector}>
            {`${petal.label}: ${formatInteger(petal.count)} observaciones, ${
              isNum(petal.meanSpeed)
                ? `${speed(petal.meanSpeed)} ${speedUnit} de media`
                : 'sin velocidad media'
            }`}
          </li>
        ))}
      </ul>
    </div>
  )
}

function dominantPetal(petals: readonly EnhancedWindRosePetal[]): EnhancedWindRosePetal {
  return petals.reduce((best, petal) => (petal.count > best.count ? petal : best), petals[0])
}
