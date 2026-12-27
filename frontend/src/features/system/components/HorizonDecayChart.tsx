import { useQueries } from '@tanstack/react-query'
import { useEffect, useMemo, useState } from 'react'

import { Badge } from '@/components/ui/Badge'
import { Panel, PanelHeader } from '@/components/ui/Panel'
import { Segmented } from '@/components/ui/Segmented'
import { targetOf } from '@/features/system/lib/model-utils'
import {
  BENCHMARK_HORIZONS,
  benchmarkSummaryQuery,
  type ModelsVerification,
  type SystemModel,
} from '@/features/system/queries'
import { cn } from '@/lib/cn'
import { clamp, EMPTY, formatInteger, formatNumber, isNum, PRECISION } from '@/lib/format'

type DecayMetricMode = 'temp-mae' | 'temp-skill' | 'rain-brier'

const METRIC_MODES: ReadonlyArray<{ value: DecayMetricMode; label: string }> = [
  { value: 'temp-mae', label: 'Temp · Error (MAE)' },
  { value: 'temp-skill', label: 'Temp · Habilidad' },
  { value: 'rain-brier', label: 'Lluvia · Brier / AUC' },
]

interface DecayPoint {
  horizon: number
  label: string
  verified: number | null
  offline: number | null
  baseline: number | null
  secondary: number | null
  aemet: number | null
  n: number
}

/** Lazy AEMET overlay fetcher: only mounts when the user activates the toggle. */
function AemetHorizonFetcher({
  onUpdate,
}: {
  onUpdate: (byHorizon: Record<number, number | null>) => void
}) {
  const results = useQueries({
    queries: BENCHMARK_HORIZONS.map((horizon) => benchmarkSummaryQuery(horizon)),
  })

  const key = results.map((res) => res.dataUpdatedAt).join('|')

  useEffect(() => {
    const map: Record<number, number | null> = {}
    BENCHMARK_HORIZONS.forEach((horizon, index) => {
      const cities = results[index]?.data?.cities ?? []
      const aemetValues = cities
        .map((row) => row.aemet.mae)
        .filter((value): value is number => isNum(value))
      map[horizon] =
        aemetValues.length > 0
          ? aemetValues.reduce((sum, v) => sum + v, 0) / aemetValues.length
          : null
    })
    onUpdate(map)
  }, [key, onUpdate, results])

  return null
}

function buildPolyline(
  points: readonly { x: number; y: number | null }[],
): string {
  return points
    .filter((pt): pt is { x: number; y: number } => pt.y !== null)
    .map((pt) => `${pt.x},${pt.y}`)
    .join(' ')
}

interface HorizonDecayChartProps {
  models: readonly SystemModel[]
  verification: ModelsVerification | null | undefined
}

/**
 * Pure responsive SVG evolution curve across horizons (`+1 h` -> `+24 h`),
 * contrasting live verified accuracy, offline test accuracy, naive baseline,
 * and optional lazy AEMET national overlay.
 */
export function HorizonDecayChart({ models, verification }: HorizonDecayChartProps) {
  const [mode, setMode] = useState<DecayMetricMode>('temp-mae')
  const [showAemet, setShowAemet] = useState(false)
  const [aemetByHorizon, setAemetByHorizon] = useState<Record<number, number | null>>({})
  const [activeHorizon, setActiveHorizon] = useState<number>(6)

  const points = useMemo<DecayPoint[]>(() => {
    const verByHorizon = new Map(
      (verification?.horizons ?? []).map((row) => [row.horizon_hours, row]),
    )
    const prodTemp = new Map<number, SystemModel>()
    const prodRain = new Map<number, SystemModel>()
    for (const model of models) {
      if (model.stage !== 'production') continue
      const target = targetOf(model)
      if (target === 'temperature' && !prodTemp.has(model.horizon_hours)) {
        prodTemp.set(model.horizon_hours, model)
      }
      if (target === 'rain' && !prodRain.has(model.horizon_hours)) {
        prodRain.set(model.horizon_hours, model)
      }
    }

    return BENCHMARK_HORIZONS.map((horizon) => {
      const ver = verByHorizon.get(horizon)
      const temp = prodTemp.get(horizon)
      const rain = prodRain.get(horizon)

      if (mode === 'temp-mae') {
        return {
          horizon,
          label: `+${horizon} h`,
          verified: ver?.mae ?? null,
          offline: temp?.metrics.mae ?? null,
          baseline: ver?.persistence_mae ?? temp?.metrics.persistence_rmse ?? null,
          secondary: null,
          aemet: showAemet ? (aemetByHorizon[horizon] ?? null) : null,
          n: ver?.n ?? 0,
        }
      }

      if (mode === 'temp-skill') {
        return {
          horizon,
          label: `+${horizon} h`,
          verified: ver?.skill ?? null,
          offline: temp?.metrics.skill_score ?? null,
          baseline: 0,
          secondary: null,
          aemet: null,
          n: ver?.n ?? 0,
        }
      }

      return {
        horizon,
        label: `+${horizon} h`,
        verified: ver?.rain_brier ?? null,
        offline: rain?.metrics.brier ?? null,
        baseline: rain?.metrics.persistence_brier ?? null,
        secondary: rain?.metrics.auc_roc ?? null,
        aemet: null,
        n: ver?.rain_n ?? ver?.n ?? 0,
      }
    })
  }, [models, verification, mode, showAemet, aemetByHorizon])

  const allValues = useMemo(
    () =>
      points.flatMap((pt) =>
        [pt.verified, pt.offline, pt.baseline, pt.aemet].filter((v): v is number => isNum(v)),
      ),
    [points],
  )

  const hasAnyData = allValues.length > 0
  const minVal = hasAnyData ? Math.min(0, ...allValues) : 0
  const maxVal = hasAnyData ? Math.max(...allValues, mode === 'temp-skill' ? 0.6 : 0.2) : 1
  const span = Math.max(0.05, maxVal - minVal)
  const yMin = mode === 'temp-skill' ? Math.min(-0.1, minVal) : 0
  const yMax = maxVal + span * 0.14

  // SVG plot geometry
  const W = 640
  const H = 196
  const PAD = { left: 46, right: 20, top: 14, bottom: 28 }
  const plotW = W - PAD.left - PAD.right
  const plotH = H - PAD.top - PAD.bottom

  const xOf = (index: number) =>
    PAD.left + (points.length > 1 ? (index / (points.length - 1)) * plotW : plotW / 2)
  const yOf = (value: number | null) => {
    if (!isNum(value)) return null
    const ratio = clamp((value - yMin) / Math.max(1e-6, yMax - yMin), 0, 1)
    return Math.round((PAD.top + (1 - ratio) * plotH) * 10) / 10
  }

  const ticks = [0, 0.33, 0.66, 1].map((frac) => yMin + frac * (yMax - yMin))
  const inspected = points.find((pt) => pt.horizon === activeHorizon) ?? points[0]
  const unit = mode === 'temp-mae' ? ' °C' : ''
  const digits = mode === 'temp-skill' ? PRECISION.skill : PRECISION.error

  const modeCaption =
    mode === 'temp-mae'
      ? 'MAE (°C) frente a persistencia'
      : mode === 'temp-skill'
        ? 'Skill frente a persistencia (> 0 mejora)'
        : 'Brier y AUC ROC de lluvia'

  return (
    <Panel flush>
      {showAemet && mode === 'temp-mae' ? (
        <AemetHorizonFetcher onUpdate={setAemetByHorizon} />
      ) : null}

      <PanelHeader
        compact
        title="Evolución del error y habilidad por horizonte"
        subtitle={modeCaption}
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <Segmented
              value={mode}
              onChange={setMode}
              options={METRIC_MODES}
              label="Métrica de evolución por horizonte"
            />
            {mode === 'temp-mae' ? (
              <button
                type="button"
                aria-pressed={showAemet}
                onClick={() => setShowAemet((prev) => !prev)}
                className={cn(
                  'inline-flex h-8 items-center gap-1 rounded-control border px-2.5 text-caption font-medium transition-colors',
                  showAemet
                    ? 'border-aemet/50 bg-panel-2 text-aemet'
                    : 'border-line bg-panel text-fg-2 hover:border-line-strong hover:text-fg',
                )}
              >
                Superponer AEMET
              </button>
            ) : null}
          </div>
        }
      />

      {!hasAnyData ? (
        <p className="px-4 py-5 text-label text-fg-3">
          Sin métricas suficientes por horizonte.
        </p>
      ) : (
        <div className="space-y-2.5 p-3.5">
          {/* Interactive readout bar (zero tooltip clipping) */}
          <div
            aria-live="polite"
            className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1 rounded-control border border-line bg-panel-2/40 px-3 py-1.5 text-caption"
          >
            <div className="flex items-center gap-2">
              <Badge dense tone="accent">
                {inspected.label}
              </Badge>
              {inspected.n > 0 ? (
                <span className="nums text-fg-3">
                  {formatInteger(inspected.n)} verificaciones reales
                </span>
              ) : (
                <span className="text-fg-3">Evaluación offline de registro</span>
              )}
            </div>

            <div className="nums flex flex-wrap items-center gap-x-4 gap-y-0.5 text-fg-2">
              <span>
                En vivo:{' '}
                <strong className="font-semibold text-fg">
                  {isNum(inspected.verified)
                    ? `${formatNumber(inspected.verified, digits)}${unit}`
                    : EMPTY}
                </strong>
              </span>
              <span>
                Test offline:{' '}
                <strong className="font-semibold text-fg">
                  {isNum(inspected.offline)
                    ? `${formatNumber(inspected.offline, digits)}${unit}`
                    : EMPTY}
                </strong>
              </span>
              <span>
                Referencia:{' '}
                <strong className="font-semibold text-fg">
                  {isNum(inspected.baseline)
                    ? `${formatNumber(inspected.baseline, digits)}${unit}`
                    : EMPTY}
                </strong>
              </span>
              {mode === 'rain-brier' && isNum(inspected.secondary) ? (
                <span>
                  AUC ROC:{' '}
                  <strong className="font-semibold text-fg">
                    {formatNumber(inspected.secondary, PRECISION.skill)}
                  </strong>
                </span>
              ) : null}
              {showAemet && mode === 'temp-mae' && isNum(inspected.aemet) ? (
                <span className="text-aemet">
                  AEMET: <strong>{formatNumber(inspected.aemet, digits)} °C</strong>
                </span>
              ) : null}
            </div>
          </div>

          {/* Crisp SVG chart */}
          <svg
            role="img"
            aria-label={`Curva de evolución por horizonte de +1 h a +24 h (${mode})`}
            viewBox={`0 0 ${W} ${H}`}
            className="h-48 w-full select-none"
          >
            {ticks.map((tick, idx) => {
              const y = yOf(tick)
              if (y === null) return null
              return (
                <g key={idx}>
                  <line
                    x1={PAD.left}
                    x2={W - PAD.right}
                    y1={y}
                    y2={y}
                    stroke="var(--grid)"
                    strokeDasharray="2 4"
                  />
                  <text
                    x={PAD.left - 8}
                    y={y + 4}
                    textAnchor="end"
                    fill="var(--fg-3)"
                    fontSize="11"
                    className="nums"
                  >
                    {formatNumber(tick, digits)}
                  </text>
                </g>
              )
            })}

            {/* Baseline line */}
            <polyline
              fill="none"
              stroke="var(--fg-3)"
              strokeWidth="1.5"
              strokeDasharray="4 4"
              points={buildPolyline(points.map((pt, i) => ({ x: xOf(i), y: yOf(pt.baseline) })))}
            />

            {/* Optional AEMET line */}
            {showAemet && mode === 'temp-mae' ? (
              <polyline
                fill="none"
                stroke="var(--aemet)"
                strokeWidth="1.75"
                strokeDasharray="2 3"
                points={buildPolyline(points.map((pt, i) => ({ x: xOf(i), y: yOf(pt.aemet) })))}
              />
            ) : null}

            {/* Offline test line */}
            <polyline
              fill="none"
              stroke="var(--model)"
              strokeOpacity="0.6"
              strokeWidth="1.75"
              strokeDasharray="4 3"
              points={buildPolyline(points.map((pt, i) => ({ x: xOf(i), y: yOf(pt.offline) })))}
            />

            {/* Verified live line */}
            <polyline
              fill="none"
              stroke="var(--model)"
              strokeWidth="2.25"
              points={buildPolyline(points.map((pt, i) => ({ x: xOf(i), y: yOf(pt.verified) })))}
            />

            {/* Interactive horizon nodes & X ticks */}
            {points.map((pt, index) => {
              const x = xOf(index)
              const yVer = yOf(pt.verified)
              const yOff = yOf(pt.offline)
              const yAemet = yOf(pt.aemet)
              const isFocused = pt.horizon === inspected.horizon

              return (
                <g key={pt.horizon}>
                  {isFocused ? (
                    <line
                      x1={x}
                      x2={x}
                      y1={PAD.top}
                      y2={H - PAD.bottom}
                      stroke="var(--accent)"
                      strokeOpacity="0.35"
                      strokeDasharray="3 3"
                    />
                  ) : null}

                  {yOff !== null ? (
                    <circle
                      cx={x}
                      cy={yOff}
                      r={isFocused ? 4 : 3}
                      fill="var(--panel)"
                      stroke="var(--model)"
                      strokeWidth="1.5"
                    />
                  ) : null}

                  {yVer !== null ? (
                    <circle
                      cx={x}
                      cy={yVer}
                      r={isFocused ? 5 : 3.5}
                      fill="var(--model)"
                      stroke="var(--panel)"
                      strokeWidth="1.5"
                    />
                  ) : null}

                  {yAemet !== null ? (
                    <circle
                      cx={x}
                      cy={yAemet}
                      r={isFocused ? 4 : 3}
                      fill="var(--aemet)"
                      stroke="var(--panel)"
                      strokeWidth="1"
                    />
                  ) : null}

                  <text
                    x={x}
                    y={H - 8}
                    textAnchor="middle"
                    fill={isFocused ? 'var(--fg)' : 'var(--fg-3)'}
                    fontWeight={isFocused ? 600 : 400}
                    fontSize="11"
                    className="nums"
                  >
                    {pt.label}
                  </text>

                  {/* Hit area for click/hover */}
                  <rect
                    x={x - 28}
                    y={PAD.top}
                    width={56}
                    height={plotH + PAD.bottom}
                    fill="transparent"
                    className="cursor-pointer"
                    onMouseEnter={() => setActiveHorizon(pt.horizon)}
                    onClick={() => setActiveHorizon(pt.horizon)}
                  />
                </g>
              )
            })}
          </svg>

          {/* Compact legend + keyboard-accessible horizon selector pills */}
          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-line/60 pt-2 text-caption text-fg-3">
            <div className="flex flex-wrap items-center gap-3">
              <span className="inline-flex items-center gap-1.5">
                <span aria-hidden="true" className="h-0.5 w-3.5 bg-model" />
                Verificado en vivo
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span
                  aria-hidden="true"
                  className="h-0 w-3.5 border-t border-dashed border-model"
                />
                Test offline
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span
                  aria-hidden="true"
                  className="h-0 w-3.5 border-t border-dashed border-fg-3"
                />
                Referencia base
              </span>
              {showAemet && mode === 'temp-mae' ? (
                <span className="inline-flex items-center gap-1.5 text-aemet">
                  <span
                    aria-hidden="true"
                    className="h-0 w-3.5 border-t border-dashed border-aemet"
                  />
                  AEMET
                </span>
              ) : null}
            </div>

            <div className="flex items-center gap-1" role="group" aria-label="Inspeccionar horizonte">
              {points.map((pt) => (
                <button
                  key={pt.horizon}
                  type="button"
                  aria-pressed={pt.horizon === inspected.horizon}
                  onClick={() => setActiveHorizon(pt.horizon)}
                  className={cn(
                    'nums inline-flex min-h-9 items-center justify-center rounded-control px-2 py-1 text-caption transition-colors sm:min-h-0 sm:px-1.5 sm:py-0.5 pointer-coarse:min-h-9',
                    pt.horizon === inspected.horizon
                      ? 'bg-accent-soft font-semibold text-accent'
                      : 'text-fg-3 hover:bg-panel-2 hover:text-fg',
                  )}
                >
                  {pt.label}
                </button>
              ))}
            </div>
          </div>
        </div>
      )}
    </Panel>
  )
}
