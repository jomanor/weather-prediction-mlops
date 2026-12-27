import { useMemo, useState } from 'react'

import { Badge } from '@/components/ui/Badge'
import { Panel, PanelHeader } from '@/components/ui/Panel'
import { ML_GLOSSARY, targetOf } from '@/features/system/lib/model-utils'
import { BENCHMARK_HORIZONS, type SystemModel } from '@/features/system/queries'
import { cn } from '@/lib/cn'
import { clamp, formatInteger, formatNumber, formatPercent, formatSigned, isNum, PRECISION } from '@/lib/format'

interface NormalizedBin {
  index: number
  rangeLabel: string
  meanPred: number
  fracPos: number
  n: number
}

function extractBins(model: SystemModel | null): NormalizedBin[] {
  if (!model) return []
  const raw =
    model.calibration?.reliability_bins?.length
      ? model.calibration.reliability_bins
      : model.diagnostics.calibration_curve ?? []

  return raw
    .map((bin, index) => {
      const meanPred = bin.mean_pred ?? bin.bin_mid ?? null
      const fracPos = bin.frac_pos ?? null
      if (!isNum(meanPred) || !isNum(fracPos)) return null
      const lo = index * 10
      const hi = Math.min(100, (index + 1) * 10)
      return {
        index,
        rangeLabel: `${lo}–${hi} %`,
        meanPred: clamp(meanPred, 0, 1),
        fracPos: clamp(fracPos, 0, 1),
        n: bin.n ?? 0,
      }
    })
    .filter((entry): entry is NormalizedBin => entry !== null)
}

function eceTone(ece: number | null): 'ok' | 'warn' | 'bad' | 'neutral' {
  if (!isNum(ece)) return 'neutral'
  if (ece < 0.03) return 'ok'
  if (ece < 0.06) return 'warn'
  return 'bad'
}

interface CalibrationReliabilityChartProps {
  models: readonly SystemModel[]
}

/**
 * ECMWF-style 10-bin rain probability calibration diagram (`y = x` diagonal
 * + `±0,05` tolerance corridor + lower log-scale sharpness histogram inset).
 */
export function CalibrationReliabilityChart({ models }: CalibrationReliabilityChartProps) {
  const [horizon, setHorizon] = useState<number>(3)
  const [showChallenger, setShowChallenger] = useState(false)
  const [activeBin, setActiveBin] = useState<number | null>(null)

  const rainByHorizon = useMemo(() => {
    const prod = new Map<number, SystemModel>()
    const staging = new Map<number, SystemModel>()
    for (const model of models) {
      if (targetOf(model) !== 'rain') continue
      if (model.stage === 'production' && !prod.has(model.horizon_hours)) {
        prod.set(model.horizon_hours, model)
      }
      if (model.stage === 'staging' && !staging.has(model.horizon_hours)) {
        staging.set(model.horizon_hours, model)
      }
    }
    return { prod, staging }
  }, [models])

  const champion =
    rainByHorizon.prod.get(horizon) ??
    [...rainByHorizon.prod.values()][0] ??
    null
  const effectiveHorizon = champion?.horizon_hours ?? horizon
  const challenger = rainByHorizon.staging.get(effectiveHorizon) ?? null

  const bins = useMemo(() => extractBins(champion), [champion])
  const challengerBins = useMemo(
    () => (showChallenger ? extractBins(challenger) : []),
    [challenger, showChallenger],
  )

  const ece = champion?.calibration?.ece ?? champion?.metrics.ece ?? null
  const brier = champion?.metrics.brier ?? null
  const brierRaw = champion?.calibration?.brier_uncalibrated ?? null
  const logLoss = champion?.calibration?.log_loss ?? champion?.metrics.log_loss ?? null

  // SVG layout (`viewBox="0 0 360 272"`)
  const W = 360
  const H = 272
  const LEFT = 40
  const RIGHT = 342
  const TOP = 12
  const BOTTOM = 186
  const HIST_TOP = 206
  const HIST_BOTTOM = 250
  const plotW = RIGHT - LEFT
  const plotH = BOTTOM - TOP

  const xOf = (p: number) => Math.round((LEFT + clamp(p, 0, 1) * plotW) * 10) / 10
  const yOf = (p: number) => Math.round((BOTTOM - clamp(p, 0, 1) * plotH) * 10) / 10

  const maxLogN = bins.reduce((max, bin) => Math.max(max, Math.log10(bin.n + 1)), 1)
  const inspected = activeBin !== null ? bins[activeBin] ?? null : null

  // ±0.05 tolerance corridor polygon around y = x
  const corridorPoints = [
    `${xOf(0)},${yOf(0.05)}`,
    `${xOf(0.95)},${yOf(1)}`,
    `${xOf(1)},${yOf(1)}`,
    `${xOf(1)},${yOf(0.95)}`,
    `${xOf(0.05)},${yOf(0)}`,
    `${xOf(0)},${yOf(0)}`,
  ].join(' ')

  return (
    <Panel flush className="flex flex-col">
      <PanelHeader
        compact
        title="Calibración de lluvia"
        subtitle="Probabilidad prevista frente a frecuencia real"
        actions={
          <div className="flex flex-wrap items-center gap-1">
            {BENCHMARK_HORIZONS.map((h) => (
              <button
                key={h}
                type="button"
                aria-pressed={effectiveHorizon === h}
                onClick={() => {
                  setHorizon(h)
                  setActiveBin(null)
                }}
                className={cn(
                  'nums rounded-control border px-1.5 py-0.5 text-caption transition-colors',
                  effectiveHorizon === h
                    ? 'border-accent/40 bg-accent-soft font-semibold text-accent'
                    : 'border-line bg-panel text-fg-3 hover:text-fg',
                )}
              >
                +{h} h
              </button>
            ))}
          </div>
        }
      />

      <div className="flex-1 space-y-2.5 p-3.5">
        {/* Summary metric chips */}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5 text-caption">
            <Badge dense tone={eceTone(ece)} title={ML_GLOSSARY.ece}>
              ECE {formatNumber(ece, PRECISION.error)}
            </Badge>
            <Badge dense tone="neutral" title={ML_GLOSSARY.brier}>
              Brier {formatNumber(brier, PRECISION.error)}
              {isNum(brierRaw) ? ` (sin cal. ${formatNumber(brierRaw, PRECISION.error)})` : ''}
            </Badge>
            {isNum(logLoss) ? (
              <Badge dense tone="neutral">
                Log-loss {formatNumber(logLoss, PRECISION.error)}
              </Badge>
            ) : null}
          </div>

          {challenger ? (
            <button
              type="button"
              aria-pressed={showChallenger}
              onClick={() => setShowChallenger((prev) => !prev)}
              className={cn(
                'rounded-control border px-2 py-0.5 text-caption font-medium transition-colors',
                showChallenger
                  ? 'border-accent/40 bg-accent-soft text-accent'
                  : 'border-line bg-panel text-fg-2 hover:border-line-strong',
              )}
            >
              Candidato staging
            </button>
          ) : null}
        </div>

        {/* Live bin inspection strip */}
        <div
          aria-live="polite"
          className="flex min-h-7 flex-wrap items-center justify-between gap-2 rounded-control border border-line bg-panel-2/40 px-2.5 py-1 text-caption"
        >
          {inspected ? (
            <>
              <span className="font-semibold text-fg">Tramo {inspected.rangeLabel}</span>
              <span className="nums text-fg-2">
                Previsto {formatPercent(inspected.meanPred * 100, PRECISION.probability)} · Real{' '}
                {formatPercent(inspected.fracPos * 100, PRECISION.probability)} · Δ{' '}
                {formatSigned((inspected.fracPos - inspected.meanPred) * 100, PRECISION.probability)}{' '}
                pp · n {formatInteger(inspected.n)}
              </span>
            </>
          ) : (
            <span className="text-fg-3">
              {bins.length > 0
                ? 'Pulsa un punto para ver el desvío.'
                : 'Sin tramos de calibración.'}
            </span>
          )}
        </div>

        {bins.length > 0 ? (
          <svg
            role="img"
            aria-label={`Diagrama de fiabilidad de lluvia para horizonte +${effectiveHorizon} h`}
            viewBox={`0 0 ${W} ${H}`}
            className="h-64 w-full select-none"
            onMouseLeave={() => setActiveBin(null)}
          >
            {/* Grid lines */}
            {[0.2, 0.4, 0.6, 0.8, 1.0].map((tick) => (
              <g key={tick}>
                <line
                  x1={LEFT}
                  x2={RIGHT}
                  y1={yOf(tick)}
                  y2={yOf(tick)}
                  stroke="var(--grid)"
                  strokeDasharray="2 3"
                />
                <line
                  x1={xOf(tick)}
                  x2={xOf(tick)}
                  y1={TOP}
                  y2={BOTTOM}
                  stroke="var(--grid)"
                  strokeDasharray="2 3"
                />
                <text
                  x={LEFT - 6}
                  y={yOf(tick) + 3.5}
                  textAnchor="end"
                  fill="var(--fg-3)"
                  fontSize="10"
                  className="nums"
                >
                  {formatPercent(tick * 100, PRECISION.percent)}
                </text>
              </g>
            ))}

            {/* Axes */}
            <line x1={LEFT} x2={RIGHT} y1={BOTTOM} y2={BOTTOM} stroke="var(--line-strong)" />
            <line x1={LEFT} x2={LEFT} y1={TOP} y2={BOTTOM} stroke="var(--line-strong)" />

            {/* ±0.05 tolerance corridor */}
            <polygon points={corridorPoints} fill="var(--ok)" fillOpacity="0.08" />

            {/* Perfect calibration y = x diagonal */}
            <line
              x1={xOf(0)}
              y1={yOf(0)}
              x2={xOf(1)}
              y2={yOf(1)}
              stroke="var(--fg-3)"
              strokeWidth="1.25"
              strokeDasharray="4 3"
            />

            {/* Optional staging challenger curve */}
            {challengerBins.length > 0 ? (
              <polyline
                fill="none"
                stroke="var(--accent)"
                strokeWidth="1.75"
                strokeDasharray="3 3"
                points={challengerBins.map((b) => `${xOf(b.meanPred)},${yOf(b.fracPos)}`).join(' ')}
              />
            ) : null}

            {/* Champion reliability curve */}
            <polyline
              fill="none"
              stroke="var(--model)"
              strokeWidth="2"
              points={bins.map((b) => `${xOf(b.meanPred)},${yOf(b.fracPos)}`).join(' ')}
            />

            {/* Reliability nodes */}
            {bins.map((bin, idx) => {
              const cx = xOf(bin.meanPred)
              const cy = yOf(bin.fracPos)
              const r = clamp(Math.sqrt(Math.max(1, bin.n)) / 14, 3, 6.5)
              const focused = activeBin === idx
              return (
                <circle
                  key={bin.index}
                  cx={cx}
                  cy={cy}
                  r={focused ? r + 1.5 : r}
                  fill={focused ? 'var(--accent)' : 'var(--model)'}
                  stroke="var(--panel)"
                  strokeWidth="1.5"
                  className="cursor-pointer"
                  onMouseEnter={() => setActiveBin(idx)}
                  onClick={() => setActiveBin(idx)}
                />
              )
            })}

            {/* Lower ECMWF sharpness histogram inset */}
            <text x={LEFT} y={HIST_TOP - 4} fill="var(--fg-3)" fontSize="9.5">
              Frecuencia por tramo (escala log n)
            </text>
            <line x1={LEFT} x2={RIGHT} y1={HIST_BOTTOM} y2={HIST_BOTTOM} stroke="var(--line)" />

            {bins.map((bin, idx) => {
              const barW = plotW / Math.max(bins.length, 10) - 4
              const bx = LEFT + (idx / Math.max(bins.length, 10)) * plotW + 2
              const ratio = clamp(Math.log10(bin.n + 1) / Math.max(0.1, maxLogN), 0.05, 1)
              const bh = Math.round(ratio * (HIST_BOTTOM - HIST_TOP - 2) * 10) / 10
              const focused = activeBin === idx
              return (
                <rect
                  key={`hist-${bin.index}`}
                  x={bx}
                  y={HIST_BOTTOM - bh}
                  width={Math.max(4, barW)}
                  height={bh}
                  rx="1.5"
                  fill={focused ? 'var(--accent)' : 'var(--rain-3)'}
                  fillOpacity={focused ? 0.9 : 0.6}
                  className="cursor-pointer"
                  onMouseEnter={() => setActiveBin(idx)}
                  onClick={() => setActiveBin(idx)}
                />
              )
            })}

            {/* X-axis probability ticks */}
            {[0, 0.25, 0.5, 0.75, 1].map((tick) => (
              <text
                key={`x-${tick}`}
                x={xOf(tick)}
                y={H - 6}
                textAnchor="middle"
                fill="var(--fg-3)"
                fontSize="10"
                className="nums"
              >
                {formatPercent(tick * 100, PRECISION.percent)}
              </text>
            ))}
          </svg>
        ) : (
          <p className="rounded-control border border-line bg-panel-2/30 px-3 py-4 text-label text-fg-3">
            Sin puntos por tramo para +{effectiveHorizon} h.
          </p>
        )}
      </div>
    </Panel>
  )
}
