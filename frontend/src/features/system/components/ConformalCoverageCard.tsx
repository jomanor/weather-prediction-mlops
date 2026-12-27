import { useMemo, useState } from 'react'

import { Badge } from '@/components/ui/Badge'
import { Panel, PanelHeader } from '@/components/ui/Panel'
import { Readout } from '@/components/ui/Readout'
import { targetOf } from '@/features/system/lib/model-utils'
import {
  BENCHMARK_HORIZONS,
  type ModelsVerification,
  type SystemModel,
} from '@/features/system/queries'
import { clamp, EMPTY, formatInteger, formatNumber, formatPercent, isNum, PRECISION } from '@/lib/format'

interface HorizonCoverageRow {
  horizon: number
  offlineCoverage: number | null
  liveCoverage: number | null
  width: number | null
  level: number
  n: number
}

interface ConformalCoverageCardProps {
  models: readonly SystemModel[]
  verification: ModelsVerification | null | undefined
}

/**
 * 80 % Conformal Coverage (CQR) & Sharpness card:
 * - Compact summary readouts (live coverage vs 80 % nominal, mean width)
 * - Per-horizon `+1 h..+24 h` coverage tracks with `[68 %, 92 %]` valid corridor
 * - 14-day live realized coverage trend SVG sparkline
 */
export function ConformalCoverageCard({ models, verification }: ConformalCoverageCardProps) {
  const [activeTrendIdx, setActiveTrendIdx] = useState<number | null>(null)

  const rows = useMemo<HorizonCoverageRow[]>(() => {
    const tempByH = new Map<number, SystemModel>()
    for (const model of models) {
      if (model.stage === 'production' && targetOf(model) === 'temperature' && !tempByH.has(model.horizon_hours)) {
        tempByH.set(model.horizon_hours, model)
      }
    }
    const verByH = new Map((verification?.horizons ?? []).map((row) => [row.horizon_hours, row]))

    return BENCHMARK_HORIZONS.map((horizon) => {
      const model = tempByH.get(horizon)
      const ver = verByH.get(horizon)
      const offlineCoverage =
        model?.interval?.test_coverage ??
        model?.calibration?.test_coverage ??
        model?.calibration?.coverage ??
        model?.metrics.coverage ??
        null
      const width =
        ver?.mean_width ??
        model?.interval?.mean_width ??
        model?.calibration?.mean_width ??
        null
      const level = ver?.interval_level ?? model?.interval?.level ?? 0.8
      return {
        horizon,
        offlineCoverage,
        liveCoverage: ver?.coverage ?? null,
        width,
        level,
        n: ver?.interval_n || ver?.n || 0,
      }
    })
  }, [models, verification])

  const overallLiveCoverage = useMemo(() => {
    if (isNum(verification?.overall?.coverage)) return verification.overall.coverage
    const liveValues = rows.map((r) => r.liveCoverage).filter((v): v is number => isNum(v))
    if (liveValues.length > 0) {
      return liveValues.reduce((s, v) => s + v, 0) / liveValues.length
    }
    const offValues = rows.map((r) => r.offlineCoverage).filter((v): v is number => isNum(v))
    return offValues.length > 0 ? offValues.reduce((s, v) => s + v, 0) / offValues.length : null
  }, [rows, verification])

  const overallWidth = useMemo(() => {
    if (isNum(verification?.overall?.mean_width)) return verification.overall.mean_width
    const widths = rows.map((r) => r.width).filter((v): v is number => isNum(v))
    return widths.length > 0 ? widths.reduce((s, v) => s + v, 0) / widths.length : null
  }, [rows, verification])

  const calibratedOk = isNum(overallLiveCoverage)
    ? Math.abs(overallLiveCoverage - 0.8) <= 0.12
    : null

  const trend = useMemo(
    () => (verification?.recent_trend ?? []).filter((pt) => isNum(pt.interval_coverage)),
    [verification],
  )
  const inspectedTrend =
    activeTrendIdx !== null ? trend[activeTrendIdx] ?? null : trend.at(-1) ?? null

  // Sparkline geometry
  const SW = 340
  const SH = 54
  const SPAD = 6
  const sparkPoints = trend.map((pt, index) => {
    const x =
      trend.length > 1
        ? SPAD + (index / (trend.length - 1)) * (SW - SPAD * 2)
        : SW / 2
    const cov = clamp(pt.interval_coverage ?? 0.8, 0.4, 1)
    const y = SPAD + (1 - (cov - 0.4) / 0.6) * (SH - SPAD * 2)
    return { x: Math.round(x * 10) / 10, y: Math.round(y * 10) / 10, pt }
  })
  const nominalY = Math.round((SPAD + (1 - (0.8 - 0.4) / 0.6) * (SH - SPAD * 2)) * 10) / 10

  return (
    <Panel flush className="flex flex-col">
      <PanelHeader
        compact
        title="Cobertura de intervalos 80 %"
        subtitle="Observaciones dentro de la banda CQR"
        actions={
          calibratedOk !== null ? (
            <Badge dense tone={calibratedOk ? 'ok' : 'warn'}>
              {calibratedOk ? 'Calibrado (±12 pp)' : 'Fuera de banda'}
            </Badge>
          ) : null
        }
      />

      <div className="flex-1 space-y-3 p-3.5">
        <div className="grid grid-cols-2 gap-3 rounded-control border border-line bg-panel-2/30 px-3 py-2">
          <Readout
            compact
            label="Cobertura real"
            value={
              isNum(overallLiveCoverage)
                ? formatPercent(overallLiveCoverage * 100, PRECISION.probability)
                : EMPTY
            }
            hint="Objetivo: 80 %"
          />
          <Readout
            compact
            label="Amplitud media"
            value={
              isNum(overallWidth)
                ? `±${formatNumber(overallWidth / 2, PRECISION.error)}`
                : EMPTY
            }
            unit={isNum(overallWidth) ? '°C' : undefined}
          />
        </div>

        {/* Per-horizon coverage tracks */}
        <ul className="space-y-2" aria-label="Cobertura por horizonte">
          {rows.map((row) => {
            const offPos = isNum(row.offlineCoverage)
              ? clamp(row.offlineCoverage * 100, 2, 98)
              : null
            const livePos = isNum(row.liveCoverage) ? clamp(row.liveCoverage * 100, 2, 98) : null
            const nominalPos = clamp(row.level * 100, 10, 95)

            return (
              <li
                key={row.horizon}
                className="grid min-w-0 grid-cols-[2.75rem_minmax(3rem,1fr)_7.5rem] items-center gap-2 text-caption"
              >
                <span className="nums font-semibold text-fg">+{row.horizon} h</span>

                <div className="relative h-4 flex items-center" aria-hidden="true">
                  <div className="relative h-1.5 w-full rounded-chip bg-panel-2">
                    {/* [68%, 92%] valid corridor */}
                    <span
                      className="absolute inset-y-0 rounded-chip bg-ok/20"
                      style={{ left: '68%', width: '24%' }}
                    />
                    {/* Nominal 80% dashed line */}
                    <span
                      className="absolute -top-1 h-3.5 w-0 border-r border-dashed border-fg-3"
                      style={{ left: `${nominalPos}%` }}
                    />
                    {offPos !== null ? (
                      <span
                        title={`Test offline: ${formatPercent(offPos, PRECISION.percent)}`}
                        className="absolute top-1/2 h-2.5 w-2.5 -translate-x-1/2 -translate-y-1/2 rounded-chip border border-model bg-panel"
                        style={{ left: `${offPos}%` }}
                      />
                    ) : null}
                    {livePos !== null ? (
                      <span
                        title={`En vivo: ${formatPercent(livePos, PRECISION.percent)}`}
                        className="absolute top-1/2 h-2.5 w-2.5 -translate-x-1/2 -translate-y-1/2 rounded-chip bg-ok"
                        style={{ left: `${livePos}%` }}
                      />
                    ) : null}
                  </div>
                </div>

                <span className="nums text-right text-fg-2">
                  <strong className="font-semibold text-fg">
                    {isNum(row.liveCoverage)
                      ? formatPercent(row.liveCoverage * 100, PRECISION.percent)
                      : isNum(row.offlineCoverage)
                        ? formatPercent(row.offlineCoverage * 100, PRECISION.percent)
                        : EMPTY}
                  </strong>
                  {isNum(row.width)
                    ? ` · ±${formatNumber(row.width / 2, PRECISION.temperature)} °C`
                    : ''}
                </span>
              </li>
            )
          })}
        </ul>

        <div className="flex flex-wrap items-center gap-3 text-caption text-fg-3">
          <span className="inline-flex items-center gap-1">
            <span aria-hidden="true" className="h-2 w-2 rounded-chip bg-ok" />
            En vivo
          </span>
          <span className="inline-flex items-center gap-1">
            <span aria-hidden="true" className="h-2 w-2 rounded-chip border border-model bg-panel" />
            Test offline
          </span>
          <span className="inline-flex items-center gap-1">
            <span aria-hidden="true" className="h-2 w-4 rounded-chip bg-ok/25" />
            Banda válida (68–92 %)
          </span>
        </div>

        {/* 14-day live coverage trend sparkline */}
        {trend.length > 1 ? (
          <div className="border-t border-line/70 pt-2.5">
            <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-caption">
              <span className="font-medium text-fg-2">Tendencia diaria (últimos {trend.length} días)</span>
              {inspectedTrend ? (
                <span className="nums text-fg-3">
                  {inspectedTrend.date}:{' '}
                  <strong className="text-fg">
                    {formatPercent((inspectedTrend.interval_coverage ?? 0) * 100, PRECISION.probability)}
                  </strong>{' '}
                  (n {formatInteger(inspectedTrend.n_samples)})
                </span>
              ) : null}
            </div>
            <svg
              role="img"
              aria-label="Tendencia diaria de cobertura de intervalos 80 por ciento"
              viewBox={`0 0 ${SW} ${SH}`}
              className="h-14 w-full select-none"
              onMouseLeave={() => setActiveTrendIdx(null)}
            >
              <line
                x1={SPAD}
                x2={SW - SPAD}
                y1={nominalY}
                y2={nominalY}
                stroke="var(--fg-3)"
                strokeDasharray="3 3"
              />
              <polyline
                fill="none"
                stroke="var(--accent)"
                strokeWidth="1.75"
                points={sparkPoints.map((p) => `${p.x},${p.y}`).join(' ')}
              />
              {sparkPoints.map((p, idx) => (
                <circle
                  key={p.pt.date}
                  cx={p.x}
                  cy={p.y}
                  r={activeTrendIdx === idx ? 3.5 : 2}
                  fill={activeTrendIdx === idx ? 'var(--accent)' : 'var(--panel)'}
                  stroke="var(--accent)"
                  strokeWidth="1.25"
                  className="cursor-pointer"
                  onMouseEnter={() => setActiveTrendIdx(idx)}
                  onClick={() => setActiveTrendIdx(idx)}
                />
              ))}
            </svg>
          </div>
        ) : null}
      </div>
    </Panel>
  )
}
