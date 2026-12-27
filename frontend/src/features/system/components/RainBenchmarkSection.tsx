import { CloudRain } from 'lucide-react'
import { useMemo, useRef, useState } from 'react'

import { usePreferences } from '@/app/preferences'
import { Badge } from '@/components/ui/Badge'
import { Button } from '@/components/ui/Button'
import { DraggableColGroup, DraggableTableHeader } from '@/components/ui/DraggableTableHeader'
import { EmptyState } from '@/components/ui/Feedback'
import { Panel, PanelHeader } from '@/components/ui/Panel'
import { Readout } from '@/components/ui/Readout'
import { TableColumnsMenu, TableFilterRow } from '@/components/ui/TableControls'
import { shortAlgorithm } from '@/features/system/components/ChampionMatrix'
import { ML_GLOSSARY, targetOf } from '@/features/system/lib/model-utils'
import type {
  HorizonBenchmark,
  HorizonBenchmarkCity,
  HorizonBenchmarkSummary,
  HorizonSeriesPoint,
  ModelsVerification,
  RainBenchmarkMetrics,
  SystemModel,
} from '@/features/system/queries'
import { useTableColumns } from '@/hooks/useTableColumns'
import { cn } from '@/lib/cn'
import {
  clamp,
  EMPTY,
  formatDateTime,
  formatInteger,
  formatNumber,
  formatPercent,
  formatPrecipitation,
  isNum,
  PRECISION,
} from '@/lib/format'
import { filterRows, type ColumnSpec } from '@/lib/table-columns'

interface RainStationRow {
  city: string
  rain: RainBenchmarkMetrics
}

const RAIN_SUMMARY_COLUMNS: readonly ColumnSpec<RainStationRow>[] = [
  {
    id: 'city',
    label: 'Estación',
    width: 124,
    min: 84,
    value: (row) => row.city,
  },
  {
    id: 'rain_events',
    label: 'Episodios',
    width: 76,
    min: 64,
    align: 'right',
    hint: 'Horas con lluvia (> 0,1 mm)',
    value: (row) => formatInteger(row.rain.rain_events),
  },
  {
    id: 'model_brier',
    label: 'Brier',
    width: 78,
    min: 64,
    align: 'right',
    hint: ML_GLOSSARY.brier,
    value: (row) => formatNumber(row.rain.model_brier, PRECISION.error),
  },
  {
    id: 'climatology_brier',
    label: 'Clima',
    width: 78,
    min: 64,
    wideOnly: true,
    align: 'right',
    hint: 'Brier climatológico',
    value: (row) => formatNumber(row.rain.climatology_brier, PRECISION.error),
  },
  {
    id: 'brier_skill',
    label: 'Mejora',
    width: 112,
    min: 84,
    align: 'right',
    hint: ML_GLOSSARY.skillRain,
    value: (row) => formatNumber(row.rain.brier_skill, PRECISION.skill),
  },
  {
    id: 'hit_rate',
    label: 'Acierto',
    width: 76,
    min: 64,
    wideOnly: true,
    align: 'right',
    hint: ML_GLOSSARY.hitRate,
    value: (row) =>
      isNum(row.rain.hit_rate) ? formatPercent(row.rain.hit_rate * 100, PRECISION.percent) : EMPTY,
  },
  {
    id: 'n',
    label: 'Muestras',
    width: 74,
    min: 62,
    wideOnly: true,
    align: 'right',
    value: (row) => formatInteger(row.rain.n_samples),
  },
]

function skillTone(skill: number | null | undefined): 'ok' | 'warn' | 'bad' | 'neutral' {
  if (!isNum(skill)) return 'neutral'
  if (skill >= 0.25) return 'ok'
  if (skill >= 0) return 'warn'
  return 'bad'
}

interface RainTimelineChartProps {
  points: readonly HorizonSeriesPoint[]
  city: string
  horizon: number
}

/**
 * Pure responsive SVG dual timeline: observed rainfall bars (mm) + rain event
 * markers overlaid with predicted rain probability (%) and 50 % threshold.
 */
function RainTimelineChart({ points, city, horizon }: RainTimelineChartProps) {
  const { units } = usePreferences()
  const [activeIndex, setActiveIndex] = useState<number | null>(null)

  const rainPoints = useMemo(
    () =>
      points.filter(
        (pt) =>
          isNum(pt.model_rain_prob) ||
          isNum(pt.observed_rain_mm) ||
          pt.observed_will_rain !== null,
      ),
    [points],
  )

  if (rainPoints.length === 0) {
    return (
      <EmptyState
        icon={CloudRain}
        title="Sin serie horaria de lluvia"
        description="Sin horas solapadas con lluvia y probabilidad."
      />
    )
  }

  const W = 680
  const H = 204
  const PAD = { left: 42, right: 42, top: 14, bottom: 26 }
  const plotW = W - PAD.left - PAD.right
  const plotH = H - PAD.top - PAD.bottom

  const maxMm = Math.max(
    2,
    rainPoints.reduce((max, pt) => Math.max(max, pt.observed_rain_mm ?? 0), 0) * 1.15,
  )

  const xOf = (index: number) =>
    PAD.left +
    (rainPoints.length > 1 ? (index / (rainPoints.length - 1)) * plotW : plotW / 2)
  const yProb = (prob: number | null) => {
    if (!isNum(prob)) return null
    const clamped = clamp(prob, 0, 1)
    return Math.round((PAD.top + (1 - clamped) * plotH) * 10) / 10
  }
  const barHeight = (mm: number | null) => {
    if (!isNum(mm) || mm <= 0) return 0
    return Math.max(2, Math.round((clamp(mm / maxMm, 0, 1) * plotH * 0.85) * 10) / 10)
  }

  const barW = clamp(plotW / Math.max(rainPoints.length, 1) - 2, 3, 18)
  const probPolyline = rainPoints
    .map((pt, idx) => {
      const y = yProb(pt.model_rain_prob)
      return y === null ? null : `${xOf(idx)},${y}`
    })
    .filter((entry): entry is string => entry !== null)
    .join(' ')

  const inspected =
    activeIndex !== null ? rainPoints[activeIndex] ?? null : rainPoints.at(-1) ?? null
  const midY = yProb(0.5) ?? PAD.top + plotH / 2
  const xTickIndices = [
    0,
    Math.floor((rainPoints.length - 1) / 2),
    rainPoints.length - 1,
  ].filter((v, i, arr) => v >= 0 && arr.indexOf(v) === i)

  return (
    <div className="space-y-2.5 p-3.5">
      {/* Crisp inspection strip */}
      <div
        aria-live="polite"
        className="flex min-h-8 flex-wrap items-center justify-between gap-2 rounded-control border border-line bg-panel-2/40 px-3 py-1.5 text-caption"
      >
        {inspected ? (
          <>
            <span className="nums font-semibold text-fg">
              {formatDateTime(inspected.timestamp)}
            </span>
            <span className="nums flex flex-wrap items-center gap-x-4 gap-y-0.5 text-fg-2">
              <span>
                Probabilidad prevista:{' '}
                <strong className="text-model">
                  {isNum(inspected.model_rain_prob)
                    ? formatPercent(inspected.model_rain_prob * 100, PRECISION.probability)
                    : EMPTY}
                </strong>
              </span>
              <span>
                Lluvia observada:{' '}
                <strong className="text-fg">
                  {formatPrecipitation(inspected.observed_rain_mm, units)}
                </strong>
              </span>
              <span>
                Episodio (&gt; 0,1 mm):{' '}
                <strong className={inspected.observed_will_rain ? 'text-accent' : 'text-fg-3'}>
                  {inspected.observed_will_rain === null
                    ? EMPTY
                    : inspected.observed_will_rain
                      ? 'Sí llovió'
                      : 'Seco'}
                </strong>
              </span>
            </span>
          </>
        ) : null}
      </div>

      <svg
        role="img"
        aria-label={`Línea temporal de lluvia observada frente a probabilidad prevista en ${city} (+${horizon} h)`}
        viewBox={`0 0 ${W} ${H}`}
        className="h-52 w-full select-none"
        onMouseLeave={() => setActiveIndex(null)}
      >
        {/* Horizontal probability grid */}
        {[0, 0.25, 0.5, 0.75, 1].map((tick) => {
          const y = yProb(tick)
          if (y === null) return null
          return (
            <g key={tick}>
              <line
                x1={PAD.left}
                x2={W - PAD.right}
                y1={y}
                y2={y}
                stroke={tick === 0.5 ? 'var(--line-strong)' : 'var(--grid)'}
                strokeDasharray={tick === 0.5 ? '4 3' : '2 4'}
              />
              <text
                x={PAD.left - 6}
                y={y + 3.5}
                textAnchor="end"
                fill="var(--fg-3)"
                fontSize="10"
                className="nums"
              >
                {formatPercent(tick * 100, PRECISION.percent)}
              </text>
            </g>
          )
        })}

        {/* Right axis rain mm max label */}
        <text
          x={W - PAD.right + 6}
          y={PAD.top + 10}
          textAnchor="start"
          fill="var(--fg-3)"
          fontSize="10"
          className="nums"
        >
          {formatNumber(maxMm, PRECISION.precipitation)} mm
        </text>
        <text
          x={W - PAD.right + 6}
          y={midY + 3.5}
          textAnchor="start"
          fill="var(--fg-3)"
          fontSize="9.5"
        >
          50 %
        </text>

        {/* Observed rain bars */}
        {rainPoints.map((pt, idx) => {
          const bh = barHeight(pt.observed_rain_mm)
          const cx = xOf(idx)
          const focused = activeIndex === idx
          return (
            <g key={pt.timestamp}>
              {bh > 0 ? (
                <rect
                  x={cx - barW / 2}
                  y={PAD.top + plotH - bh}
                  width={barW}
                  height={bh}
                  rx="1.5"
                  fill="var(--rain-3)"
                  fillOpacity={focused ? 0.9 : 0.45}
                />
              ) : null}
              {pt.observed_will_rain ? (
                <circle
                  cx={cx}
                  cy={PAD.top + plotH - 3}
                  r={2.5}
                  fill="var(--accent)"
                />
              ) : null}
            </g>
          )
        })}

        {/* Model predicted rain probability curve */}
        {probPolyline ? (
          <polyline
            fill="none"
            stroke="var(--model)"
            strokeWidth="2"
            points={probPolyline}
          />
        ) : null}

        {/* Interactive columns */}
        {rainPoints.map((pt, idx) => {
          const cx = xOf(idx)
          const cy = yProb(pt.model_rain_prob)
          const focused = activeIndex === idx
          const hitW = Math.max(8, plotW / Math.max(rainPoints.length, 1))
          return (
            <g key={`hit-${pt.timestamp}`}>
              {focused ? (
                <line
                  x1={cx}
                  x2={cx}
                  y1={PAD.top}
                  y2={PAD.top + plotH}
                  stroke="var(--accent)"
                  strokeOpacity="0.4"
                  strokeDasharray="2 2"
                />
              ) : null}
              {cy !== null && (focused || rainPoints.length <= 28) ? (
                <circle
                  cx={cx}
                  cy={cy}
                  r={focused ? 4.5 : 2.5}
                  fill={focused ? 'var(--accent)' : 'var(--model)'}
                  stroke="var(--panel)"
                  strokeWidth="1.25"
                />
              ) : null}
              <rect
                x={cx - hitW / 2}
                y={PAD.top}
                width={hitW}
                height={plotH}
                fill="transparent"
                className="cursor-pointer"
                onMouseEnter={() => setActiveIndex(idx)}
                onClick={() => setActiveIndex(idx)}
              />
            </g>
          )
        })}

        {/* X axis labels */}
        {xTickIndices.map((idx) => (
          <text
            key={`xt-${idx}`}
            x={xOf(idx)}
            y={H - 6}
            textAnchor={idx === 0 ? 'start' : idx === rainPoints.length - 1 ? 'end' : 'middle'}
            fill="var(--fg-3)"
            fontSize="10"
            className="nums"
          >
            {formatDateTime(rainPoints[idx].timestamp)}
          </text>
        ))}
      </svg>

      <div className="flex flex-wrap items-center gap-4 text-caption text-fg-3">
        <span className="inline-flex items-center gap-1.5">
          <span aria-hidden="true" className="h-0.5 w-3.5 bg-model" />
          Probabilidad prevista (%)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span aria-hidden="true" className="h-2.5 w-2.5 rounded-chip bg-rain-3/60" />
          Lluvia observada (mm)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span aria-hidden="true" className="h-0 w-3.5 border-t border-dashed border-line-strong" />
          Umbral de aviso 50 %
        </span>
      </div>
    </div>
  )
}

export interface RainBenchmarkSectionProps {
  city: string
  hours: number
  horizon: number
  benchmark: HorizonBenchmark | null | undefined
  summary: HorizonBenchmarkSummary | null | undefined
  summaryCities: readonly HorizonBenchmarkCity[]
  models: readonly SystemModel[]
  verification: ModelsVerification | null | undefined
  onSelectCity: (city: string) => void
  showTimeline?: boolean
  showLeaderboard?: boolean
}

/**
 * Rain Probabilistic Benchmark panel:
 * - 6 plain-Spanish KPI cards (Índice Brier, Mejora frente a climatología,
 *   Tasa de acierto, Lluvias detectadas, Falsas alarmas, Discriminación AUC)
 * - Observed rainfall vs predicted rain probability timeline SVG
 * - Draggable-column Rain Station Leaderboard (`meteoml.table.rain-benchmark.v1`)
 * - Graceful fallback to `/models` + `/models/verification` when older backends omit `rain`.
 */
export function RainBenchmarkSection({
  city,
  hours,
  horizon,
  benchmark,
  summary,
  summaryCities,
  models,
  verification,
  onSelectCity,
  showTimeline = true,
  showLeaderboard = true,
}: RainBenchmarkSectionProps) {
  const tableRef = useRef<HTMLTableElement | null>(null)
  const rainTable = useTableColumns('rain-benchmark', RAIN_SUMMARY_COLUMNS)

  const rainChampion = useMemo(
    () =>
      models.find(
        (m) =>
          m.stage === 'production' &&
          targetOf(m) === 'rain' &&
          m.horizon_hours === horizon,
      ) ?? null,
    [models, horizon],
  )

  const verHorizon = useMemo(
    () => (verification?.horizons ?? []).find((row) => row.horizon_hours === horizon) ?? null,
    [verification, horizon],
  )

  /* Prefer live city/national `rain` benchmark block; gracefully fall back to registry + verification. */
  const liveRain: RainBenchmarkMetrics | null = benchmark?.rain ?? summary?.rain ?? null
  const isFallback = liveRain === null

  const kpiMetrics: RainBenchmarkMetrics = useMemo(() => {
    if (liveRain) return liveRain
    return {
      n_samples: verHorizon?.rain_n || rainChampion?.metrics.n_test || 0,
      rain_events: 0,
      prevalence: rainChampion?.metrics.prevalence ?? null,
      model_brier: verHorizon?.rain_brier ?? rainChampion?.metrics.brier ?? null,
      climatology_brier: null,
      persistence_brier: rainChampion?.metrics.persistence_brier ?? null,
      brier_skill: verHorizon?.rain_skill ?? rainChampion?.metrics.skill_score ?? null,
      hit_rate: null,
      recall: null,
      false_alarm_rate: null,
      mean_predicted_prob: null,
      auc_roc: rainChampion?.metrics.auc_roc ?? null,
    }
  }, [liveRain, verHorizon, rainChampion])

  const rainRows = useMemo<RainStationRow[]>(
    () =>
      summaryCities
        .filter((entry): entry is HorizonBenchmarkCity & { rain: RainBenchmarkMetrics } =>
          Boolean(entry.rain && entry.rain.n_samples > 0),
        )
        .map((entry) => ({ city: entry.city, rain: entry.rain })),
    [summaryCities],
  )

  const shownRainRows = useMemo(
    () => filterRows(rainRows, rainTable.columns, rainTable.filters),
    [rainRows, rainTable.columns, rainTable.filters],
  )

  const championAlgo = rainChampion
    ? shortAlgorithm(rainChampion.name, rainChampion.model_type)
    : null

  return (
    <div className="space-y-4">
      {/* KPI Scorecard */}
      <Panel flush>
        <PanelHeader
          compact
          title="Benchmark de lluvia (probabilidad)"
          subtitle={city ? `${city} · ${hours} h · +${horizon} h` : `Horizonte +${horizon} h`}
          actions={
            <div className="flex flex-wrap items-center gap-1.5">
              {championAlgo ? (
                <Badge dense tone="model">
                  Campeón lluvia +{horizon} h: {championAlgo}
                </Badge>
              ) : null}
              {isFallback ? (
                <Badge dense tone="neutral">
                  Respaldo registro/verificación
                </Badge>
              ) : (
                <Badge dense tone="ok">
                  {formatInteger(kpiMetrics.rain_events)} episodios · n{' '}
                  {formatInteger(kpiMetrics.n_samples)}
                </Badge>
              )}
            </div>
          }
        />

        <div className="grid grid-cols-1 divide-y divide-line sm:grid-cols-2 lg:grid-cols-3 lg:divide-x">
          <div className="px-3.5 py-2.5">
            <Readout
              compact
              label="Índice Brier"
              value={formatNumber(kpiMetrics.model_brier, PRECISION.error)}
              hint={
                isNum(kpiMetrics.climatology_brier) || isNum(kpiMetrics.persistence_brier)
                  ? `clima ${formatNumber(kpiMetrics.climatology_brier, PRECISION.error)} · pers. ${formatNumber(kpiMetrics.persistence_brier, PRECISION.error)}`
                  : undefined
              }
            />
          </div>

          <div className="px-3.5 py-2.5">
            <Readout
              compact
              label="Mejora frente a climatología"
              value={formatNumber(kpiMetrics.brier_skill, PRECISION.skill)}
              trailing={
                isNum(kpiMetrics.brier_skill) ? (
                  <Badge dense tone={skillTone(kpiMetrics.brier_skill)}>
                    {kpiMetrics.brier_skill > 0 ? 'Supera referencia' : 'Sin mejora'}
                  </Badge>
                ) : null
              }
            />
          </div>

          <div className="px-3.5 py-2.5">
            <Readout
              compact
              label="Tasa de acierto"
              value={
                isNum(kpiMetrics.hit_rate)
                  ? formatPercent(kpiMetrics.hit_rate * 100, PRECISION.probability)
                  : EMPTY
              }
            />
          </div>

          <div className="px-3.5 py-2.5">
            <Readout
              compact
              label="Lluvias detectadas"
              value={
                isNum(kpiMetrics.recall)
                  ? formatPercent(kpiMetrics.recall * 100, PRECISION.probability)
                  : EMPTY
              }
            />
          </div>

          <div className="px-3.5 py-2.5">
            <Readout
              compact
              label="Falsas alarmas"
              value={
                isNum(kpiMetrics.false_alarm_rate)
                  ? formatPercent(kpiMetrics.false_alarm_rate * 100, PRECISION.probability)
                  : EMPTY
              }
            />
          </div>

          <div className="px-3.5 py-2.5">
            <Readout
              compact
              label="Discriminación (AUC)"
              value={formatNumber(kpiMetrics.auc_roc, PRECISION.skill)}
            />
          </div>
        </div>
      </Panel>

      {/* Dual Rain Timeline */}
      {showTimeline ? (
        <Panel flush>
          <PanelHeader
            compact
            title="Lluvia observada frente a probabilidad prevista"
            subtitle={city ? `${city} · +${horizon} h` : undefined}
          />
          <RainTimelineChart
            points={benchmark?.series ?? []}
            city={city}
            horizon={horizon}
          />
        </Panel>
      ) : null}

      {/* Draggable Rain Station Leaderboard */}
      {showLeaderboard ? (
        <Panel flush>
          <PanelHeader
            compact
            title="Comparativa nacional de lluvia"
            subtitle={`Brier y mejora por estación (+${horizon} h)`}
            actions={
              rainRows.length > 0 ? (
                <div className="flex flex-wrap items-center gap-2">
                  {rainTable.filtersActive ? (
                    <Button size="sm" variant="ghost" onClick={rainTable.clearFilters}>
                      Limpiar filtros
                    </Button>
                  ) : null}
                  <TableColumnsMenu
                    columns={rainTable.columns}
                    onToggle={rainTable.toggle}
                    onMove={rainTable.move}
                    onResize={rainTable.resize}
                    onReset={rainTable.reset}
                  />
                </div>
              ) : null
            }
          />

          {rainRows.length === 0 ? (
            <EmptyState
              icon={CloudRain}
              title="Sin comparativa nacional de lluvia todavía"
              description="Sin métricas de lluvia por estación."
            />
          ) : (
            <div
              role="region"
              aria-label="Comparativa nacional de lluvia"
              tabIndex={0}
              className="max-sm:overflow-x-auto overscroll-contain"
            >
              <table
                ref={tableRef}
                role="grid"
                aria-label="Benchmark de lluvia por estación"
                className="w-full table-fixed border-collapse text-label"
              >
                <DraggableColGroup columns={rainTable.visible} mode="percent" />
                <thead>
                  <DraggableTableHeader table={rainTable} tableRef={tableRef} />
                  <TableFilterRow
                    columns={rainTable.visible}
                    filters={rainTable.filters}
                    onChange={rainTable.setFilter}
                  />
                </thead>
                <tbody>
                  {shownRainRows.map((row) => {
                    const selected = row.city === city
                    const skill = row.rain.brier_skill
                    const tone = skillTone(skill)
                    const barPct = isNum(skill) ? clamp(skill * 100, 0, 100) : 0
                    const beatsClima =
                      isNum(row.rain.model_brier) &&
                      isNum(row.rain.climatology_brier) &&
                      row.rain.model_brier < row.rain.climatology_brier

                    return (
                      <tr
                        key={row.city}
                        role="row"
                        tabIndex={0}
                        aria-selected={selected}
                        data-selected={selected}
                        onClick={() => onSelectCity(row.city)}
                        onKeyDown={(event) => {
                          if (event.key !== 'Enter' && event.key !== ' ') return
                          event.preventDefault()
                          onSelectCity(row.city)
                        }}
                        className={cn(
                          'row-hover cursor-pointer border-b border-line/60 last:border-0',
                          selected && 'bg-panel-2',
                        )}
                      >
                        {rainTable.visible.map((column) => {
                          switch (column.id) {
                            case 'city':
                              return (
                                <td
                                  key={column.id}
                                  title={row.city}
                                  className="relative truncate px-2 py-1.5 font-medium text-fg"
                                >
                                  {selected ? (
                                    <span
                                      aria-hidden="true"
                                      className="absolute inset-y-0 left-0 w-0.5 bg-accent"
                                    />
                                  ) : null}
                                  {row.city}
                                </td>
                              )
                            case 'rain_events':
                              return (
                                <td
                                  key={column.id}
                                  className="nums truncate px-2 py-1.5 text-right text-fg-2"
                                >
                                  {formatInteger(row.rain.rain_events)}
                                </td>
                              )
                            case 'model_brier':
                              return (
                                <td
                                  key={column.id}
                                  className={cn(
                                    'nums truncate px-2 py-1.5 text-right',
                                    beatsClima ? 'font-semibold text-fg' : 'text-fg-2',
                                  )}
                                >
                                  {formatNumber(row.rain.model_brier, PRECISION.error)}
                                </td>
                              )
                            case 'climatology_brier':
                              return (
                                <td
                                  key={column.id}
                                  className="nums truncate px-2 py-1.5 text-right text-fg-3"
                                >
                                  {formatNumber(row.rain.climatology_brier, PRECISION.error)}
                                </td>
                              )
                            case 'brier_skill':
                              return (
                                <td key={column.id} className="nums px-2 py-1.5 text-right">
                                  <div className="inline-flex max-w-full items-center justify-end gap-1.5">
                                    {isNum(skill) ? (
                                      <span
                                        aria-hidden="true"
                                        className="hidden h-1.5 w-10 shrink-0 overflow-hidden rounded-chip bg-panel-2 md:inline-block"
                                      >
                                        <span
                                          className={cn(
                                            'block h-full rounded-chip',
                                            tone === 'ok'
                                              ? 'bg-ok'
                                              : tone === 'warn'
                                                ? 'bg-warn'
                                                : 'bg-bad',
                                          )}
                                          style={{ width: `${barPct}%` }}
                                        />
                                      </span>
                                    ) : null}
                                    <Badge dense tone={tone}>
                                      {formatNumber(skill, PRECISION.skill)}
                                    </Badge>
                                  </div>
                                </td>
                              )
                            case 'hit_rate':
                              return (
                                <td
                                  key={column.id}
                                  className="nums truncate px-2 py-1.5 text-right text-fg-2"
                                >
                                  {isNum(row.rain.hit_rate)
                                    ? formatPercent(row.rain.hit_rate * 100, PRECISION.percent)
                                    : EMPTY}
                                </td>
                              )
                            case 'n':
                              return (
                                <td
                                  key={column.id}
                                  className="nums truncate px-2 py-1.5 text-right text-fg-3"
                                >
                                  {formatInteger(row.rain.n_samples)}
                                </td>
                              )
                            default:
                              return <td key={column.id} />
                          }
                        })}
                      </tr>
                    )
                  })}
                  {shownRainRows.length === 0 ? (
                    <tr>
                      <td colSpan={rainTable.visible.length} className="px-4 py-5 text-center">
                        <p className="text-label text-fg-3">
                          Ninguna estación coincide con los filtros.
                        </p>
                      </td>
                    </tr>
                  ) : null}
                </tbody>
              </table>
            </div>
          )}
        </Panel>
      ) : null}
    </div>
  )
}
