import { Boxes, ChevronDown, ChevronRight } from 'lucide-react'
import { memo, useCallback, useMemo, useState, type ReactNode } from 'react'

import type { RegistryModel } from '@/api/schemas'
import { Badge } from '@/components/ui/Badge'
import { Button } from '@/components/ui/Button'
import { EmptyState, ErrorState, TableSkeleton } from '@/components/ui/Feedback'
import { Panel, PanelHeader } from '@/components/ui/Panel'
import { TableColumnsMenu, TableFilterRow } from '@/components/ui/TableControls'
import { useModels } from '@/features/system/queries'
import { useTableColumns } from '@/hooks/useTableColumns'
import { cn } from '@/lib/cn'
import { driftLabel, driftTone, modelDriftPsi } from '@/lib/models'
import {
  formatDateTime,
  formatNumber,
  formatPercent,
  formatSigned,
  isNum,
  PRECISION,
} from '@/lib/format'
import { filterRows, type ColumnSpec, type TableColumn } from '@/lib/table-columns'

type SkillTone = 'ok' | 'warn' | 'bad' | 'neutral'

/**
 * Registry stages are the backend's English lifecycle values; the table is
 * Spanish. Anything the registry adds later falls through unchanged rather than
 * printing nothing.
 */
const STAGE_LABELS: Record<string, string> = {
  production: 'Producción',
  staging: 'Staging',
  superseded: 'Sustituido',
  none: 'Sin estado',
}

export function stageLabel(stage: string): string {
  return STAGE_LABELS[stage] ?? stage
}

/**
 * Algorithm part of a registry name (``temp_prediction_1h_ElasticNet`` ->
 * ``ElasticNet``). The phone row shows this instead of the truncated full name:
 * target and horizon are already on their own line, and the prefix is the part
 * that carries no information.
 */
export function modelAlgorithm(name: string): string {
  return name.replace(/^(?:temp|rain)_prediction_\d+h_/, '')
}

/** Production first, then staging, then history; unknown stages sink last. */
const STAGE_ORDER: Record<string, number> = { production: 0, staging: 1, superseded: 2 }

/**
 * Display order of the registry table.
 *
 * The API sorts by ``(model_name, timestamp desc)`` so a model's history stays
 * together; that put 65 artefacts in name order while the panel claimed
 * "newest first". This orders the slots a reader cares about first (what is
 * serving, then what could be promoted) and keeps each slot's newest artefact
 * first.
 */
export function sortModels<T extends { name: string; stage?: string | null; created_at?: string | null }>(
  models: readonly T[],
): T[] {
  return [...models].sort(
    (a, b) =>
      (STAGE_ORDER[a.stage ?? ''] ?? 3) - (STAGE_ORDER[b.stage ?? ''] ?? 3) ||
      a.name.localeCompare(b.name) ||
      (b.created_at ?? '').localeCompare(a.created_at ?? ''),
  )
}

/** Skill thresholds: ≥ 0.3 is a solid win, 0–0.3 marginal, < 0 worse than the baseline. */
export function skillTone(skill: number | null | undefined): SkillTone {
  if (!isNum(skill)) return 'neutral'
  if (skill >= 0.3) return 'ok'
  if (skill >= 0) return 'warn'
  return 'bad'
}

/** Contract 3 drift badge: an absent state (`—`) when the registry has no PSI. */
function DriftBadge({ model }: { model: RegistryModel }) {
  const psi = modelDriftPsi(model)
  const label = driftLabel(psi)
  if (psi === null || label === null) {
    return (
      <span className="nums text-fg-3" title="Sin diagnóstico de deriva en el registro">
        —
      </span>
    )
  }
  return (
    <Badge
      tone={driftTone(psi)}
      title={
        `PSI máx. ${formatNumber(psi, PRECISION.skill)} — mide cuánto cambió la distribución de una ` +
        'entrada entre entrenamiento y test, no la calidad del modelo. La señal accionable es ' +
        'Skill ≤ 0 (el modelo no supera a su referencia).'
      }
    >
      {label}
    </Badge>
  )
}

function skillText(model: RegistryModel): string {
  return formatNumber(model.metrics.skill_score ?? null, PRECISION.skill)
}

/** How each registry `skill_reference` reads in Spanish; an unknown value is
 * shown as-is rather than swallowed. */
const SKILL_REFERENCE_LABELS: Record<string, string> = {
  persistence_rmse: 'persistencia (RMSE)',
  climatology_brier: 'climatología (Brier, tasa base)',
}

/** The reference a row was actually scored against, or neutral wording when the
 * registry document predates `skill_reference` (never assume climatology). */
export function skillReferenceLabel(reference: string | null | undefined): string {
  if (!reference) return 'referencia no registrada'
  return SKILL_REFERENCE_LABELS[reference] ?? reference
}

/**
 * Header copy for the Skill column. It names a reference only while every row
 * on screen carries the same one; a mixed or all-legacy table gets wording that
 * points at each row's badge instead of asserting a denominator.
 */
export function skillHint(models: readonly RegistryModel[]): string {
  const base = 'Skill = 1 − error del modelo / error de referencia'
  const references = models.map((model) => model.metrics.skill_reference ?? null)
  const first = references[0] ?? null
  if (first && references.every((reference) => reference === first)) {
    return `${base}: ${skillReferenceLabel(first)}. Cada fila indica la suya.`
  }
  return `${base}. El badge de cada fila indica cuál; «referencia no registrada» si el registro no la guardó.`
}

function coverageText(model: RegistryModel): string {
  const { coverage, level } = { coverage: model.metrics.coverage, level: model.interval?.level }
  const value = isNum(coverage) ? formatPercent(coverage * 100, PRECISION.percent) : '—'
  return isNum(level) ? `${value} n${formatPercent(level * 100, PRECISION.percent)}` : value
}

/**
 * The registry's fields, in their default order. The user may hide, reorder and
 * resize any of them (UI-06); the expander column stays fixed because it is the
 * row's one control, not a field.
 *
 * Defaults fit a 390 px phone with Modelo, Skill and Estado visible; the rest
 * appear from `sm` up, which is the set the table used to hard-code.
 */
const MODEL_COLUMNS: readonly ColumnSpec<RegistryModel>[] = [
  {
    id: 'model',
    label: 'Modelo',
    width: 124,
    min: 96,
    value: (model) => `${model.name} ${modelAlgorithm(model.name)} ${model.version}`,
  },
  {
    id: 'target',
    label: 'Objetivo',
    width: 88,
    wideOnly: true,
    value: (model) => model.target,
  },
  {
    id: 'horizon',
    label: 'Horizonte',
    width: 88,
    wideOnly: true,
    align: 'right',
    value: (model) => `+${model.horizon_hours} h`,
  },
  {
    id: 'rmse',
    label: 'RMSE',
    width: 64,
    wideOnly: true,
    align: 'right',
    value: (model) => formatNumber(model.metrics.rmse ?? null, PRECISION.error),
  },
  {
    id: 'mae',
    label: 'MAE',
    width: 64,
    wideOnly: true,
    align: 'right',
    value: (model) => formatNumber(model.metrics.mae ?? null, PRECISION.error),
  },
  {
    id: 'r2',
    label: 'R²',
    width: 64,
    wideOnly: true,
    align: 'right',
    value: (model) => formatNumber(model.metrics.r2 ?? null, PRECISION.skill),
  },
  {
    id: 'skill',
    label: 'Skill',
    width: 76,
    align: 'right',
    /* The reference is per row (it changed for rain in 863f81b, and older rows
       carry none); the header title is derived from the rows on screen. */
    hint: 'Skill = 1 − error del modelo / error de referencia',
    value: skillText,
  },
  {
    id: 'coverage',
    label: 'Cobertura',
    width: 88,
    wideOnly: true,
    align: 'right',
    hint:
      'Fracción de residuos de test dentro del intervalo; n80 es el nivel nominal ' +
      'del intervalo (80 %)',
    value: coverageText,
  },
  {
    id: 'drift',
    label: 'Deriva',
    width: 80,
    wideOnly: true,
    hint: 'PSI de deriva train→test por feature (máximo); <0,1 estable, ≤0,25 aviso, >0,25 deriva',
    value: (model) => driftLabel(modelDriftPsi(model)) ?? '—',
  },
  {
    id: 'trained',
    label: 'Entrenado',
    width: 104,
    wideOnly: true,
    value: (model) => formatDateTime(model.created_at),
  },
  {
    id: 'stage',
    label: 'Estado',
    width: 92,
    value: (model) => stageLabel(model.stage),
  },
]

/** Tabular figures on every numeric column; the label columns stay proportional. */
const NUMERIC_COLUMNS: Record<string, true> = {
  horizon: true,
  rmse: true,
  mae: true,
  r2: true,
  coverage: true,
  trained: true,
}

/**
 * Registry tab: one row per artefact, honest metrics folded into an expander.
 *
 * The expander carries only facts the row does not — the persistence and
 * climatology baselines, Brier/AUC, the split and the interval offsets. The
 * skill score it used to repeat is the row's own column, and it printed at a
 * different precision one click away (finding 17).
 *
 * No refresh button: the registry query is cached and refetched on focus, and a
 * button here duplicated the poll the rest of the app already runs (finding 15).
 * The error state keeps `Reintentar`.
 */
export function ModelsPanel() {
  const models = useModels()
  const [expanded, setExpanded] = useState<string | null>(null)
  const toggleExpanded = useCallback(
    (key: string) => setExpanded((current) => (current === key ? null : key)),
    [],
  )
  const ordered = useMemo(() => sortModels(models.data?.models ?? []), [models.data?.models])
  const table = useTableColumns('modelos', MODEL_COLUMNS)
  const shown = useMemo(
    () => filterRows(ordered, table.columns, table.filters),
    [ordered, table.columns, table.filters],
  )

  const columns = table.visible
  const span = columns.length + 1
  const total = models.data?.count ?? 0

  return (
    <div className="space-y-5">
      <div className="px-4 sm:px-6">
        <p className="text-xs text-fg-3">
          Partición temporal, baselines de persistencia/climatología y skill score.
        </p>
      </div>

      <div className="px-4 sm:px-6">
        <Panel flush>
          <PanelHeader
            title="Modelos registrados"
            subtitle="Producción primero; dentro de cada modelo, el artefacto más reciente"
            actions={
              models.data ? (
                <div className="flex flex-wrap items-center gap-2">
                  {table.filtersActive ? (
                    <Button size="sm" variant="ghost" onClick={table.clearFilters}>
                      Limpiar filtros
                    </Button>
                  ) : null}
                  <TableColumnsMenu
                    columns={table.columns}
                    onToggle={table.toggle}
                    onMove={table.move}
                    onResize={table.resize}
                    onReset={table.reset}
                  />
                  <span className="nums text-[10px] text-fg-3">
                    {table.filtersActive ? `${shown.length} de ${total}` : `${total} artefactos`}
                  </span>
                </div>
              ) : null
            }
          />
          {models.isLoading ? (
            <TableSkeleton rows={5} />
          ) : models.isError ? (
            <ErrorState
              title="No se pudo consultar el registro"
              description={models.error.message}
              action={<Button onClick={() => models.refetch()}>Reintentar</Button>}
            />
          ) : !models.data?.models.length ? (
            <EmptyState
              icon={Boxes}
              title="Sin modelos entrenados"
              description="Ejecuta el job de entrenamiento (ml_training.py) para registrar el primer modelo en model_registry."
            />
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full table-fixed border-collapse text-xs">
                <colgroup>
                  <col style={{ width: 32 }} />
                  {columns.map((column) => (
                    <col key={column.id} style={{ width: column.width }} />
                  ))}
                </colgroup>
                <thead>
                  <tr className="border-b border-line">
                    <th className="px-2 py-2" aria-label="Detalle" />
                    {columns.map((column) => (
                      <th
                        key={column.id}
                        title={column.id === 'skill' ? skillHint(shown) : column.hint}
                        className={cn(
                          'label px-2 py-2 font-normal sm:px-4',
                          column.align === 'right' ? 'text-right' : 'text-left',
                        )}
                      >
                        {column.label}
                      </th>
                    ))}
                  </tr>
                  <TableFilterRow
                    columns={columns}
                    filters={table.filters}
                    onChange={table.setFilter}
                    leading={1}
                  />
                </thead>
                <tbody>
                  {shown.map((model) => (
                    <ModelRow
                      key={`${model.name}-${model.version}`}
                      model={model}
                      columns={columns}
                      open={expanded === `${model.name}-${model.version}`}
                      colSpan={span}
                      wide={table.wide}
                      showMeta={
                        !table.wide && !table.isVisible('target') && !table.isVisible('horizon')
                      }
                      onToggle={toggleExpanded}
                    />
                  ))}
                  {!shown.length ? (
                    <tr>
                      <td colSpan={span} className="px-4 py-6 text-center">
                        <p className="text-body text-fg-3">
                          Ningún artefacto coincide con los filtros.
                        </p>
                        <Button size="sm" className="mt-2" onClick={table.clearFilters}>
                          Limpiar filtros
                        </Button>
                      </td>
                    </tr>
                  ) : null}
                </tbody>
              </table>
            </div>
          )}
        </Panel>
      </div>
    </div>
  )
}

/**
 * One registry row, memoised: the table has 75 of them, and filtering changes
 * which rows are shown far more often than it changes a row. With stable props
 * (the column array only changes on a layout edit) a keystroke re-renders the
 * visible set once instead of every row.
 */
const ModelRow = memo(function ModelRow({
  model,
  columns,
  open,
  colSpan,
  wide,
  showMeta,
  onToggle,
}: {
  model: RegistryModel
  columns: TableColumn<RegistryModel>[]
  open: boolean
  colSpan: number
  wide: boolean
  showMeta: boolean
  onToggle: (key: string) => void
}) {
  const key = `${model.name}-${model.version}`
  return (
    <FragmentRow
      open={open}
      colSpan={colSpan}
      onToggle={() => onToggle(key)}
      summary={columns.map((column) => (
        <td
          key={column.id}
          className={cn(
            'px-2 py-2.5 sm:px-4',
            column.align === 'right' ? 'text-right' : 'text-left',
            NUMERIC_COLUMNS[column.id] && 'nums',
          )}
        >
          {modelCell(column.id, model, { wide, showMeta })}
        </td>
      ))}
      detail={
        <DetailGrid
          split={model.split}
          interval={model.interval}
          commit={model.commit}
          rows={[
            [
              'RMSE persistencia',
              formatNumber(model.metrics.persistence_rmse ?? null, PRECISION.error),
            ],
            [
              'RMSE climatología',
              formatNumber(model.metrics.climatology_rmse ?? null, PRECISION.error),
            ],
            ['Brier', formatNumber(model.metrics.brier ?? null, PRECISION.error)],
            [
              'Brier persistencia',
              formatNumber(model.metrics.persistence_brier ?? null, PRECISION.error),
            ],
            [
              'Prevalencia lluvia',
              formatPercent(
                isNum(model.metrics.prevalence) ? model.metrics.prevalence * 100 : null,
                PRECISION.probability,
              ),
            ],
            ['AUC ROC', formatNumber(model.metrics.auc_roc ?? null, PRECISION.skill)],
            ['AUC PR', formatNumber(model.metrics.auc_pr ?? null, PRECISION.skill)],
          ]}
        />
      }
    />
  )
})

/** One cell of the summary row, keyed by the field it shows. */
function modelCell(
  id: string,
  model: RegistryModel,
  options: { wide: boolean; showMeta: boolean },
): ReactNode {
  switch (id) {
    case 'model':
      return (
        <>
          <div className="truncate font-medium text-fg" title={model.name}>
            {options.wide ? model.name : modelAlgorithm(model.name)}
          </div>
          <div className="nums text-[10px] text-fg-3">{model.version}</div>
          {/* On a phone the target/horizon columns are off by default; keep the
              fact under the name rather than losing it, but only while both are
              hidden (a visible column needs no echo). */}
          {options.showMeta ? (
            <div className="truncate text-[10px] text-fg-3">
              {model.target} · +{model.horizon_hours} h
            </div>
          ) : null}
        </>
      )
    case 'target':
      return <span className="block truncate text-fg-2">{model.target}</span>
    case 'horizon':
      return <span className="block truncate text-fg-2">+{model.horizon_hours} h</span>
    case 'rmse':
      return formatNumber(model.metrics.rmse ?? null, PRECISION.error)
    case 'mae':
      return formatNumber(model.metrics.mae ?? null, PRECISION.error)
    case 'r2':
      return formatNumber(model.metrics.r2 ?? null, PRECISION.skill)
    case 'skill':
      return (
        <Badge
          tone={skillTone(model.metrics.skill_score)}
          title={`Skill = 1 − error del modelo / ${skillReferenceLabel(
            model.metrics.skill_reference,
          )}`}
        >
          {skillText(model)}
        </Badge>
      )
    case 'coverage':
      return (
        <span className="block truncate">
          {isNum(model.metrics.coverage)
            ? formatPercent(model.metrics.coverage * 100, PRECISION.percent)
            : '—'}
          {isNum(model.interval?.level) ? (
            <span className="ml-1 text-[10px] text-fg-3">
              {`n${formatPercent((model.interval?.level ?? 0) * 100, PRECISION.percent)}`}
            </span>
          ) : null}
        </span>
      )
    case 'drift':
      return <DriftBadge model={model} />
    case 'trained':
      return <span className="block truncate text-fg-3">{formatDateTime(model.created_at)}</span>
    case 'stage':
      return <Badge tone={model.stage === 'production' ? 'ok' : 'neutral'}>{stageLabel(model.stage)}</Badge>
    default:
      return null
  }
}

/** One model row plus its optional honest-metrics detail row. */
function FragmentRow({
  open,
  colSpan,
  onToggle,
  summary,
  detail,
}: {
  open: boolean
  colSpan: number
  onToggle: () => void
  summary: ReactNode
  detail: ReactNode
}) {
  return (
    <>
      <tr className="border-b border-line/60 last:border-0">
        <td className="px-2 py-2.5 align-top">
          <button
            type="button"
            onClick={onToggle}
            aria-expanded={open}
            aria-label={open ? 'Ocultar detalles' : 'Mostrar detalles'}
            /* 32 px on a phone (WCAG 2.2 target size is 24, thumbs want 44); the
               desktop table keeps its 20 px box so 75 rows still fit. */
            className="flex h-8 w-8 items-center justify-center rounded border border-line text-fg-3 hover:border-line-strong hover:text-fg md:h-5 md:w-5"
          >
            {open ? (
              <ChevronDown className="h-3.5 w-3.5 md:h-3 md:w-3" />
            ) : (
              <ChevronRight className="h-3.5 w-3.5 md:h-3 md:w-3" />
            )}
          </button>
        </td>
        {summary}
      </tr>
      {open ? (
        <tr className="border-b border-line/60 bg-panel-2/40 last:border-0">
          {/* The leading empty cell above already covers one column, so the
              detail cell must span one fewer than the full row. */}
          <td />
          <td colSpan={Math.max(colSpan - 1, 1)} className="px-4 py-3">
            {detail}
          </td>
        </tr>
      ) : null}
    </>
  )
}

function DetailGrid({
  split,
  interval,
  commit,
  rows,
}: {
  split: { kind?: string; train_end?: string | null; val_end?: string | null; test_start?: string | null } | null
  interval: { level?: number | null; lower_offset?: number | null; upper_offset?: number | null } | null
  commit: string | null
  rows: Array<[string, ReactNode]>
}) {
  const items: Array<[string, ReactNode]> = rows.filter(([, value]) => value !== '—')
  if (split) {
    items.push(['Partición', split.kind ?? '—'])
    if (split.test_start) items.push(['Test desde', formatDateTime(split.test_start)])
  }
  if (interval) {
    if (isNum(interval.lower_offset) && isNum(interval.upper_offset)) {
      items.push([
        'Offsets intervalo',
        `${formatSigned(interval.lower_offset, PRECISION.error)} / ${
          formatSigned(interval.upper_offset, PRECISION.error)
        } °C`,
      ])
    }
  }
  if (commit) items.push(['Commit', commit.slice(0, 10)])

  return (
    <dl className="grid grid-cols-2 gap-x-8 gap-y-1.5 sm:grid-cols-4">
      {items.map(([label, value]) => (
        <div key={label} className="flex justify-between gap-3">
          <dt className="text-fg-3">{label}</dt>
          <dd className="nums text-fg-2">{value}</dd>
        </div>
      ))}
    </dl>
  )
}
