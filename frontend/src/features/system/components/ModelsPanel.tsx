import { Boxes, ChevronDown, ChevronRight, GitCompareArrows } from 'lucide-react'
import { memo, useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'

import type { RegistryModel } from '@/api/schemas'
import { Badge } from '@/components/ui/Badge'
import { Button } from '@/components/ui/Button'
import { DraggableColGroup, DraggableTableHeader } from '@/components/ui/DraggableTableHeader'
import { EmptyState, ErrorState, TableSkeleton } from '@/components/ui/Feedback'
import { Panel, PanelHeader } from '@/components/ui/Panel'
import { Segmented } from '@/components/ui/Segmented'
import { TableColumnsMenu, TableFilterRow } from '@/components/ui/TableControls'
import {
  ChampionMatrix,
  shortAlgorithm,
  type ChampionSlotKey,
} from '@/features/system/components/ChampionMatrix'
import { DriftBadge } from '@/features/system/components/DriftBadge'
import { HorizonDecayChart } from '@/features/system/components/HorizonDecayChart'
import { LiveTelemetryStrip } from '@/features/system/components/LiveTelemetryStrip'
import { ModelCardDetail } from '@/features/system/components/ModelCardDetail'
import { ModelDiffArena, resolveDefaultPair } from '@/features/system/components/ModelDiffArena'
import { SectionCustomizer } from '@/features/system/components/SectionCustomizer'
import {
  ML_GLOSSARY,
  modelKey,
  TARGET_LABELS,
  targetOf,
} from '@/features/system/lib/model-utils'
import { useSectionPrefs, type SectionDefinition } from '@/features/system/lib/view-prefs'
import {
  useModels,
  useModelsFull,
  useModelsShadow,
  useModelsVerification,
  type ShadowPair,
  type SystemModel,
  type VerificationHorizonRow,
} from '@/features/system/queries'
import { useCoarsePointer } from '@/hooks/useCoarsePointer'
import { useTableColumns } from '@/hooks/useTableColumns'
import { cn } from '@/lib/cn'
import {
  clamp,
  EMPTY,
  formatDateTime,
  formatNumber,
  formatPercent,
  isNum,
  PRECISION,
} from '@/lib/format'
import { driftLabel, driftTone, modelDriftPsi } from '@/lib/models'
import {
  defaultColumns,
  filterRows,
  MIN_COLUMN_WIDTH,
  type ColumnSpec,
  type TableColumn,
} from '@/lib/table-columns'

type SkillTone = 'ok' | 'warn' | 'bad' | 'neutral'
type StageFilter = 'production' | 'staging' | 'superseded' | 'all'

type ModelsSectionId = 'campeones' | 'arena' | 'evolucion' | 'registro'

const MODELS_SECTIONS: readonly SectionDefinition<ModelsSectionId>[] = [
  { id: 'campeones', label: 'Campeones', defaultVisible: true },
  { id: 'arena', label: 'Comparador Arena', defaultVisible: true },
  { id: 'evolucion', label: 'Evolución por horizonte', defaultVisible: true },
  { id: 'registro', label: 'Registro de modelos', defaultVisible: true },
]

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

/** Localise registry targets (`temperature` -> `Temperatura`, `rain` -> `Lluvia`). */
export function targetLabel(model: Pick<RegistryModel, 'name' | 'target'>): string {
  const resolved = targetOf(model)
  if (resolved) return TARGET_LABELS[resolved]
  return model.target || EMPTY
}

/**
 * Algorithm part of a registry name (`temp_prediction_1h_ElasticNet` ->
 * `ElasticNet`). Preserves unknown custom names intact.
 */
export function modelAlgorithm(name: string): string {
  return name.replace(/^(?:temp|rain)_prediction_\d+h_/, '')
}

/** Format raw `YYYYMMDD_HHMMSS` artifact versions cleanly without oversized digit runs. */
export function formatModelVersion(version: string): string {
  const match = version.match(/^(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})$/)
  if (!match) return version
  const [, year, month, day, hour, minute] = match
  return `${year}-${month}-${day} ${hour}:${minute}`
}

/** Production first, then staging, then history; unknown stages sink last. */
const STAGE_ORDER: Record<string, number> = { production: 0, staging: 1, superseded: 2 }
const TARGET_ORDER: Record<string, number> = { temperature: 0, temp: 0, rain: 1, precipitation: 1 }

function horizonRank(horizon: number | null | undefined): number {
  return isNum(horizon) && horizon > 0 ? horizon : Number.MAX_SAFE_INTEGER
}

/**
 * Display order of the registry table:
 * stage (production -> staging -> superseded), target (temperature -> rain),
 * numeric horizon (+1h, +3h, +6h, +12h, +24h), name, and newest created_at first.
 */
export function sortModels<
  T extends {
    name: string
    target?: string | null
    horizon_hours?: number | null
    stage?: string | null
    created_at?: string | null
  },
>(models: readonly T[]): T[] {
  return [...models].sort(
    (a, b) =>
      (STAGE_ORDER[a.stage ?? ''] ?? 3) - (STAGE_ORDER[b.stage ?? ''] ?? 3) ||
      (TARGET_ORDER[(a.target ?? '').toLowerCase()] ?? 2) -
        (TARGET_ORDER[(b.target ?? '').toLowerCase()] ?? 2) ||
      horizonRank(a.horizon_hours) - horizonRank(b.horizon_hours) ||
      a.name.localeCompare(b.name) ||
      (b.created_at ?? '').localeCompare(a.created_at ?? ''),
  )
}

/** Skill thresholds: >= 0.3 is a solid win, 0-0.3 marginal, < 0 worse than the baseline. */
export function skillTone(skill: number | null | undefined): SkillTone {
  if (!isNum(skill)) return 'neutral'
  if (skill >= 0.3) return 'ok'
  if (skill >= 0) return 'warn'
  return 'bad'
}

function skillText(model: Pick<SystemModel, 'metrics'>): string {
  return formatNumber(model.metrics.skill_score ?? null, PRECISION.skill)
}

const SKILL_REFERENCE_LABELS: Record<string, string> = {
  persistence_rmse: 'persistencia (RMSE)',
  climatology_brier: 'climatología (Brier, tasa base)',
  persistence_brier: 'persistencia (Brier)',
}

export function skillReferenceLabel(reference: string | null | undefined): string {
  if (!reference) return 'referencia no registrada'
  return SKILL_REFERENCE_LABELS[reference] ?? reference
}

export function skillHint(models: readonly Pick<SystemModel, 'metrics'>[]): string {
  const base = 'Skill = 1 − error del modelo / error de referencia'
  const references = models.map((model) => model.metrics.skill_reference ?? null)
  const first = references[0] ?? null
  if (first && references.every((reference) => reference === first)) {
    return `${base}: ${skillReferenceLabel(first)}. Cada fila indica la suya.`
  }
  return `${base}. El badge de cada fila indica cuál; «referencia no registrada» si el registro no la guardó.`
}

function isRainRow(model: Pick<SystemModel, 'name' | 'target'>): boolean {
  return targetOf(model) === 'rain'
}

function primaryMetricText(model: Pick<SystemModel, 'name' | 'target' | 'metrics'>): string {
  if (isRainRow(model) && !isNum(model.metrics.rmse)) {
    return formatNumber(model.metrics.brier ?? null, PRECISION.error)
  }
  return formatNumber(model.metrics.rmse ?? null, PRECISION.error)
}

function secondaryMetricText(model: Pick<SystemModel, 'name' | 'target' | 'metrics'>): string {
  if (isRainRow(model) && !isNum(model.metrics.mae)) {
    return formatNumber(model.metrics.auc_roc ?? null, PRECISION.skill)
  }
  return formatNumber(model.metrics.mae ?? null, PRECISION.error)
}

function tertiaryMetricText(model: Pick<SystemModel, 'name' | 'target' | 'metrics'>): string {
  if (isRainRow(model) && !isNum(model.metrics.r2)) {
    return formatNumber(model.metrics.auc_pr ?? null, PRECISION.skill)
  }
  return formatNumber(model.metrics.r2 ?? null, PRECISION.skill)
}

function coverageText(
  model: Pick<SystemModel, 'name' | 'target' | 'metrics' | 'interval'>,
): string {
  if (isRainRow(model) && !isNum(model.metrics.coverage)) {
    return isNum(model.metrics.prevalence)
      ? formatPercent(model.metrics.prevalence * 100, PRECISION.probability)
      : EMPTY
  }
  const { coverage, level } = { coverage: model.metrics.coverage, level: model.interval?.level }
  const value = isNum(coverage) ? formatPercent(coverage * 100, PRECISION.percent) : EMPTY
  return isNum(level) ? `${value} obj. ${formatPercent(level * 100, PRECISION.percent)}` : value
}

/**
 * Registry columns. Column IDs stay aligned with `table-catalog.ts` so saved
 * layouts keep working; default visible columns fit inside ~700 px with zero
 * horizontal overflow.
 */
export const MODEL_COLUMNS: readonly ColumnSpec<SystemModel>[] = [
  {
    id: 'model',
    label: 'Modelo',
    width: 148,
    min: 108,
    value: (model) =>
      `${targetLabel(model)} +${model.horizon_hours}h ${modelAlgorithm(model.name)} ${shortAlgorithm(model.name, model.model_type)} ${model.name} ${model.version}`,
  },
  {
    id: 'target',
    label: 'Objetivo',
    width: 76,
    min: 64,
    hidden: true,
    value: (model) => targetLabel(model),
  },
  {
    id: 'horizon',
    label: 'Plazo',
    width: 68,
    min: 58,
    hidden: true,
    align: 'right',
    hint: 'Horizonte en horas',
    value: (model) => `+${model.horizon_hours} h`,
  },
  {
    id: 'rmse',
    label: 'RMSE/Brier',
    width: 72,
    min: 60,
    wideOnly: true,
    align: 'right',
    hint: `Temperatura: ${ML_GLOSSARY.rmse} · Lluvia: ${ML_GLOSSARY.brier}`,
    value: primaryMetricText,
  },
  {
    id: 'mae',
    label: 'MAE/AUC',
    width: 68,
    min: 58,
    wideOnly: true,
    align: 'right',
    hint: `Temperatura: ${ML_GLOSSARY.mae} · Lluvia: ${ML_GLOSSARY.aucRoc}`,
    value: secondaryMetricText,
  },
  {
    id: 'r2',
    label: 'R²/PR',
    width: 60,
    min: 56,
    wideOnly: true,
    align: 'right',
    hint: `R² en temperatura · ${ML_GLOSSARY.aucPr} en lluvia`,
    value: tertiaryMetricText,
  },
  {
    id: 'skill',
    label: 'Skill',
    width: 64,
    min: 56,
    align: 'right',
    hint: `Skill: ${ML_GLOSSARY.skillTemp}`,
    value: skillText,
  },
  {
    id: 'coverage',
    label: 'Cob./Prev.',
    width: 70,
    min: 60,
    wideOnly: true,
    align: 'right',
    hint: `${ML_GLOSSARY.cqr}; prevalencia en lluvia`,
    value: coverageText,
  },
  {
    id: 'drift',
    label: 'Deriva',
    width: 64,
    min: 56,
    wideOnly: true,
    hint: `PSI: <0,10 estable, <=0,25 aviso, >0,25 deriva`,
    value: (model) => driftLabel(modelDriftPsi(model)) ?? EMPTY,
  },
  {
    id: 'trained',
    label: 'Entrenado',
    width: 96,
    min: 80,
    hidden: true,
    value: (model) => formatDateTime(model.created_at),
  },
  {
    id: 'stage',
    label: 'Estado',
    width: 108,
    min: 84,
    value: (model) => stageLabel(model.stage),
  },
]

const NUMERIC_COLUMNS: Record<string, true> = {
  horizon: true,
  rmse: true,
  mae: true,
  r2: true,
  coverage: true,
  trained: true,
}

export interface ModelsPanelProps {
  /** Auto-open the Champion-vs-Challenger Diff Arena (e.g. from `?compare=auto`). */
  autoCompare?: boolean
}

export function ModelsPanel({ autoCompare = false }: ModelsPanelProps) {
  const models = useModels()
  const [expanded, setExpanded] = useState<string | null>(null)
  const [stageFilter, setStageFilter] = useState<StageFilter>('all')
  const [selectedSlot, setSelectedSlot] = useState<ChampionSlotKey | null>(null)
  const [arenaOpen, setArenaOpen] = useState<boolean>(autoCompare)
  const [arenaDetached, setArenaDetached] = useState(false)
  const [pairAKey, setPairAKey] = useState<string | null>(null)
  const [pairBKey, setPairBKey] = useState<string | null>(null)
  const tableRef = useRef<HTMLTableElement | null>(null)
  const preResizeWidthsRef = useRef<Map<string, number> | null>(null)
  const coarse = useCoarsePointer()
  const sections = useSectionPrefs('modelos', MODELS_SECTIONS)

  useEffect(() => {
    if (autoCompare) {
      setArenaOpen(true)
      sections.show('arena')
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps -- only respond to URL autoCompare transitions
  }, [autoCompare])

  /* Load full registry payload lazily when opening a Model Card or Diff Arena. */
  const needsFull = expanded !== null || arenaOpen
  const fullRegistry = useModelsFull({ enabled: needsFull })
  const verification = useModelsVerification(30)
  const shadow = useModelsShadow(50)

  const toggleExpanded = useCallback(
    (key: string) => setExpanded((current) => (current === key ? null : key)),
    [],
  )

  const fullByKey = useMemo(() => {
    const map = new Map<string, SystemModel>()
    for (const entry of fullRegistry?.data?.models ?? []) {
      map.set(modelKey(entry), entry)
    }
    return map
  }, [fullRegistry?.data?.models])

  const ordered = useMemo(
    () => sortModels(models.data?.models ?? []),
    [models.data?.models],
  )

  /** Enriched models list for Diff Arena (prefers full payload with params/importances). */
  const arenaModels = useMemo(
    () => ordered.map((item) => fullByKey.get(modelKey(item)) ?? item),
    [ordered, fullByKey],
  )

  const stageCounts = useMemo(() => {
    const counts = { production: 0, staging: 0, superseded: 0, all: ordered.length }
    for (const model of ordered) {
      if (model.stage === 'production') counts.production += 1
      else if (model.stage === 'staging') counts.staging += 1
      else if (model.stage === 'superseded') counts.superseded += 1
    }
    return counts
  }, [ordered])

  const stageOptions = useMemo(
    () => [
      { value: 'production' as const, label: `Producción (${stageCounts.production})` },
      { value: 'staging' as const, label: `Staging (${stageCounts.staging})` },
      { value: 'superseded' as const, label: `Sustituidos (${stageCounts.superseded})` },
      { value: 'all' as const, label: `Todos (${stageCounts.all})` },
    ],
    [stageCounts],
  )

  const handleSelectMatrixSlot = useCallback(
    (slot: ChampionSlotKey | null, championKey: string | null) => {
      setSelectedSlot(slot)
      if (slot) {
        setStageFilter('all')
        setExpanded(championKey)
        sections.show('registro')
      }
    },
    [sections],
  )

  const handleComparePair = useCallback(
    (champion: SystemModel, challenger: SystemModel) => {
      setPairAKey(modelKey(champion))
      setPairBKey(modelKey(challenger))
      setArenaOpen(true)
      sections.show('arena')
    },
    [sections],
  )

  const handleCompareRow = useCallback(
    (clicked: SystemModel) => {
      const target = targetOf(clicked)
      const sameSlot = ordered.filter(
        (m) => targetOf(m) === target && m.horizon_hours === clicked.horizon_hours,
      )
      const champ = sameSlot.find((m) => m.stage === 'production')
      const staging = sameSlot.find((m) => m.stage === 'staging')
      if (clicked.stage === 'production' && staging) {
        handleComparePair(clicked, staging)
        return
      }
      if (champ && modelKey(champ) !== modelKey(clicked)) {
        handleComparePair(champ, clicked)
        return
      }
      const fallback = ordered.find(
        (m) => modelKey(m) !== modelKey(clicked) && targetOf(m) === target,
      )
      if (fallback) {
        handleComparePair(fallback, clicked)
      } else {
        const pair = resolveDefaultPair(ordered)
        if (pair) {
          setPairAKey(pair[0])
          setPairBKey(pair[1])
          setArenaOpen(true)
          sections.show('arena')
        }
      }
    },
    [ordered, handleComparePair, sections],
  )

  const handleOpenArenaDefault = useCallback(() => {
    setArenaOpen(true)
    sections.show('arena')
  }, [sections])

  const stageAndSlotFiltered = useMemo(
    () =>
      ordered.filter((model) => {
        if (stageFilter !== 'all' && model.stage !== stageFilter) return false
        if (selectedSlot) {
          if (targetOf(model) !== selectedSlot.target) return false
          if (model.horizon_hours !== selectedSlot.horizon) return false
        }
        return true
      }),
    [ordered, stageFilter, selectedSlot],
  )

  const table = useTableColumns('modelos', MODEL_COLUMNS)
  const defaultLayout = useMemo(() => defaultColumns(MODEL_COLUMNS, table.wide), [table.wide])
  const hasCustomWidth = useMemo(
    () =>
      table.columns.some((column) => {
        const baseline = defaultLayout.find((entry) => entry.id === column.id)
        return baseline !== undefined && column.width !== baseline.width
      }),
    [table.columns, defaultLayout],
  )

  const captureRenderedWidths = useCallback((): Map<string, number> => {
    const widths = new Map<string, number>()
    const tableEl = tableRef.current
    if (!tableEl) return widths
    for (const th of tableEl.querySelectorAll<HTMLTableCellElement>('thead th[data-col-id]')) {
      const colId = th.dataset.colId
      if (!colId) continue
      const rendered = Math.round(th.getBoundingClientRect().width)
      if (rendered > 0) widths.set(colId, rendered)
    }
    return widths
  }, [])

  /* Snapshot every visible column's rendered pixel width before flipping the
     table from proportional `'percent'` mode to explicit `'px'` mode so the
     first border drag never jolts sideways. */
  const resizeWithSnapshot = useCallback(
    (id: string, width: number) => {
      const captured = preResizeWidthsRef.current
      preResizeWidthsRef.current = null
      if (!hasCustomWidth) {
        const widths = captured && captured.size > 0 ? captured : captureRenderedWidths()
        for (const [colId, rendered] of widths) {
          if (colId !== id) table.resize(colId, rendered)
        }
      }
      table.resize(id, width)
    },
    [captureRenderedWidths, hasCustomWidth, table],
  )

  const shown = useMemo(
    () => filterRows(stageAndSlotFiltered, table.columns, table.filters),
    [stageAndSlotFiltered, table.columns, table.filters],
  )

  const headerTable = useMemo(
    () => ({
      ...table,
      resize: resizeWithSnapshot,
      visible: table.visible.map((column) =>
        column.id === 'skill' ? { ...column, hint: skillHint(shown) } : column,
      ),
    }),
    [table, resizeWithSnapshot, shown],
  )

  const verificationByHorizon = useMemo(() => {
    const map = new Map<number, VerificationHorizonRow>()
    for (const row of verification?.data?.horizons ?? []) {
      map.set(row.horizon_hours, row)
    }
    return map
  }, [verification?.data?.horizons])

  const shadowBySlot = useMemo(() => {
    const map = new Map<string, ShadowPair>()
    for (const pair of shadow?.data?.pairs ?? []) {
      map.set(`${pair.target}:${pair.horizon_hours}`, pair)
    }
    return map
  }, [shadow?.data?.pairs])

  const columns = table.visible
  const span = columns.length + 1
  const total = models.data?.count ?? 0
  const hasAnyFilter = table.filtersActive || stageFilter !== 'all' || selectedSlot !== null
  const expanderWidth = table.wide && !coarse ? 32 : 48
  const totalColumnWidth = useMemo(
    () => expanderWidth + columns.reduce((sum, column) => sum + column.width, 0),
    [expanderWidth, columns],
  )
  const minTableWidth = useMemo(
    () => expanderWidth + columns.reduce((sum, column) => sum + (column.min ?? MIN_COLUMN_WIDTH), 0),
    [expanderWidth, columns],
  )

  const clearAllFilters = useCallback(() => {
    table.clearFilters()
    setStageFilter('all')
    setSelectedSlot(null)
  }, [table])

  return (
    <div className="space-y-4">
      <div className="px-4 sm:px-6">
        <SectionCustomizer
          sections={MODELS_SECTIONS}
          visibility={sections.visibility}
          onToggle={sections.toggle}
          onReset={sections.reset}
          isCustomized={sections.isCustomized}
        />
      </div>

      {ordered.length > 0 && sections.isVisible('campeones') ? (
        <div className="px-4 sm:px-6">
          <ChampionMatrix
            models={ordered}
            selectedSlot={selectedSlot}
            onSelectSlot={handleSelectMatrixSlot}
            onComparePair={handleComparePair}
            onOpenArena={handleOpenArenaDefault}
          />
        </div>
      ) : null}

      {ordered.length >= 2 && sections.isVisible('arena') ? (
        <div className="px-4 sm:px-6">
          <ModelDiffArena
            models={arenaModels}
            shadowPairs={shadow.data?.pairs ?? []}
            open={arenaOpen}
            onOpenChange={setArenaOpen}
            modelAKey={pairAKey}
            modelBKey={pairBKey}
            onChangePair={(a, b) => {
              setPairAKey(a)
              setPairBKey(b)
            }}
            detached={arenaDetached}
            onDetachedChange={setArenaDetached}
          />
        </div>
      ) : null}

      {ordered.length > 0 && sections.isVisible('evolucion') ? (
        <div className="space-y-3 px-4 sm:px-6">
          <HorizonDecayChart models={ordered} verification={verification.data} />
          <LiveTelemetryStrip />
        </div>
      ) : null}

      {sections.isVisible('registro') ? (
        <div className="px-4 sm:px-6">
          <Panel flush className="min-w-0 overflow-hidden">
            <PanelHeader
              compact
              title="Modelos registrados"
              actions={
                models.data ? (
                  <div className="flex flex-wrap items-center gap-2">
                    {hasAnyFilter ? (
                      <Button size="sm" variant="ghost" onClick={clearAllFilters}>
                        Limpiar filtros
                      </Button>
                    ) : null}
                    <TableColumnsMenu
                      columns={table.columns}
                      onToggle={table.toggle}
                      onMove={table.move}
                      onResize={resizeWithSnapshot}
                      onReset={table.reset}
                    />
                    <span className="nums text-caption text-fg-3">
                      {hasAnyFilter ? `${shown.length} de ${total}` : `${total} artefactos`}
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
                description="Ejecuta python -m pipeline.train para registrar el primer modelo."
              />
            ) : (
              <>
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line bg-panel-2/40 px-3.5 py-2">
                  <Segmented
                    value={stageFilter}
                    onChange={setStageFilter}
                    options={stageOptions}
                    label="Filtrar registro por etapa"
                    className="flex-wrap"
                  />
                  {selectedSlot ? (
                    <div className="flex items-center gap-2">
                      <Badge dense tone="accent">
                        Ranura: {TARGET_LABELS[selectedSlot.target]} +{selectedSlot.horizon} h
                      </Badge>
                      <Button
                        size="sm"
                        variant="ghost"
                        onClick={() => setSelectedSlot(null)}
                      >
                        Quitar ranura
                      </Button>
                    </div>
                  ) : null}
                </div>

                <div
                  role="region"
                  aria-label="Modelos registrados"
                  tabIndex={0}
                  className={cn(
                    'w-full overscroll-contain',
                    hasCustomWidth ? 'overflow-x-auto' : 'overflow-x-auto sm:overflow-x-hidden',
                  )}
                >
                  <table
                    ref={tableRef}
                    className="w-full table-fixed border-collapse text-label"
                    style={
                      hasCustomWidth
                        ? { minWidth: Math.max(minTableWidth, totalColumnWidth) }
                        : undefined
                    }
                  >
                    <DraggableColGroup
                      columns={columns}
                      leadingWidths={[expanderWidth]}
                      mode={hasCustomWidth ? 'px' : 'percent'}
                    />
                    <thead
                      onPointerDownCapture={(event) => {
                        if (hasCustomWidth) return
                        const target = event.target as HTMLElement | null
                        if (!target?.closest('[role="separator"]')) return
                        preResizeWidthsRef.current = captureRenderedWidths()
                      }}
                    >
                      <DraggableTableHeader
                        table={headerTable}
                        tableRef={tableRef}
                        leading={
                          <th scope="col" className="px-1 py-2" aria-label="Detalle" />
                        }
                      />
                      <TableFilterRow
                        columns={columns}
                        filters={table.filters}
                        onChange={table.setFilter}
                        leading={1}
                      />
                    </thead>
                    <tbody>
                      {shown.map((model) => {
                        const key = modelKey(model)
                        const detailed = fullByKey.get(key) ?? model
                        const target = targetOf(detailed)
                        const verRow =
                          target === 'temperature'
                            ? verificationByHorizon.get(detailed.horizon_hours) ?? null
                            : null
                        const sPair = target
                          ? shadowBySlot.get(`${target}:${detailed.horizon_hours}`) ?? null
                          : null
                        return (
                          <ModelRow
                            key={key}
                            model={model}
                            detailedModel={detailed}
                            verificationRow={verRow}
                            shadowPair={sPair}
                            columns={columns}
                            open={expanded === key}
                            colSpan={span}
                            showMeta={
                              !table.wide && !table.isVisible('target') && !table.isVisible('horizon')
                            }
                            canCompare={ordered.length >= 2}
                            onCompare={handleCompareRow}
                            onToggle={toggleExpanded}
                          />
                        )
                      })}
                      {!shown.length ? (
                        <tr>
                          <td colSpan={span} className="px-4 py-6 text-center">
                            <p className="text-label text-fg-3">
                              Ningún artefacto coincide con los filtros.
                            </p>
                            <Button size="sm" className="mt-2" onClick={clearAllFilters}>
                              Limpiar filtros
                            </Button>
                          </td>
                        </tr>
                      ) : null}
                    </tbody>
                  </table>
                </div>
              </>
            )}
          </Panel>
        </div>
      ) : null}
    </div>
  )
}

const ModelRow = memo(function ModelRow({
  model,
  detailedModel,
  verificationRow,
  shadowPair,
  columns,
  open,
  colSpan,
  showMeta,
  canCompare,
  onCompare,
  onToggle,
}: {
  model: SystemModel
  detailedModel: SystemModel
  verificationRow: VerificationHorizonRow | null
  shadowPair: ShadowPair | null
  columns: TableColumn<SystemModel>[]
  open: boolean
  colSpan: number
  showMeta: boolean
  canCompare: boolean
  onCompare: (model: SystemModel) => void
  onToggle: (key: string) => void
}) {
  const key = modelKey(model)
  return (
    <FragmentRow
      open={open}
      colSpan={colSpan}
      onToggle={() => onToggle(key)}
      summary={columns.map((column) => (
        <td
          key={column.id}
          className={cn(
            'min-w-0 overflow-hidden px-2 py-1.5 align-top',
            column.align === 'right' ? 'text-right' : 'text-left',
            NUMERIC_COLUMNS[column.id] && 'nums',
          )}
        >
          {modelCell(column.id, model, { showMeta, canCompare, onCompare })}
        </td>
      ))}
      detail={
        <ModelCardDetail
          model={detailedModel}
          verificationRow={verificationRow}
          shadowPair={shadowPair}
        />
      }
    />
  )
})

function modelCell(
  id: string,
  model: SystemModel,
  options: {
    showMeta: boolean
    canCompare: boolean
    onCompare: (model: SystemModel) => void
  },
): ReactNode {
  const rain = isRainRow(model)
  switch (id) {
    case 'model': {
      const algo = modelAlgorithm(model.name)
      const shortAlgo = shortAlgorithm(model.name, model.model_type)
      const prefixed = /^(?:temp|rain)_prediction_\d+h_/.test(model.name)
      const heading = prefixed
        ? `${targetLabel(model)} +${model.horizon_hours}h · ${shortAlgo}`
        : algo
      return (
        <div className="min-w-0">
          <div className="truncate font-medium text-fg" title={model.name}>
            {heading}
          </div>
          <div
            className="nums truncate font-mono text-caption text-fg-3"
            title={model.version || undefined}
          >
            {formatModelVersion(model.version)}
          </div>
          {options.showMeta && !prefixed ? (
            <div className="truncate text-caption text-fg-3">
              {targetLabel(model)} +{model.horizon_hours} h
            </div>
          ) : null}
        </div>
      )
    }
    case 'target':
      return <span className="block truncate text-fg-2">{targetLabel(model)}</span>
    case 'horizon':
      return <span className="block truncate text-fg-2">+{model.horizon_hours} h</span>
    case 'rmse':
      if (rain && !isNum(model.metrics.rmse)) {
        return (
          <span className="inline-flex max-w-full flex-col items-end">
            <span className="max-w-full truncate">
              {formatNumber(model.metrics.brier ?? null, PRECISION.error)}
            </span>
            {isNum(model.metrics.brier) ? (
              <span className="max-w-full truncate text-caption text-fg-3">Brier</span>
            ) : null}
          </span>
        )
      }
      return (
        <span className="block truncate">
          {formatNumber(model.metrics.rmse ?? null, PRECISION.error)}
        </span>
      )
    case 'mae':
      if (rain && !isNum(model.metrics.mae)) {
        return (
          <span className="inline-flex max-w-full flex-col items-end">
            <span className="max-w-full truncate">
              {formatNumber(model.metrics.auc_roc ?? null, PRECISION.skill)}
            </span>
            {isNum(model.metrics.auc_roc) ? (
              <span className="max-w-full truncate text-caption text-fg-3">AUC</span>
            ) : null}
          </span>
        )
      }
      return (
        <span className="block truncate">
          {formatNumber(model.metrics.mae ?? null, PRECISION.error)}
        </span>
      )
    case 'r2':
      if (rain && !isNum(model.metrics.r2)) {
        return (
          <span className="inline-flex max-w-full flex-col items-end">
            <span className="max-w-full truncate">
              {formatNumber(model.metrics.auc_pr ?? null, PRECISION.skill)}
            </span>
            {isNum(model.metrics.auc_pr) ? (
              <span className="max-w-full truncate text-caption text-fg-3">PR</span>
            ) : null}
          </span>
        )
      }
      return (
        <span className="block truncate">
          {formatNumber(model.metrics.r2 ?? null, PRECISION.skill)}
        </span>
      )
    case 'skill': {
      const score = model.metrics.skill_score
      const tone = skillTone(score)
      const pct = isNum(score) ? clamp(score * 100, 0, 100) : 0
      return (
        <div className="inline-flex max-w-full flex-col items-end gap-1">
          <Badge
            dense
            className="max-w-full overflow-hidden"
            tone={tone}
            title={`Skill = 1 − error del modelo / ${skillReferenceLabel(
              model.metrics.skill_reference,
            )}`}
          >
            <span className="truncate">{skillText(model)}</span>
          </Badge>
          {isNum(score) ? (
            <span
              aria-hidden="true"
              className="block h-1 w-10 max-w-full overflow-hidden rounded-chip bg-panel-2"
            >
              <span
                className={cn(
                  'block h-full rounded-chip',
                  tone === 'ok' ? 'bg-ok' : tone === 'warn' ? 'bg-warn' : 'bg-bad',
                )}
                style={{ width: `${pct}%` }}
              />
            </span>
          ) : null}
        </div>
      )
    }
    case 'coverage':
      if (rain && !isNum(model.metrics.coverage)) {
        return (
          <span className="inline-flex max-w-full flex-col items-end">
            <span className="max-w-full truncate">
              {isNum(model.metrics.prevalence)
                ? formatPercent(model.metrics.prevalence * 100, PRECISION.probability)
                : EMPTY}
            </span>
            {isNum(model.metrics.prevalence) ? (
              <span className="max-w-full truncate text-caption text-fg-3">Prev.</span>
            ) : null}
          </span>
        )
      }
      return (
        <span className="inline-flex max-w-full flex-col items-end">
          <span className="max-w-full truncate">
            {isNum(model.metrics.coverage)
              ? formatPercent(model.metrics.coverage * 100, PRECISION.percent)
              : EMPTY}
          </span>
          {isNum(model.interval?.level) ? (
            <span className="max-w-full truncate text-caption text-fg-3">
              {`obj. ${formatPercent((model.interval?.level ?? 0) * 100, PRECISION.percent)}`}
            </span>
          ) : null}
        </span>
      )
    case 'drift': {
      const psi = modelDriftPsi(model)
      const tone = driftTone(psi)
      const pct = isNum(psi) ? clamp((psi / 0.35) * 100, 4, 100) : 0
      return (
        <div className="inline-flex max-w-full flex-col items-start gap-1">
          <div className="max-w-full overflow-hidden">
            <DriftBadge model={model} />
          </div>
          {isNum(psi) ? (
            <span
              aria-hidden="true"
              className="block h-1 w-10 max-w-full overflow-hidden rounded-chip bg-panel-2"
            >
              <span
                className={cn(
                  'block h-full rounded-chip',
                  tone === 'bad' ? 'bg-bad' : tone === 'warn' ? 'bg-warn' : 'bg-ok',
                )}
                style={{ width: `${pct}%` }}
              />
            </span>
          ) : null}
        </div>
      )
    }
    case 'trained':
      return <span className="block truncate text-fg-3">{formatDateTime(model.created_at)}</span>
    case 'stage': {
      const label = stageLabel(model.stage)
      return (
        <div className="flex min-w-0 items-center justify-between gap-1">
          <Badge
            dense
            title={label}
            className="min-w-0 max-w-full overflow-hidden"
            tone={
              model.stage === 'production'
                ? 'ok'
                : model.stage === 'staging'
                  ? 'accent'
                  : 'neutral'
            }
          >
            <span className="truncate">{label}</span>
          </Badge>
          {options.canCompare ? (
            <button
              type="button"
              onClick={() => options.onCompare(model)}
              title="Comparar en Arena"
              aria-label={`Comparar ${model.name}`}
              className="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-control border border-line text-fg-3 hover:border-accent hover:text-accent focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent sm:h-6 sm:w-6 pointer-coarse:h-9 pointer-coarse:w-9"
            >
              <GitCompareArrows aria-hidden="true" className="h-3 w-3" />
            </button>
          ) : null}
        </div>
      )
    }
    default:
      return null
  }
}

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
      <tr className="row-hover border-b border-line/60 last:border-0">
        <td className="min-w-0 overflow-hidden px-1 py-2 align-top">
          <button
            type="button"
            onClick={onToggle}
            aria-expanded={open}
            aria-label={open ? 'Ocultar detalles' : 'Mostrar detalles'}
            className="mx-auto flex h-11 w-11 max-w-full items-center justify-center rounded-control border border-line text-fg-3 hover:border-line-strong hover:text-fg focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent md:h-6 md:w-6 pointer-coarse:h-11 pointer-coarse:w-11"
          >
            {open ? (
              <ChevronDown aria-hidden="true" className="h-3.5 w-3.5 md:h-3 md:w-3" />
            ) : (
              <ChevronRight aria-hidden="true" className="h-3.5 w-3.5 md:h-3 md:w-3" />
            )}
          </button>
        </td>
        {summary}
      </tr>
      {open ? (
        <tr className="border-b border-line/60 bg-panel-2/40 last:border-0">
          <td />
          <td colSpan={Math.max(colSpan - 1, 1)} className="min-w-0 overflow-hidden px-4 py-3">
            {detail}
          </td>
        </tr>
      ) : null}
    </>
  )
}
