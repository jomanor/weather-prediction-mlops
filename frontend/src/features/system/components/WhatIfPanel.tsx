import { Info } from 'lucide-react'
import { useMemo, type ReactNode } from 'react'

import { useCities } from '@/api/queries'
import type { RegistryModel } from '@/api/schemas'
import { Badge } from '@/components/ui/Badge'
import { Button } from '@/components/ui/Button'
import { EmptyState, ErrorState, TableSkeleton } from '@/components/ui/Feedback'
import { Panel, PanelHeader } from '@/components/ui/Panel'
import { Readout } from '@/components/ui/Readout'
import { Segmented } from '@/components/ui/Segmented'
import { TableColumnsMenu } from '@/components/ui/TableControls'
import { DriftBadge } from '@/features/system/components/DriftBadge'
import {
  modelAlgorithm,
  skillReferenceLabel,
  skillTone,
  stageLabel,
} from '@/features/system/components/ModelsPanel'
import { useModelsFull } from '@/features/system/queries'
import {
  diagnosticCandidate,
  horizonsFor,
  hourLabel,
  sharedSkillReference,
  slotCandidates,
  TARGET_LABELS,
  WHAT_IF_TARGETS,
  type WhatIfTarget,
} from '@/features/system/what-if'
import { useTableColumns } from '@/hooks/useTableColumns'
import { resolveCity, useStationSelection } from '@/hooks/useStationSelection'
import { urlOption, useUrlState, type UrlCodec } from '@/hooks/useUrlState'
import { cn } from '@/lib/cn'
import {
  formatDateTime,
  formatInteger,
  formatNumber,
  isNum,
  PRECISION,
} from '@/lib/format'
import { driftLabel, modelDriftPsi } from '@/lib/models'
import { type ColumnSpec } from '@/lib/table-columns'

/**
 * Read-only what-if explorer (UI-08).
 *
 * The owner picks a target, a horizon and a city, and sees the stored metrics
 * and slice diagnostics of the registry. The comparison ranks the algorithms
 * the registry already scored for that slot. Nothing here trains, writes or
 * calls a new endpoint: the panel only reads `/api/models` in its full shape
 * and says so in the copy.
 */

const TARGET_OPTIONS: ReadonlyArray<{ value: WhatIfTarget; label: string }> = WHAT_IF_TARGETS.map(
  (value) => ({ value, label: TARGET_LABELS[value] }),
)

/** A positive integer or absent; any other URL value falls back to the slot default. */
const HORIZON: UrlCodec<number | null> = {
  fallback: null,
  parse: (raw) => {
    const value = Number(raw)
    return raw !== null && Number.isInteger(value) && value > 0 ? value : null
  },
  format: (value) => String(value),
}

const WHAT_IF_SCHEMA: {
  target: UrlCodec<WhatIfTarget>
  horizon: UrlCodec<number | null>
} = {
  target: urlOption(WHAT_IF_TARGETS, 'temperature'),
  horizon: HORIZON,
}

interface CityRow {
  label: string
  n: number
  rmse: number | null
  mae: number | null
  bias: number | null
  brier: number | null
  selected: boolean
}

const CITY_COLUMNS_TEMP: readonly ColumnSpec<CityRow>[] = [
  { id: 'city', label: 'Ciudad', width: 132, min: 88, value: (row) => row.label },
  {
    id: 'n',
    label: 'Muestras',
    width: 72,
    align: 'right',
    wideOnly: true,
    value: (row) => formatInteger(row.n),
  },
  {
    id: 'mae',
    label: 'MAE',
    width: 64,
    align: 'right',
    hint: 'Error absoluto medio en °C sobre el test temporal',
    value: (row) => formatNumber(row.mae, PRECISION.error),
  },
  {
    id: 'rmse',
    label: 'RMSE',
    width: 64,
    align: 'right',
    wideOnly: true,
    hint: 'Raíz del error cuadrático medio en °C',
    value: (row) => formatNumber(row.rmse, PRECISION.error),
  },
  {
    id: 'bias',
    label: 'Sesgo',
    width: 64,
    align: 'right',
    wideOnly: true,
    hint: 'Predicción − observado; positivo es sobreestimar',
    value: (row) => formatNumber(row.bias, PRECISION.error),
  },
]

const CITY_COLUMNS_RAIN: readonly ColumnSpec<CityRow>[] = [
  { id: 'city', label: 'Ciudad', width: 132, min: 88, value: (row) => row.label },
  {
    id: 'n',
    label: 'Muestras',
    width: 72,
    align: 'right',
    wideOnly: true,
    value: (row) => formatInteger(row.n),
  },
  {
    id: 'brier',
    label: 'Brier',
    width: 72,
    align: 'right',
    hint: 'Brier score del test temporal: menor es mejor',
    value: (row) => formatNumber(row.brier, PRECISION.error),
  },
]

const CANDIDATE_COLUMNS_TEMP: readonly ColumnSpec<RegistryModel>[] = [
  {
    id: 'model',
    label: 'Algoritmo',
    width: 108,
    min: 88,
    value: (model) => `${modelAlgorithm(model.name)} ${model.name}`,
  },
  {
    id: 'stage',
    label: 'Estado',
    width: 100,
    wideOnly: true,
    value: (model) => stageLabel(model.stage),
  },
  {
    id: 'skill',
    label: 'Skill',
    width: 64,
    align: 'right',
    hint: 'Skill = 1 − error del modelo / error de su referencia',
    value: (model) => formatNumber(model.metrics.skill_score ?? null, PRECISION.skill),
  },
  {
    id: 'reference',
    label: 'Referencia',
    width: 168,
    min: 120,
    value: (model) => skillReferenceLabel(model.metrics.skill_reference),
  },
  {
    id: 'mae',
    label: 'MAE',
    width: 64,
    align: 'right',
    wideOnly: true,
    hint: 'Error absoluto medio en °C sobre el test temporal',
    value: (model) => formatNumber(model.metrics.mae ?? null, PRECISION.error),
  },
  {
    id: 'auc',
    label: 'AUC ROC',
    width: 76,
    align: 'right',
    wideOnly: true,
    hint: 'Un guion significa que el registro no guardó AUC para este artefacto',
    value: (model) => formatNumber(model.metrics.auc_roc ?? null, PRECISION.skill),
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
]

const CANDIDATE_COLUMNS_RAIN: readonly ColumnSpec<RegistryModel>[] = [
  {
    id: 'model',
    label: 'Algoritmo',
    width: 108,
    min: 88,
    value: (model) => `${modelAlgorithm(model.name)} ${model.name}`,
  },
  {
    id: 'stage',
    label: 'Estado',
    width: 100,
    wideOnly: true,
    value: (model) => stageLabel(model.stage),
  },
  {
    id: 'skill',
    label: 'Skill',
    width: 64,
    align: 'right',
    hint: 'Skill = 1 − error del modelo / error de su referencia',
    value: (model) => formatNumber(model.metrics.skill_score ?? null, PRECISION.skill),
  },
  {
    id: 'reference',
    label: 'Referencia',
    width: 168,
    min: 120,
    value: (model) => skillReferenceLabel(model.metrics.skill_reference),
  },
  {
    id: 'brier',
    label: 'Brier',
    width: 64,
    align: 'right',
    wideOnly: true,
    hint: 'Brier score del test temporal: menor es mejor',
    value: (model) => formatNumber(model.metrics.brier ?? null, PRECISION.error),
  },
  {
    id: 'auc',
    label: 'AUC ROC',
    width: 76,
    align: 'right',
    wideOnly: true,
    hint: 'Un guion significa que el registro no guardó AUC para este artefacto',
    value: (model) => formatNumber(model.metrics.auc_roc ?? null, PRECISION.skill),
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
]

const NUMERIC_CANDIDATE_COLUMNS: Record<string, true> = {
  skill: true,
  mae: true,
  brier: true,
  auc: true,
  trained: true,
}

const NUMERIC_CITY_COLUMNS: Record<string, true> = {
  n: true,
  mae: true,
  rmse: true,
  bias: true,
  brier: true,
}

const NO_AUC_TITLE = 'El registro no guardó AUC ROC para este artefacto'

function candidateCell(id: string, model: RegistryModel, showMeta: boolean): ReactNode {
  switch (id) {
    case 'model':
      return (
        <>
          <span className="block font-medium break-words text-fg" title={model.name}>
            {modelAlgorithm(model.name)}
          </span>
          {showMeta ? (
            <span className="block break-words text-label text-fg-3">{stageLabel(model.stage)}</span>
          ) : null}
        </>
      )
    case 'stage':
      return (
        <Badge tone={model.stage === 'production' ? 'ok' : 'neutral'}>
          {stageLabel(model.stage)}
        </Badge>
      )
    case 'skill':
      return (
        <Badge
          tone={skillTone(model.metrics.skill_score)}
          title={`Skill = 1 − error del modelo / ${skillReferenceLabel(
            model.metrics.skill_reference,
          )}`}
        >
          {formatNumber(model.metrics.skill_score ?? null, PRECISION.skill)}
        </Badge>
      )
    case 'reference':
      return model.metrics.skill_reference ? (
        <span className="text-fg-2">{skillReferenceLabel(model.metrics.skill_reference)}</span>
      ) : (
        <span
          className="text-fg-3"
          title="El registro no guardó contra qué referencia se calculó el skill"
        >
          referencia no registrada
        </span>
      )
    case 'mae':
      return formatNumber(model.metrics.mae ?? null, PRECISION.error)
    case 'brier':
      return formatNumber(model.metrics.brier ?? null, PRECISION.error)
    case 'auc':
      return isNum(model.metrics.auc_roc) ? (
        formatNumber(model.metrics.auc_roc, PRECISION.skill)
      ) : (
        <span className="text-fg-3" title={NO_AUC_TITLE}>
          —
        </span>
      )
    case 'drift':
      return <DriftBadge model={model} />
    case 'trained':
      return <span className="block truncate text-fg-3">{formatDateTime(model.created_at)}</span>
    default:
      return null
  }
}

export function WhatIfPanel() {
  const [state, setState] = useUrlState(WHAT_IF_SCHEMA)
  const { selectedCity, selectCity } = useStationSelection()
  const registry = useModelsFull()
  const { data: cityList, isError: citiesFailed } = useCities()

  const models = useMemo(() => registry.data?.models ?? [], [registry.data?.models])
  const horizons = useMemo(() => horizonsFor(models, state.target), [models, state.target])
  const horizon =
    state.horizon !== null && horizons.includes(state.horizon)
      ? state.horizon
      : (horizons[0] ?? null)
  const candidates = useMemo(
    () => (horizon === null ? [] : slotCandidates(models, state.target, horizon)),
    [models, state.target, horizon],
  )
  const reference = sharedSkillReference(candidates)
  const diagnostic = diagnosticCandidate(candidates)

  const cities = useMemo(() => (cityList ?? []).map((entry) => entry.name), [cityList])
  const city = resolveCity(selectedCity, cities, cityList !== undefined)

  const cityRows = useMemo<CityRow[]>(
    () =>
      (diagnostic?.diagnostics.by_city ?? []).map((slice) => ({
        label: slice.label,
        n: slice.n,
        rmse: slice.rmse ?? null,
        mae: slice.mae ?? null,
        bias: slice.bias ?? null,
        brier: slice.brier ?? null,
        selected: slice.label === city,
      })),
    [diagnostic, city],
  )
  const citySlice = cityRows.find((row) => row.selected) ?? null
  const hourRows = diagnostic?.diagnostics.by_hour_of_day ?? []

  const tempCities = useTableColumns('whatif-ciudad-temp', CITY_COLUMNS_TEMP)
  const rainCities = useTableColumns('whatif-ciudad-rain', CITY_COLUMNS_RAIN)
  const tempCandidates = useTableColumns('whatif-candidatos-temp', CANDIDATE_COLUMNS_TEMP)
  const rainCandidates = useTableColumns('whatif-candidatos-rain', CANDIDATE_COLUMNS_RAIN)
  const cityTable = state.target === 'temperature' ? tempCities : rainCities
  const candidateTable = state.target === 'temperature' ? tempCandidates : rainCandidates

  const scored = candidates.filter((model) => isNum(model.metrics.skill_score))
  let verdict: ReactNode = null
  if (candidates.length === 1) {
    const only = candidates[0]
    verdict = isNum(only.metrics.skill_score) ? (
      <>
        Un único candidato en este hueco: <strong>{modelAlgorithm(only.name)}</strong>, con skill{' '}
        {formatNumber(only.metrics.skill_score, PRECISION.skill)} frente a{' '}
        {skillReferenceLabel(only.metrics.skill_reference)}.
      </>
    ) : (
      <>
        Un único candidato en este hueco (<strong>{modelAlgorithm(only.name)}</strong>), sin skill
        score guardado.
      </>
    )
  } else if (candidates.length > 1 && !scored.length) {
    verdict = 'Ningún candidato de este hueco guarda skill score; no hay un ganador que declarar.'
  } else if (candidates.length > 1 && !reference) {
    verdict =
      'Los candidatos no comparten una referencia de skill (o algún artefacto es anterior a ese ' +
      'campo), así que el skill no se puede comparar entre filas.'
  } else if (candidates.length > 1) {
    const winner = scored[0]
    const skill = winner.metrics.skill_score as number
    verdict =
      skill < 0 ? (
        <>
          Ningún candidato supera su referencia; el mejor es{' '}
          <strong>{modelAlgorithm(winner.name)}</strong> con skill{' '}
          {formatNumber(skill, PRECISION.skill)}.
        </>
      ) : (
        <>
          Gana <strong>{modelAlgorithm(winner.name)}</strong> con skill{' '}
          {formatNumber(skill, PRECISION.skill)} frente a {skillReferenceLabel(reference)}.
        </>
      )
  }

  return (
    <div className="space-y-5">
      <div className="px-4 sm:px-6">
        <div className="flex flex-wrap items-end gap-x-5 gap-y-3">
          <div className="min-w-0">
            <span className="label mb-1 block">Objetivo</span>
            <Segmented
              value={state.target}
              onChange={(value) => setState({ target: value, horizon: null })}
              options={TARGET_OPTIONS}
              label="Objetivo"
            />
          </div>

          <div className="min-w-0">
            <span className="label mb-1 block">Horizonte</span>
            {horizons.length ? (
              <Segmented
                value={horizon ?? horizons[0]}
                onChange={(value) => setState({ horizon: value })}
                options={horizons.map((hours) => ({ value: hours, label: `${hours} h` }))}
                label="Horizonte"
                className="flex-wrap"
              />
            ) : (
              <span className="text-body text-fg-3">Sin horizontes</span>
            )}
          </div>

          <div className="min-w-0">
            <label htmlFor="whatif-city" className="label mb-1 block">
              Ciudad
            </label>
            <select
              id="whatif-city"
              value={city}
              onChange={(event) => selectCity(event.target.value)}
              disabled={!cities.length}
              aria-describedby={citiesFailed ? 'whatif-city-error' : undefined}
              className="h-11 max-w-full rounded-control border border-line bg-panel px-3 text-body text-fg focus:border-accent focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent disabled:opacity-50 md:h-9 pointer-coarse:h-11"
            >
              {cities.map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
            {citiesFailed ? (
              <p id="whatif-city-error" className="mt-1 text-caption text-warning">
                No se pudieron cargar las ciudades.
              </p>
            ) : null}
          </div>

          <p className="mb-1 flex items-center gap-1.5 text-label text-fg-3 sm:ml-auto">
            <Info aria-hidden className="h-3 w-3 shrink-0" />
            Solo lectura: no se entrena ni se modifica ningún artefacto.
          </p>
        </div>
      </div>

      {registry.isLoading ? (
        <div className="px-4 sm:px-6">
          <Panel flush>
            <TableSkeleton rows={5} />
          </Panel>
        </div>
      ) : registry.isError ? (
        <div className="px-4 sm:px-6">
          <Panel>
            <ErrorState
              title="No se pudo consultar el registro"
              description={registry.error.message}
              action={<Button onClick={() => registry.refetch()}>Reintentar</Button>}
            />
          </Panel>
        </div>
      ) : !models.length ? (
        <div className="px-4 sm:px-6">
          <Panel>
            <EmptyState
              title="Sin modelos entrenados"
              description="El registro está vacío. Este explorador solo compara artefactos que el pipeline ya haya guardado."
            />
          </Panel>
        </div>
      ) : !horizons.length || horizon === null ? (
        <div className="px-4 sm:px-6">
          <Panel>
            <EmptyState
              title="Sin artefactos para este objetivo"
              description={`El registro no tiene ningún modelo de ${TARGET_LABELS[
                state.target
              ].toLowerCase()} con un horizonte válido.`}
            />
          </Panel>
        </div>
      ) : (
        <>
          <div className="px-4 sm:px-6">
            <Panel flush>
              <PanelHeader
                title="Diagnóstico guardado"
                subtitle={
                  diagnostic
                    ? `${diagnostic.name} · ${stageLabel(diagnostic.stage)}`
                    : undefined
                }
                actions={<Badge tone="neutral">Solo lectura</Badge>}
              />
              {diagnostic ? (
                <>
                  <div className="grid grid-cols-2 gap-4 border-b border-line px-4 py-4 sm:grid-cols-4">
                    <Readout
                      label="Skill"
                      value={
                        <Badge tone={skillTone(diagnostic.metrics.skill_score)}>
                          {formatNumber(diagnostic.metrics.skill_score ?? null, PRECISION.skill)}
                        </Badge>
                      }
                      hint={`vs. ${skillReferenceLabel(diagnostic.metrics.skill_reference)}`}
                    />
                    <Readout
                      label={state.target === 'rain' ? 'Brier' : 'MAE'}
                      value={formatNumber(
                        (state.target === 'rain'
                          ? diagnostic.metrics.brier
                          : diagnostic.metrics.mae) ?? null,
                        PRECISION.error,
                      )}
                      hint="Test temporal"
                    />
                    <Readout
                      label="AUC ROC"
                      value={formatNumber(diagnostic.metrics.auc_roc ?? null, PRECISION.skill)}
                      hint={
                        isNum(diagnostic.metrics.auc_roc)
                          ? undefined
                          : 'El registro no guardó AUC para este artefacto'
                      }
                    />
                    <Readout
                      label="Deriva"
                      value={<DriftBadge model={diagnostic} />}
                      hint="PSI train→test máximo"
                    />
                  </div>

                  {cityRows.length || hourRows.length ? (
                    <div className="grid gap-5 px-4 py-4 xl:grid-cols-[minmax(0,1fr)_minmax(0,1.6fr)]">
                      <section aria-labelledby="whatif-by-city" className="min-w-0">
                        <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                          <h3 id="whatif-by-city" className="label">
                            Por ciudad
                          </h3>
                          {cityRows.length ? (
                            <TableColumnsMenu
                              columns={cityTable.columns}
                              onToggle={cityTable.toggle}
                              onMove={cityTable.move}
                              onResize={cityTable.resize}
                              onReset={cityTable.reset}
                            />
                          ) : null}
                        </div>
                        {cityRows.length ? (
                          <div role="region" aria-label="Diagnóstico por ciudad" tabIndex={0} className="overflow-x-auto">
                            <table
                              className="w-full table-fixed border-collapse text-body"
                              aria-label="Diagnóstico por ciudad"
                            >
                              <colgroup>
                                {cityTable.visible.map((column) => (
                                  <col key={column.id} style={{ width: column.width }} />
                                ))}
                              </colgroup>
                              <thead>
                                <tr className="border-b border-line">
                                  {cityTable.visible.map((column) => (
                                    <th
                                      key={column.id}
                                      title={column.hint}
                                      className={cn(
                                        'label px-2 py-2 font-normal sm:px-3',
                                        column.align === 'right' ? 'text-right' : 'text-left',
                                      )}
                                    >
                                      {column.label}
                                    </th>
                                  ))}
                                </tr>
                              </thead>
                              <tbody>
                                {cityRows.map((row) => (
                                  <tr
                                    key={row.label}
                                    className={cn(
                                      'border-b border-line/60 last:border-0',
                                      row.selected && 'bg-panel-2',
                                    )}
                                  >
                                    {cityTable.visible.map((column) => (
                                      <td
                                        key={column.id}
                                        className={cn(
                                          'px-2 py-2 text-fg-2 sm:px-3',
                                          column.align === 'right' ? 'text-right' : 'text-left',
                                          NUMERIC_CITY_COLUMNS[column.id] && 'nums',
                                        )}
                                      >
                                        {column.id === 'city' ? (
                                          <span className="flex min-w-0 items-baseline gap-1">
                                            <span
                                              className={cn(
                                                'min-w-0 break-words',
                                                row.selected
                                                  ? 'font-medium text-fg'
                                                  : 'text-fg-2',
                                              )}
                                              title={row.label}
                                            >
                                              {row.label}
                                            </span>
                                            {row.selected ? (
                                              <span className="shrink-0 font-normal text-accent">
                                                selección
                                              </span>
                                            ) : null}
                                          </span>
                                        ) : column.id === 'n' ? (
                                          formatInteger(row.n)
                                        ) : column.id === 'mae' ? (
                                          formatNumber(row.mae, PRECISION.error)
                                        ) : column.id === 'rmse' ? (
                                          formatNumber(row.rmse, PRECISION.error)
                                        ) : column.id === 'bias' ? (
                                          formatNumber(row.bias, PRECISION.error)
                                        ) : column.id === 'brier' ? (
                                          formatNumber(row.brier, PRECISION.error)
                                        ) : null}
                                      </td>
                                    ))}
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        ) : (
                          <p className="text-body text-fg-3">
                            Este artefacto no guarda diagnóstico por ciudad.
                          </p>
                        )}
                        {cityRows.length && !citySlice ? (
                          <p className="mt-2 text-label text-fg-3">
                            {city} no aparece en este corte; la tabla lista las ciudades que el
                            artefacto sí evaluó.
                          </p>
                        ) : null}
                      </section>

                      <section aria-labelledby="whatif-by-hour" className="min-w-0">
                        <h3 id="whatif-by-hour" className="label mb-2">
                          Por hora local
                        </h3>
                        {hourRows.length ? (
                          <ul className="grid grid-cols-4 gap-1 sm:grid-cols-6 xl:grid-cols-8">
                            {hourRows.map((slice) => {
                              const value =
                                state.target === 'rain' ? slice.brier : slice.mae
                              return (
                                <li
                                  key={slice.label}
                                  className="rounded-control border border-line px-1.5 py-1"
                                >
                                  <div className="nums text-label text-fg-3">
                                    {hourLabel(slice.label)}
                                  </div>
                                  <div
                                    className={cn(
                                      'nums text-body',
                                      slice.n > 0 ? 'text-fg-2' : 'text-fg-3',
                                    )}
                                  >
                                    {slice.n > 0
                                      ? formatNumber(value ?? null, PRECISION.error)
                                      : '—'}
                                  </div>
                                  <div className="nums text-label text-fg-3">n {slice.n}</div>
                                </li>
                              )
                            })}
                          </ul>
                        ) : (
                          <p className="text-body text-fg-3">
                            Este artefacto no guarda diagnóstico por hora.
                          </p>
                        )}
                      </section>
                    </div>
                  ) : (
                    <p className="px-4 py-4 text-body text-fg-3">
                      Este artefacto es anterior a los cortes por ciudad y hora; el pipeline no
                      guardó diagnósticos para él.
                    </p>
                  )}
                </>
              ) : (
                <EmptyState title="Sin diagnóstico que mostrar" />
              )}
            </Panel>
          </div>

          <div className="px-4 sm:px-6">
            <Panel flush>
              <PanelHeader
                title="Qué pasaría si cambia el algoritmo"
                subtitle="Métricas guardadas del mismo objetivo y horizonte. Nada se entrena ni se escribe: ningún artefacto cambia."
                actions={
                  <div className="flex flex-wrap items-center gap-2">
                    <TableColumnsMenu
                      columns={candidateTable.columns}
                      onToggle={candidateTable.toggle}
                      onMove={candidateTable.move}
                      onResize={candidateTable.resize}
                      onReset={candidateTable.reset}
                    />
                    <span className="nums text-label text-fg-3">
                      {candidates.length === 1
                        ? '1 candidato'
                        : `${candidates.length} candidatos`}
                    </span>
                  </div>
                }
              />
              {verdict ? (
                <p
                  aria-live="polite"
                  className="flex items-start gap-2 border-b border-line px-4 py-3 text-body leading-relaxed text-fg-2"
                >
                  <Info aria-hidden className="mt-0.5 h-3 w-3 shrink-0 text-accent" />
                  <span>{verdict}</span>
                </p>
              ) : null}
              {candidates.length ? (
                <div role="region" aria-label="Candidatos del hueco" tabIndex={0} className="overflow-x-auto">
                  <table
                    className="w-full table-fixed border-collapse text-body"
                    aria-label="Candidatos del hueco"
                  >
                    <colgroup>
                      {candidateTable.visible.map((column) => (
                        <col key={column.id} style={{ width: column.width }} />
                      ))}
                    </colgroup>
                    <thead>
                      <tr className="border-b border-line">
                        {candidateTable.visible.map((column) => (
                          <th
                            key={column.id}
                            title={column.hint}
                            className={cn(
                              'label px-2 py-2 font-normal sm:px-3',
                              column.align === 'right' ? 'text-right' : 'text-left',
                            )}
                          >
                            {column.label}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {candidates.map((model) => (
                        <tr
                          key={model.name}
                          className="border-b border-line/60 last:border-0"
                        >
                          {candidateTable.visible.map((column) => (
                            <td
                              key={column.id}
                              className={cn(
                                'px-2 py-2.5 text-fg-2 sm:px-3',
                                column.align === 'right' ? 'text-right' : 'text-left',
                                NUMERIC_CANDIDATE_COLUMNS[column.id] && 'nums',
                              )}
                            >
                              {candidateCell(
                                column.id,
                                model,
                                !candidateTable.wide && !candidateTable.isVisible('stage'),
                              )}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <EmptyState title="Sin candidatos en este hueco" />
              )}
              <p className="border-t border-line px-4 py-3 text-label leading-relaxed text-fg-3">
                Cada fila muestra el skill frente a su propia referencia. Un guion significa que el
                registro no guardó esa métrica para el artefacto.
              </p>
            </Panel>
          </div>
        </>
      )}
    </div>
  )
}
