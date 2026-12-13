import { Boxes, ChevronDown, ChevronRight } from 'lucide-react'
import { useMemo, useState, type ReactNode } from 'react'

import { Badge } from '@/components/ui/Badge'
import { Button } from '@/components/ui/Button'
import { EmptyState, ErrorState, TableSkeleton } from '@/components/ui/Feedback'
import { Panel, PanelHeader } from '@/components/ui/Panel'
import { useModels } from '@/features/system/queries'
import { driftLabel, driftTone, maxDriftPsi } from '@/lib/models'
import {
  formatDateTime,
  formatNumber,
  formatPercent,
  formatSigned,
  isNum,
  PRECISION,
} from '@/lib/format'
import type { ModelDiagnostics } from '@/api/schemas'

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
function DriftBadge({ diagnostics }: { diagnostics: ModelDiagnostics }) {
  const psi = maxDriftPsi(diagnostics)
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
  const ordered = useMemo(() => sortModels(models.data?.models ?? []), [models.data?.models])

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
                <span className="nums text-[10px] text-fg-3">{models.data.count} artefactos</span>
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
              <table className="w-full border-collapse text-xs">
                <thead>
                  <tr className="border-b border-line">
                    <th className="w-8 px-2 py-2" aria-label="Detalle" />
                    <th className="label px-2 py-2 text-left font-normal sm:px-4">Modelo</th>
                    <th className="label hidden px-4 py-2 text-left font-normal sm:table-cell">Objetivo</th>
                    <th className="label hidden px-4 py-2 text-right font-normal sm:table-cell">Horizonte</th>
                    <th className="label hidden px-4 py-2 text-right font-normal sm:table-cell">RMSE</th>
                    <th className="label hidden px-4 py-2 text-right font-normal sm:table-cell">MAE</th>
                    <th className="label hidden px-4 py-2 text-right font-normal sm:table-cell">R²</th>
                    <th
                      className="label px-2 py-2 text-right font-normal sm:px-4"
                      title="1 − error del modelo / error de referencia: persistencia en temperatura y humedad, climatología (Brier) en lluvia"
                    >
                      Skill
                    </th>
                    <th
                      className="label hidden px-4 py-2 text-right font-normal sm:table-cell"
                      title={
                        'Fracción de residuos de test dentro del intervalo; n80 es el nivel nominal ' +
                        'del intervalo (80 %)'
                      }
                    >
                      Cobertura
                    </th>
                    <th
                      className="label hidden px-4 py-2 text-left font-normal sm:table-cell"
                      title="PSI de deriva train→test por feature (máximo); <0,1 estable, ≤0,25 aviso, >0,25 deriva"
                    >
                      Deriva
                    </th>
                    <th className="label hidden px-4 py-2 text-left font-normal sm:table-cell">Entrenado</th>
                    <th className="label px-2 py-2 text-left font-normal sm:px-4">Estado</th>
                  </tr>
                </thead>
                <tbody>
                  {ordered.map((model) => {
                    const key = `${model.name}-${model.version}`
                    const open = expanded === key
                    const { metrics } = model
                    return (
                      <FragmentRow
                        key={key}
                        open={open}
                        onToggle={() => setExpanded(open ? null : key)}
                        summary={
                          <>
                            <td className="px-4 py-2.5">
                              <div
                                className="max-w-[7rem] truncate font-medium text-fg sm:hidden"
                                title={model.name}
                              >
                                {modelAlgorithm(model.name)}
                              </div>
                              <div
                                className="hidden font-medium text-fg sm:block"
                                title={model.name}
                              >
                                {model.name}
                              </div>
                              <div className="nums text-[10px] text-fg-3">{model.version}</div>
                              {/* On a phone the horizon/target columns are hidden; keep the
                                  fact under the name instead of losing it. */}
                              <div className="text-[10px] text-fg-3 sm:hidden">
                                {model.target} · +{model.horizon_hours} h
                              </div>
                            </td>
                            <td className="hidden px-4 py-2.5 text-fg-2 sm:table-cell">{model.target}</td>
                            <td className="nums hidden px-4 py-2.5 text-right text-fg-2 sm:table-cell">
                              +{model.horizon_hours} h
                            </td>
                            <td className="nums hidden px-4 py-2.5 text-right text-fg-2 sm:table-cell">
                              {formatNumber(metrics.rmse ?? null, PRECISION.error)}
                            </td>
                            <td className="nums hidden px-4 py-2.5 text-right text-fg-2 sm:table-cell">
                              {formatNumber(metrics.mae ?? null, PRECISION.error)}
                            </td>
                            <td className="nums hidden px-4 py-2.5 text-right text-fg-2 sm:table-cell">
                              {formatNumber(metrics.r2 ?? null, PRECISION.skill)}
                            </td>
                            <td className="px-2 py-2.5 text-right sm:px-4">
                              <Badge tone={skillTone(metrics.skill_score)}>
                                {formatNumber(metrics.skill_score ?? null, PRECISION.skill)}
                              </Badge>
                            </td>
                            <td className="nums hidden px-4 py-2.5 text-right text-fg-2 sm:table-cell">
                              {formatPercent(
                                isNum(metrics.coverage) ? metrics.coverage * 100 : null,
                                PRECISION.percent,
                              )}
                              {isNum(model.interval?.level) ? (
                                <span className="ml-1 text-[10px] text-fg-3">
                                  {`n${formatPercent(
                                    (model.interval?.level ?? 0) * 100,
                                    PRECISION.percent,
                                  )}`}
                                </span>
                              ) : null}
                            </td>
                            <td className="hidden px-4 py-2.5 sm:table-cell">
                              <DriftBadge diagnostics={model.diagnostics} />
                            </td>
                            <td className="nums hidden px-4 py-2.5 text-fg-3 sm:table-cell">
                              {formatDateTime(model.created_at)}
                            </td>
                            <td className="px-2 py-2.5 sm:px-4">
                              <Badge tone={model.stage === 'production' ? 'ok' : 'neutral'}>
                                {stageLabel(model.stage)}
                              </Badge>
                            </td>
                          </>
                        }
                        detail={
                          <DetailGrid
                            split={model.split}
                            interval={model.interval}
                            commit={model.commit}
                            rows={[
                              [
                                'RMSE persistencia',
                                formatNumber(metrics.persistence_rmse ?? null, PRECISION.error),
                              ],
                              [
                                'RMSE climatología',
                                formatNumber(metrics.climatology_rmse ?? null, PRECISION.error),
                              ],
                              ['Brier', formatNumber(metrics.brier ?? null, PRECISION.error)],
                              [
                                'Brier persistencia',
                                formatNumber(metrics.persistence_brier ?? null, PRECISION.error),
                              ],
                              [
                                'Prevalencia lluvia',
                                formatPercent(
                                  isNum(metrics.prevalence) ? metrics.prevalence * 100 : null,
                                  PRECISION.probability,
                                ),
                              ],
                              ['AUC ROC', formatNumber(metrics.auc_roc ?? null, PRECISION.skill)],
                              ['AUC PR', formatNumber(metrics.auc_pr ?? null, PRECISION.skill)],
                            ]}
                          />
                        }
                      />
                    )
                  })}
                </tbody>
              </table>
            </div>
          )}
        </Panel>
      </div>
    </div>
  )
}

/** One model row plus its optional honest-metrics detail row. */
function FragmentRow({
  open,
  onToggle,
  summary,
  detail,
}: {
  open: boolean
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
            {open ? <ChevronDown className="h-3.5 w-3.5 md:h-3 md:w-3" /> : <ChevronRight className="h-3.5 w-3.5 md:h-3 md:w-3" />}
          </button>
        </td>
        {summary}
      </tr>
      {open ? (
        <tr className="border-b border-line/60 bg-panel-2/40 last:border-0">
          <td />
          <td colSpan={11} className="px-4 py-3">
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
