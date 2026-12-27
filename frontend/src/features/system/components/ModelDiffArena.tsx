import {
  AlertTriangle,
  ArrowLeftRight,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Copy,
  GitCompareArrows,
  PictureInPicture2,
  Pin,
  ShieldAlert,
  XCircle,
} from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { FloatingWindow } from '@/components/spatial'
import { Badge } from '@/components/ui/Badge'
import { Button } from '@/components/ui/Button'
import { Panel, PanelHeader } from '@/components/ui/Panel'
import { buildChampionMatrix, shortAlgorithm } from '@/features/system/components/ChampionMatrix'
import {
  ML_GLOSSARY,
  modelKey,
  TARGET_LABELS,
  targetOf,
} from '@/features/system/lib/model-utils'
import {
  buildPromoteCliCommand,
  diffFeatureImportances,
  diffHyperparams,
  evaluatePromotionGates,
  type FeatureRankShiftRow,
  type PromotionVerdict,
} from '@/features/system/lib/promotion-gates'
import type { ShadowPair, SystemModel } from '@/features/system/queries'
import { cn } from '@/lib/cn'
import {
  clamp,
  EMPTY,
  formatDate,
  formatInteger,
  formatNumber,
  formatPercent,
  formatSigned,
  isNum,
  PRECISION,
} from '@/lib/format'
import { modelDriftPsi } from '@/lib/models'

interface MetricDeltaSpec {
  id: string
  label: string
  caption: string
  valueA: number | null
  valueB: number | null
  unit?: string
  digits: number
  isPercent?: boolean
  direction: 'lower' | 'higher' | 'target'
  targetValue?: number
}

function verdictTone(verdict: PromotionVerdict): 'ok' | 'warn' | 'bad' {
  if (verdict === 'APROBADO') return 'ok'
  if (verdict === 'EN ESPERA') return 'warn'
  return 'bad'
}

function deltaTone(spec: MetricDeltaSpec): 'ok' | 'warn' | 'bad' | 'neutral' {
  if (!isNum(spec.valueA) || !isNum(spec.valueB)) return 'neutral'
  if (spec.direction === 'target') {
    const target = spec.targetValue ?? 0.8
    const distA = Math.abs(spec.valueA - target)
    const distB = Math.abs(spec.valueB - target)
    if (Math.abs(distA - distB) < 0.005) return 'neutral'
    return distB < distA ? 'ok' : 'bad'
  }
  const diff = spec.valueB - spec.valueA
  if (Math.abs(diff) < 1e-4) return 'neutral'
  const improved = spec.direction === 'lower' ? diff < 0 : diff > 0
  if (improved) return 'ok'
  const rel = spec.valueA !== 0 ? Math.abs(diff / spec.valueA) : 1
  return rel <= 0.01 ? 'warn' : 'bad'
}

function formatMetricValue(
  value: number | null,
  digits: number,
  unit?: string,
  isPercent?: boolean,
): string {
  if (!isNum(value)) return EMPTY
  if (isPercent) return formatPercent(value * 100, digits)
  const formatted = formatNumber(value, digits)
  return unit ? `${formatted} ${unit}` : formatted
}

function formatMetricDelta(spec: MetricDeltaSpec): string {
  if (!isNum(spec.valueA) || !isNum(spec.valueB)) return EMPTY
  const diff = spec.valueB - spec.valueA
  if (spec.isPercent) {
    return `${formatSigned(diff * 100, PRECISION.probability)} pp`
  }
  const signed = formatSigned(diff, spec.digits)
  return spec.unit ? `${signed} ${spec.unit}` : signed
}

function formatOptionLabel(model: SystemModel): string {
  const target = targetOf(model)
  const targetText = target ? TARGET_LABELS[target] : model.target || 'Modelo'
  const stageText =
    model.stage === 'production'
      ? 'Prod'
      : model.stage === 'staging'
        ? 'Staging'
        : model.stage === 'superseded'
          ? 'Hist'
          : model.stage
  return `${targetText} +${model.horizon_hours}h · ${shortAlgorithm(model.name, model.model_type)} (${stageText})`
}

function buildDeltaSpecs(modelA: SystemModel, modelB: SystemModel): MetricDeltaSpec[] {
  const target = targetOf(modelB) ?? targetOf(modelA)
  const psiA = modelDriftPsi(modelA)
  const psiB = modelDriftPsi(modelB)

  if (target === 'rain') {
    return [
      {
        id: 'brier',
        label: 'Δ Brier',
        caption: ML_GLOSSARY.brier,
        valueA: modelA.metrics.brier ?? null,
        valueB: modelB.metrics.brier ?? null,
        digits: PRECISION.error,
        direction: 'lower',
      },
      {
        id: 'skill',
        label: 'Δ Habilidad',
        caption: ML_GLOSSARY.skillRain,
        valueA: modelA.metrics.skill_score ?? null,
        valueB: modelB.metrics.skill_score ?? null,
        digits: PRECISION.skill,
        direction: 'higher',
      },
      {
        id: 'auc_roc',
        label: 'Δ AUC ROC',
        caption: ML_GLOSSARY.aucRoc,
        valueA: modelA.metrics.auc_roc ?? null,
        valueB: modelB.metrics.auc_roc ?? null,
        digits: PRECISION.skill,
        direction: 'higher',
      },
      {
        id: 'ece',
        label: 'Δ ECE',
        caption: ML_GLOSSARY.ece,
        valueA: modelA.metrics.ece ?? modelA.calibration?.ece ?? null,
        valueB: modelB.metrics.ece ?? modelB.calibration?.ece ?? null,
        digits: PRECISION.error,
        direction: 'lower',
      },
      {
        id: 'psi',
        label: 'Δ PSI máx.',
        caption: ML_GLOSSARY.psi,
        valueA: psiA,
        valueB: psiB,
        digits: PRECISION.skill,
        direction: 'lower',
      },
    ]
  }

  const covA =
    modelA.interval?.test_coverage ??
    modelA.calibration?.test_coverage ??
    modelA.calibration?.coverage ??
    modelA.metrics.coverage ??
    null
  const covB =
    modelB.interval?.test_coverage ??
    modelB.calibration?.test_coverage ??
    modelB.calibration?.coverage ??
    modelB.metrics.coverage ??
    null
  const level = modelB.interval?.level ?? modelA.interval?.level ?? 0.8

  return [
    {
      id: 'rmse',
      label: 'Δ Error (RMSE)',
      caption: ML_GLOSSARY.rmse,
      valueA: modelA.metrics.rmse ?? null,
      valueB: modelB.metrics.rmse ?? null,
      unit: '°C',
      digits: PRECISION.error,
      direction: 'lower',
    },
    {
      id: 'mae',
      label: 'Δ Error medio (MAE)',
      caption: ML_GLOSSARY.mae,
      valueA: modelA.metrics.mae ?? null,
      valueB: modelB.metrics.mae ?? null,
      unit: '°C',
      digits: PRECISION.error,
      direction: 'lower',
    },
    {
      id: 'skill',
      label: 'Δ Habilidad',
      caption: ML_GLOSSARY.skillTemp,
      valueA: modelA.metrics.skill_score ?? null,
      valueB: modelB.metrics.skill_score ?? null,
      digits: PRECISION.skill,
      direction: 'higher',
    },
    {
      id: 'coverage',
      label: 'Δ Cobertura 80 %',
      caption: ML_GLOSSARY.cqr,
      valueA: covA,
      valueB: covB,
      digits: PRECISION.probability,
      isPercent: true,
      direction: 'target',
      targetValue: level,
    },
    {
      id: 'psi',
      label: 'Δ PSI máx.',
      caption: ML_GLOSSARY.psi,
      valueA: psiA,
      valueB: psiB,
      digits: PRECISION.skill,
      direction: 'lower',
    },
  ]
}

function formatRankTooltip(row: FeatureRankShiftRow): string {
  if (row.rankA === null && row.rankB !== null) {
    return `${row.feature} · Nueva en B (puesto #${row.rankB})`
  }
  if (row.rankA !== null && row.rankB === null) {
    return `${row.feature} · Sin peso en B (puesto #${row.rankA} en A)`
  }
  if (row.rankA !== null && row.rankB !== null) {
    return row.rankA === row.rankB
      ? `${row.feature} · Mismo puesto (#${row.rankB} en A y B)`
      : `${row.feature} · Puesto #${row.rankA} en A → #${row.rankB} en B`
  }
  return row.feature
}

/** Pick the highest-priority Champion vs Staging pair, or first two comparable models. */
export function resolveDefaultPair(models: readonly SystemModel[]): [string, string] | null {
  if (models.length < 2) return null
  const slots = buildChampionMatrix(models)
  const stagingSlot = slots.find((slot) => slot.champion && slot.challenger)
  if (stagingSlot?.champion && stagingSlot.challenger) {
    return [modelKey(stagingSlot.champion), modelKey(stagingSlot.challenger)]
  }
  const sameTarget = models.find(
    (other, index) => index > 0 && targetOf(other) === targetOf(models[0]),
  )
  return [modelKey(models[0]), modelKey(sameTarget ?? models[1])]
}

export interface ModelDiffArenaProps {
  models: readonly SystemModel[]
  shadowPairs: readonly ShadowPair[]
  open: boolean
  onOpenChange: (open: boolean) => void
  modelAKey: string | null
  modelBKey: string | null
  onChangePair: (aKey: string, bKey: string) => void
  detached: boolean
  onDetachedChange: (detached: boolean) => void
}

/**
 * Interactive Champion-vs-Challenger Diff Arena:
 * - Side-by-side metric delta pills with plain-Spanish micro-captions
 * - Git-diff hyperparameter comparison & lineage metadata
 * - Feature-importance weight-delta comparison micro-bars
 * - Exact 6-Gate Promotion Checklist mirroring `scripts/promote_model.py`
 * - Detachable into a macOS-style draggable `FloatingWindow`
 */
export function ModelDiffArena({
  models,
  shadowPairs,
  open,
  onOpenChange,
  modelAKey,
  modelBKey,
  onChangePair,
  detached,
  onDetachedChange,
}: ModelDiffArenaProps) {
  const [onlyDiffs, setOnlyDiffs] = useState(true)
  const [copiedCli, setCopiedCli] = useState(false)
  const copyTimer = useRef<number | null>(null)

  useEffect(() => {
    return () => {
      if (copyTimer.current !== null) window.clearTimeout(copyTimer.current)
    }
  }, [])

  const byKey = useMemo(() => {
    const map = new Map<string, SystemModel>()
    for (const model of models) map.set(modelKey(model), model)
    return map
  }, [models])

  const defaultPair = useMemo(() => resolveDefaultPair(models), [models])
  const resolvedAKey =
    (modelAKey && byKey.has(modelAKey) ? modelAKey : defaultPair?.[0]) ?? null
  const resolvedBKey =
    (modelBKey && byKey.has(modelBKey) ? modelBKey : defaultPair?.[1]) ?? null

  const modelA = resolvedAKey ? (byKey.get(resolvedAKey) ?? null) : null
  const modelB = resolvedBKey ? (byKey.get(resolvedBKey) ?? null) : null

  const stagingPresets = useMemo(() => {
    return buildChampionMatrix(models)
      .filter((slot) => slot.champion !== null && slot.challenger !== null)
      .map((slot) => {
        const evaluation = evaluatePromotionGates(slot.challenger!, slot.champion!)
        return {
          id: `${slot.target}-${slot.horizon}`,
          label: `${TARGET_LABELS[slot.target]} +${slot.horizon} h`,
          verdict: evaluation.verdict,
          aKey: modelKey(slot.champion!),
          bKey: modelKey(slot.challenger!),
        }
      })
  }, [models])

  const matchingShadow = useMemo(() => {
    if (!modelB) return null
    const target = targetOf(modelB)
    if (!target) return null
    return (
      shadowPairs.find(
        (pair) =>
          pair.target === target &&
          pair.horizon_hours === modelB.horizon_hours &&
          (!pair.shadow_model_version || pair.shadow_model_version === modelB.version),
      ) ??
      shadowPairs.find(
        (pair) => pair.target === target && pair.horizon_hours === modelB.horizon_hours,
      ) ??
      null
    )
  }, [modelB, shadowPairs])

  const evaluation = useMemo(
    () => (modelB ? evaluatePromotionGates(modelB, modelA, matchingShadow) : null),
    [modelA, modelB, matchingShadow],
  )

  const targetsMatch = Boolean(modelA && modelB && targetOf(modelA) === targetOf(modelB))
  const deltaSpecs = useMemo(
    () => (modelA && modelB && targetsMatch ? buildDeltaSpecs(modelA, modelB) : []),
    [modelA, modelB, targetsMatch],
  )
  const hyperparamRows = useMemo(
    () => (modelA && modelB ? diffHyperparams(modelA, modelB) : []),
    [modelA, modelB],
  )
  const changedParamCount = useMemo(
    () => hyperparamRows.filter((row) => row.kind !== 'unchanged').length,
    [hyperparamRows],
  )
  const visibleParamRows = useMemo(
    () => (onlyDiffs ? hyperparamRows.filter((row) => row.kind !== 'unchanged') : hyperparamRows),
    [hyperparamRows, onlyDiffs],
  )
  const importanceRows = useMemo(() => {
    if (!modelA || !modelB) return []
    return diffFeatureImportances(modelA, modelB, 8).sort((a, b) => {
      const rankBLeft = a.rankB ?? Number.MAX_SAFE_INTEGER
      const rankBRight = b.rankB ?? Number.MAX_SAFE_INTEGER
      if (rankBLeft !== rankBRight) return rankBLeft - rankBRight
      const rankALeft = a.rankA ?? Number.MAX_SAFE_INTEGER
      const rankARight = b.rankA ?? Number.MAX_SAFE_INTEGER
      return rankALeft - rankARight
    })
  }, [modelA, modelB])
  const maxImportance = useMemo(
    () =>
      importanceRows.reduce(
        (max, row) => Math.max(max, Math.abs(row.importanceA), Math.abs(row.importanceB)),
        0,
      ),
    [importanceRows],
  )

  const cliCommand = useMemo(
    () => (modelB ? buildPromoteCliCommand(modelB, evaluation?.verdict) : ''),
    [modelB, evaluation?.verdict],
  )

  const handleCopyCli = useCallback(async () => {
    if (!cliCommand) return
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(cliCommand)
      }
      setCopiedCli(true)
      if (copyTimer.current !== null) window.clearTimeout(copyTimer.current)
      copyTimer.current = window.setTimeout(() => setCopiedCli(false), 2000)
    } catch {
      /* Clipboard permission denied in sandboxed context; keep command visible. */
    }
  }, [cliCommand])

  if (!modelA || !modelB || !evaluation) return null

  const arenaBody = (
    <div className="divide-y divide-line">
      {/* Pair selectors + quick staging presets */}
      <div className="space-y-2.5 bg-panel-2/30 px-3.5 py-2.5">
        <div className="flex flex-wrap items-end gap-2">
          <div className="min-w-0 flex-1 basis-52">
            <label htmlFor="arena-model-a" className="label mb-1 block">
              Modelo A (referencia)
            </label>
            <select
              id="arena-model-a"
              value={resolvedAKey ?? ''}
              onChange={(event) => onChangePair(event.target.value, resolvedBKey ?? '')}
              className="h-9 w-full rounded-control border border-line bg-panel px-2.5 text-label text-fg focus:border-accent focus:outline-none pointer-coarse:h-11"
            >
              {models.map((item) => {
                const key = modelKey(item)
                return (
                  <option key={key} value={key}>
                    {formatOptionLabel(item)}
                  </option>
                )
              })}
            </select>
          </div>

          <Button
            size="sm"
            variant="outline"
            aria-label="Intercambiar modelos A y B"
            onClick={() => onChangePair(resolvedBKey ?? '', resolvedAKey ?? '')}
            className="mb-0.5 shrink-0"
          >
            <ArrowLeftRight aria-hidden="true" className="h-3.5 w-3.5" />
          </Button>

          <div className="min-w-0 flex-1 basis-52">
            <label htmlFor="arena-model-b" className="label mb-1 block">
              Modelo B (candidato)
            </label>
            <select
              id="arena-model-b"
              value={resolvedBKey ?? ''}
              onChange={(event) => onChangePair(resolvedAKey ?? '', event.target.value)}
              className="h-9 w-full rounded-control border border-line bg-panel px-2.5 text-label text-fg focus:border-accent focus:outline-none pointer-coarse:h-11"
            >
              {models.map((item) => {
                const key = modelKey(item)
                return (
                  <option key={key} value={key}>
                    {formatOptionLabel(item)}
                  </option>
                )
              })}
            </select>
          </div>
        </div>

        {stagingPresets.length > 0 ? (
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-caption text-fg-3">Candidatos activos:</span>
            {stagingPresets.map((preset) => {
              const active = preset.aKey === resolvedAKey && preset.bKey === resolvedBKey
              return (
                <button
                  key={preset.id}
                  type="button"
                  aria-pressed={active}
                  onClick={() => onChangePair(preset.aKey, preset.bKey)}
                  className={cn(
                    'inline-flex min-h-9 items-center gap-1.5 rounded-control border px-2 py-1 text-caption transition-colors sm:min-h-0 sm:py-0.5 pointer-coarse:min-h-9',
                    active
                      ? 'border-accent bg-accent-soft font-semibold text-accent'
                      : 'border-line bg-panel text-fg-2 hover:border-line-strong hover:text-fg',
                  )}
                >
                  <span>{preset.label}</span>
                  <span
                    className={cn(
                      'font-semibold',
                      preset.verdict === 'APROBADO'
                        ? 'text-ok'
                        : preset.verdict === 'EN ESPERA'
                          ? 'text-warn'
                          : 'text-bad',
                    )}
                  >
                    {preset.verdict}
                  </span>
                </button>
              )
            })}
          </div>
        ) : null}
      </div>

      {/* Section 1: Signed Metric Delta Strip */}
      <div className="px-3.5 py-3">
        {!targetsMatch ? (
          <p className="rounded-control border border-warn/40 bg-panel-2/40 px-3 py-2 text-label text-fg-2">
            Objetivos distintos (Temperatura frente a Lluvia). Elige dos modelos del mismo objetivo.
          </p>
        ) : (
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-5">
            {deltaSpecs.map((spec) => {
              const tone = deltaTone(spec)
              return (
                <div
                  key={spec.id}
                  title={spec.caption}
                  className="min-w-0 rounded-control border border-line bg-panel-2/30 px-2.5 py-2"
                >
                  <div className="flex flex-wrap items-center justify-between gap-1">
                    <span className="min-w-0 truncate text-caption font-semibold text-fg-2">
                      {spec.label}
                    </span>
                    <Badge dense tone={tone} className="shrink-0 whitespace-nowrap">
                      {formatMetricDelta(spec)}
                    </Badge>
                  </div>
                  <div className="nums mt-1 truncate text-label font-medium text-fg">
                    <span className="text-fg-3">
                      {formatMetricValue(spec.valueA, spec.digits, spec.unit, spec.isPercent)}
                    </span>
                    <span className="mx-1 text-fg-3">→</span>
                    <span>
                      {formatMetricValue(spec.valueB, spec.digits, spec.unit, spec.isPercent)}
                    </span>
                  </div>
                </div>
              )
            })}
          </div>
        )}
      </div>

      {/* Section 2: Split 2-column Hyperparameter Diff + Feature Rank Shifts */}
      <div className="grid gap-4 px-3.5 py-3 lg:grid-cols-2">
        <section aria-label="Diferencias de hiperparámetros" className="min-w-0 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="label text-fg">Hiperparámetros</h3>
              <p className="nums text-caption text-fg-3">
                {changedParamCount}/{hyperparamRows.length} distintos
              </p>
            </div>
            {hyperparamRows.length > 0 ? (
              <button
                type="button"
                aria-pressed={onlyDiffs}
                onClick={() => setOnlyDiffs((prev) => !prev)}
                className={cn(
                  'min-h-9 rounded-control border px-2 py-1 text-caption font-medium transition-colors sm:min-h-0 sm:py-0.5 pointer-coarse:min-h-9',
                  onlyDiffs
                    ? 'border-accent/40 bg-accent-soft text-accent'
                    : 'border-line bg-panel text-fg-2 hover:border-line-strong',
                )}
              >
                Solo diferencias
              </button>
            ) : null}
          </div>

          {visibleParamRows.length > 0 ? (
            <div className="max-sm:overflow-x-auto rounded-control border border-line">
              <table className="w-full table-fixed border-collapse font-mono text-caption">
                <colgroup>
                  <col style={{ width: '50%' }} />
                  <col style={{ width: '25%' }} />
                  <col style={{ width: '25%' }} />
                </colgroup>
                <thead>
                  <tr className="border-b border-line bg-panel-2/40 text-fg-3">
                    <th scope="col" className="truncate px-2 py-1.5 text-left font-medium">
                      Parámetro
                    </th>
                    <th scope="col" className="truncate px-2 py-1.5 text-right font-medium">
                      Modelo A
                    </th>
                    <th scope="col" className="truncate px-2 py-1.5 text-right font-medium">
                      Modelo B
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {visibleParamRows.map((row) => (
                    <tr
                      key={row.key}
                      className={cn(
                        'border-b border-line/50 last:border-0',
                        row.kind === 'added' && 'bg-ok/10',
                        row.kind === 'removed' && 'bg-bad/10',
                        row.kind === 'changed' && 'bg-warn/10',
                      )}
                    >
                      <td className="truncate px-2 py-1 text-fg" title={row.key}>
                        <span
                          className={cn(
                            'mr-1.5 inline-block w-3 font-semibold',
                            row.kind === 'added' && 'text-ok',
                            row.kind === 'removed' && 'text-bad',
                            row.kind === 'changed' && 'text-warn',
                            row.kind === 'unchanged' && 'text-fg-3',
                          )}
                        >
                          {row.kind === 'added'
                            ? '+'
                            : row.kind === 'removed'
                              ? '−'
                              : row.kind === 'changed'
                                ? '~'
                                : '='}
                        </span>
                        {row.key}
                      </td>
                      <td className="nums truncate px-2 py-1 text-right text-fg-3" title={row.valueA}>
                        {row.valueA}
                      </td>
                      <td
                        className="nums truncate px-2 py-1 text-right font-medium text-fg"
                        title={row.valueB}
                      >
                        {row.valueB}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="rounded-control border border-line bg-panel-2/30 px-2.5 py-2 text-caption text-fg-3">
              {hyperparamRows.length === 0
                ? 'Sin hiperparámetros registrados.'
                : 'Mismos hiperparámetros.'}
            </p>
          )}

          {/* Compact Lineage Diff */}
          <dl className="grid grid-cols-2 gap-x-4 gap-y-1 rounded-control border border-line bg-panel-2/25 px-2.5 py-2 text-caption">
            <div className="flex min-w-0 justify-between gap-2">
              <dt className="shrink-0 text-fg-3">Algoritmo</dt>
              <dd
                className="nums min-w-0 truncate font-medium text-fg"
                title={`${shortAlgorithm(modelA.name, modelA.model_type)} → ${shortAlgorithm(modelB.name, modelB.model_type)}`}
              >
                {shortAlgorithm(modelA.name, modelA.model_type)} →{' '}
                {shortAlgorithm(modelB.name, modelB.model_type)}
              </dd>
            </div>
            <div className="flex min-w-0 justify-between gap-2">
              <dt className="shrink-0 text-fg-3">Muestras test</dt>
              <dd className="nums min-w-0 truncate text-fg-2">
                {isNum(modelA.metrics.n_test) ? formatInteger(modelA.metrics.n_test) : EMPTY} →{' '}
                {isNum(modelB.metrics.n_test) ? formatInteger(modelB.metrics.n_test) : EMPTY}
              </dd>
            </div>
            <div className="flex min-w-0 justify-between gap-2">
              <dt className="shrink-0 text-fg-3">Entrenado</dt>
              <dd className="nums min-w-0 truncate text-fg-2">
                {formatDate(modelA.created_at)} → {formatDate(modelB.created_at)}
              </dd>
            </div>
            <div className="flex min-w-0 justify-between gap-2">
              <dt className="shrink-0 text-fg-3">Commit</dt>
              <dd className="min-w-0 truncate font-mono text-fg-2">
                {(modelA.commit ?? EMPTY).slice(0, 7)} → {(modelB.commit ?? EMPTY).slice(0, 7)}
              </dd>
            </div>
          </dl>
        </section>

        <section aria-label="Cambios en importancia de variables" className="min-w-0 space-y-2">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <div className="min-w-0">
              <h3 className="label text-fg">Importancia de variables</h3>
              <p className="text-caption text-fg-3">Peso en A → B (cambio de peso)</p>
            </div>
            <span className="shrink-0 text-caption text-fg-3">Gris: A · Morado: B</span>
          </div>

          {importanceRows.length > 0 ? (
            <div className="space-y-1.5">
              <div
                aria-hidden="true"
                className="grid grid-cols-[1.75rem_minmax(0,8.5rem)_minmax(2rem,1fr)_8.5rem] items-center gap-2 border-b border-line/60 pb-1 text-caption text-fg-3"
              >
                <span className="font-mono">#</span>
                <span className="truncate">Variable</span>
                <span className="sr-only">Comparación A y B</span>
                <span className="text-right">A → B (Δ)</span>
              </div>
              <ul className="space-y-2">
                {importanceRows.map((row) => {
                  const pctA =
                    maxImportance > 0
                      ? clamp((Math.abs(row.importanceA) / maxImportance) * 100, 0, 100)
                      : 0
                  const pctB =
                    maxImportance > 0
                      ? clamp((Math.abs(row.importanceB) / maxImportance) * 100, 0, 100)
                      : 0
                  const delta = row.importanceB - row.importanceA
                  const significant = Math.abs(delta) >= 0.005
                  const deltaText = significant
                    ? formatSigned(delta, PRECISION.skill)
                    : formatNumber(0, PRECISION.skill)
                  const deltaToneClass = !significant
                    ? 'text-fg-3'
                    : delta > 0
                      ? 'bg-ok/10 text-ok'
                      : 'bg-warn/10 text-warn'
                  const rankLabel = row.rankB !== null ? `#${row.rankB}` : EMPTY
                  const tooltip = formatRankTooltip(row)

                  return (
                    <li
                      key={row.feature}
                      title={tooltip}
                      className="grid grid-cols-[1.75rem_minmax(0,8.5rem)_minmax(2rem,1fr)_8.5rem] items-center gap-2 text-caption"
                    >
                      <span className="nums min-w-0 font-mono text-fg-3">{rankLabel}</span>
                      <span className="min-w-0 truncate font-mono text-fg-2" title={tooltip}>
                        {row.feature}
                      </span>
                      <div className="min-w-0 space-y-0.5" aria-hidden="true">
                        <span className="block h-1.5 w-full overflow-hidden rounded-chip bg-panel-2">
                          <span
                            className="block h-full rounded-chip bg-fg-3/55"
                            style={{ width: `${pctA}%` }}
                          />
                        </span>
                        <span className="block h-1.5 w-full overflow-hidden rounded-chip bg-panel-2">
                          <span
                            className="block h-full rounded-chip bg-model"
                            style={{ width: `${pctB}%` }}
                          />
                        </span>
                      </div>
                      <span className="nums flex min-w-0 items-center justify-end gap-1.5 whitespace-nowrap text-right">
                        <span className="text-fg-2">
                          {formatNumber(row.importanceA, PRECISION.skill)} →{' '}
                          <strong className="font-medium text-fg">
                            {formatNumber(row.importanceB, PRECISION.skill)}
                          </strong>
                        </span>
                        <span
                          className={cn(
                            'inline-block min-w-[2.85rem] rounded-chip px-1 py-0.5 text-right font-semibold leading-none',
                            deltaToneClass,
                          )}
                        >
                          {deltaText}
                        </span>
                      </span>
                    </li>
                  )
                })}
              </ul>
            </div>
          ) : (
            <p className="rounded-control border border-line bg-panel-2/30 px-2.5 py-2 text-caption text-fg-3">
              Sin datos de importancia de variables.
            </p>
          )}
        </section>
      </div>

      {/* Section 3: Exact 6-Gate Promotion Checklist + Copyable CLI Command */}
      <div className="space-y-2.5 px-3.5 py-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="label text-fg">
            Reglas de promoción ({evaluation.passedCount}/{evaluation.requiredCount})
          </h3>
          <Badge tone={verdictTone(evaluation.verdict)}>
            {evaluation.verdict === 'APROBADO' ? (
              <CheckCircle2 aria-hidden="true" className="h-3 w-3" />
            ) : evaluation.verdict === 'EN ESPERA' ? (
              <AlertTriangle aria-hidden="true" className="h-3 w-3" />
            ) : (
              <ShieldAlert aria-hidden="true" className="h-3 w-3" />
            )}
            {evaluation.verdict}
          </Badge>
        </div>

        <ul className="grid grid-cols-1 gap-1.5 md:grid-cols-2" aria-label="Reglas de promoción">
          {evaluation.gates.map((gate) => (
            <li
              key={gate.id}
              className="flex items-start justify-between gap-2 rounded-control border border-line bg-panel-2/25 px-2.5 py-1.5 text-caption"
            >
              <div className="flex min-w-0 items-start gap-2">
                {gate.passed ? (
                  <CheckCircle2
                    aria-hidden="true"
                    className="mt-0.5 h-3.5 w-3.5 shrink-0 text-ok"
                  />
                ) : gate.tier === 'advisory' ? (
                  <AlertTriangle
                    aria-hidden="true"
                    className="mt-0.5 h-3.5 w-3.5 shrink-0 text-warn"
                  />
                ) : (
                  <XCircle aria-hidden="true" className="mt-0.5 h-3.5 w-3.5 shrink-0 text-bad" />
                )}
                <div className="min-w-0">
                  <div className="font-medium text-fg">{gate.label}</div>
                  <div className="nums text-fg-3">{gate.detail}</div>
                </div>
              </div>
              <Badge
                dense
                tone={
                  gate.tier === 'advisory'
                    ? 'neutral'
                    : gate.passed
                      ? 'ok'
                      : gate.tier === 'hard'
                        ? 'bad'
                        : 'warn'
                }
              >
                {gate.tier === 'advisory'
                  ? 'Informativo'
                  : gate.passed
                    ? 'APROBADO'
                    : gate.tier === 'hard'
                      ? 'BLOQUEADO'
                      : 'EN ESPERA'}
              </Badge>
            </li>
          ))}
        </ul>

        <div className="flex flex-wrap items-center justify-between gap-2 rounded-control border border-line bg-panel-2/40 px-2.5 py-2">
          <code className="min-w-0 flex-1 whitespace-pre-wrap break-all font-mono text-caption text-fg-2">
            {cliCommand}
          </code>
          <button
            type="button"
            onClick={handleCopyCli}
            aria-label="Copiar comando de promoción"
            className="inline-flex h-7 w-22 shrink-0 items-center justify-center gap-1 rounded-control border border-line bg-panel px-2 text-caption font-medium text-fg-2 hover:border-line-strong hover:text-fg focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent pointer-coarse:min-h-11"
          >
            {copiedCli ? (
              <>
                <Check aria-hidden="true" className="h-3 w-3 text-ok" />
                <span className="text-ok">Copiado</span>
              </>
            ) : (
              <>
                <Copy aria-hidden="true" className="h-3 w-3 text-fg-3" />
                <span>Copiar</span>
              </>
            )}
          </button>
        </div>
      </div>
    </div>
  )

  if (open && detached) {
    return (
      <>
        <Panel flush>
          <div className="flex flex-wrap items-center justify-between gap-2 px-3.5 py-2 text-caption text-fg-2">
            <span className="inline-flex items-center gap-2 font-medium text-fg">
              <GitCompareArrows aria-hidden="true" className="h-3.5 w-3.5 text-accent" />
              Comparador Arena abierto en ventana flotante
              <Badge dense tone={verdictTone(evaluation.verdict)}>
                {evaluation.verdict}
              </Badge>
            </span>
            <Button size="sm" variant="outline" onClick={() => onDetachedChange(false)}>
              <Pin aria-hidden="true" className="h-3 w-3" />
              Acoplar a la vista
            </Button>
          </div>
        </Panel>

        <FloatingWindow
          id="sistema-diff-arena"
          role="dialog"
          title="Comparador Arena · Campeón vs Candidato"
          icon={<GitCompareArrows aria-hidden="true" className="h-3.5 w-3.5 text-accent" />}
          badge={
            <Badge dense tone={verdictTone(evaluation.verdict)}>
              {evaluation.verdict}
            </Badge>
          }
          defaultPosition={(bounds, size) => ({
            x: Math.max(16, Math.round((bounds.width - size.width) / 2)),
            y: 68,
          })}
          defaultSize={{ width: 900, height: 600 }}
          minSize={{ width: 520, height: 380 }}
          maxSize={{ width: 1180, height: 820 }}
          resizable={['e', 's', 'se']}
          onRepin={() => onDetachedChange(false)}
          onClose={() => {
            onDetachedChange(false)
            onOpenChange(false)
          }}
        >
          {arenaBody}
        </FloatingWindow>
      </>
    )
  }

  return (
    <Panel flush>
      {!open ? (
        <button
          type="button"
          aria-expanded={false}
          onClick={() => onOpenChange(true)}
          className="flex min-h-11 w-full flex-wrap items-center justify-between gap-2 px-3.5 py-2.5 text-left hover:bg-panel-2/50 focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-accent"
        >
          <div className="flex min-w-0 items-center gap-2">
            <ChevronRight aria-hidden="true" className="h-4 w-4 shrink-0 text-fg-3" />
            <GitCompareArrows aria-hidden="true" className="h-4 w-4 shrink-0 text-accent" />
            <div className="min-w-0">
              <span className="font-display text-h2 font-semibold text-fg">
                Comparador Arena (Campeón vs Candidato)
              </span>
              <p className="truncate text-caption text-fg-3">
                {formatOptionLabel(modelA)} frente a {formatOptionLabel(modelB)}
              </p>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Badge dense tone={verdictTone(evaluation.verdict)}>
              {evaluation.passedCount}/{evaluation.requiredCount} · {evaluation.verdict}
            </Badge>
            <span className="text-caption font-medium text-accent">Abrir comparador</span>
          </div>
        </button>
      ) : (
        <>
          <PanelHeader
            compact
            title={
              <span className="inline-flex items-center gap-1.5">
                <GitCompareArrows aria-hidden="true" className="h-4 w-4 text-accent" />
                Comparador Arena (Campeón vs Candidato)
              </span>
            }
            actions={
              <div className="flex flex-wrap items-center gap-1.5">
                <Badge dense tone={verdictTone(evaluation.verdict)}>
                  {evaluation.passedCount}/{evaluation.requiredCount} · {evaluation.verdict}
                </Badge>
                <Button
                  size="sm"
                  variant="outline"
                  onClick={() => onDetachedChange(true)}
                  aria-label="Abrir en ventana flotante"
                >
                  <PictureInPicture2 aria-hidden="true" className="h-3.5 w-3.5" />
                  Flotante
                </Button>
                <Button
                  size="sm"
                  variant="ghost"
                  onClick={() => onOpenChange(false)}
                  aria-expanded={true}
                >
                  <ChevronDown aria-hidden="true" className="h-3.5 w-3.5" />
                  Ocultar
                </Button>
              </div>
            }
          />
          {arenaBody}
        </>
      )}
    </Panel>
  )
}
