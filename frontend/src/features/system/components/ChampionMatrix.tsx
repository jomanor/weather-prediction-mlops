import { CheckCircle2, GitCompareArrows, Layers, TrendingUp } from 'lucide-react'
import { useMemo } from 'react'

import { Badge } from '@/components/ui/Badge'
import { Button } from '@/components/ui/Button'
import { Panel, PanelHeader } from '@/components/ui/Panel'
import { DriftBadge } from '@/features/system/components/DriftBadge'
import {
  ML_GLOSSARY,
  TARGET_LABELS,
  targetOf,
  type ModelTarget,
} from '@/features/system/lib/model-utils'
import { BENCHMARK_HORIZONS, type SystemModel } from '@/features/system/queries'
import { cn } from '@/lib/cn'
import {
  clamp,
  EMPTY,
  formatNumber,
  formatPercent,
  formatSigned,
  isNum,
  PRECISION,
} from '@/lib/format'

export interface ChampionSlotKey {
  target: ModelTarget
  horizon: number
}

export interface ChampionSlotData {
  target: ModelTarget
  horizon: number
  champion: SystemModel | null
  challenger: SystemModel | null
  challengerSkillDelta: number | null
  stagingCount: number
}

const TARGET_ROWS: readonly ModelTarget[] = ['temperature', 'rain']

/** Compact algorithm badge label derived from `model_type` or registry `name` (never hardcoded "GBT"). */
export function shortAlgorithm(name: string, modelType?: string | null): string {
  const raw = (modelType?.trim() || name.replace(/^(?:temp|rain)_prediction_\d+h_/, '')).trim()
  if (/^HistGradientBoosting/i.test(raw) || /^GradientBoostedTrees$/i.test(raw)) return 'HistGBT'
  if (/^RandomForest/i.test(raw)) return 'RandomForest'
  if (/^ElasticNet/i.test(raw)) return 'ElasticNet'
  if (/^LogisticRegression$/i.test(raw)) return 'LogisticReg'
  if (/^Ridge/i.test(raw)) return 'Ridge'
  return raw || name
}

function newestFirst(a: SystemModel, b: SystemModel): number {
  return (b.created_at ?? '').localeCompare(a.created_at ?? '')
}

/**
 * Assemble the 2x5 Production Champion Matrix (Temperatura & Lluvia x +1h..+24h)
 * alongside the best newer staging challenger delta for each slot.
 */
export function buildChampionMatrix(models: readonly SystemModel[]): ChampionSlotData[] {
  const slots: ChampionSlotData[] = []
  for (const target of TARGET_ROWS) {
    for (const horizon of BENCHMARK_HORIZONS) {
      const inSlot = models.filter(
        (model) => targetOf(model) === target && model.horizon_hours === horizon,
      )
      const production = inSlot.filter((model) => model.stage === 'production').sort(newestFirst)
      const champion = production[0] ?? null
      const staging = inSlot.filter((model) => model.stage === 'staging').sort(newestFirst)

      /* Pick the highest-skill staging candidate (breaking ties by recency). */
      const challenger =
        [...staging].sort((a, b) => {
          const aSkill = isNum(a.metrics.skill_score) ? a.metrics.skill_score : -Infinity
          const bSkill = isNum(b.metrics.skill_score) ? b.metrics.skill_score : -Infinity
          return bSkill - aSkill || newestFirst(a, b)
        })[0] ?? null

      let challengerSkillDelta: number | null = null
      if (
        champion &&
        challenger &&
        isNum(champion.metrics.skill_score) &&
        isNum(challenger.metrics.skill_score)
      ) {
        const sameRef =
          !champion.metrics.skill_reference ||
          !challenger.metrics.skill_reference ||
          champion.metrics.skill_reference === challenger.metrics.skill_reference
        if (sameRef) {
          challengerSkillDelta = challenger.metrics.skill_score - champion.metrics.skill_score
        }
      }

      slots.push({
        target,
        horizon,
        champion,
        challenger,
        challengerSkillDelta,
        stagingCount: staging.length,
      })
    }
  }
  return slots
}

function slotSkillTone(skill: number | null | undefined): 'ok' | 'warn' | 'bad' | 'neutral' {
  if (!isNum(skill)) return 'neutral'
  if (skill >= 0.3) return 'ok'
  if (skill >= 0) return 'warn'
  return 'bad'
}

function skillBarColor(skill: number | null | undefined): string {
  if (!isNum(skill)) return 'bg-line-strong'
  if (skill >= 0.3) return 'bg-ok'
  if (skill >= 0) return 'bg-warn'
  return 'bg-bad'
}

interface ChampionMatrixProps {
  models: readonly SystemModel[]
  selectedSlot: ChampionSlotKey | null
  onSelectSlot: (slot: ChampionSlotKey | null, championKey: string | null) => void
  onComparePair?: (champion: SystemModel, challenger: SystemModel) => void
  onOpenArena?: () => void
}

/**
 * Compact 2x5 Production Champion Matrix pinned above the registry table.
 * Clicking any cell filters the registry to that slot and expands its Model Card;
 * clicking "Comparar" opens the Champion-vs-Challenger Diff Arena directly.
 */
export function ChampionMatrix({
  models,
  selectedSlot,
  onSelectSlot,
  onComparePair,
  onOpenArena,
}: ChampionMatrixProps) {
  const slots = useMemo(() => buildChampionMatrix(models), [models])
  const activeCount = useMemo(() => slots.filter((slot) => slot.champion !== null).length, [slots])
  const withChallenger = useMemo(
    () => slots.filter((slot) => slot.challenger !== null).length,
    [slots],
  )

  return (
    <Panel flush>
      <PanelHeader
        compact
        title="Matriz de campeones en producción"
        actions={
          <div className="flex flex-wrap items-center gap-1.5">
            {selectedSlot ? (
              <Button size="sm" variant="ghost" onClick={() => onSelectSlot(null, null)}>
                Ver todas las ranuras
              </Button>
            ) : null}
            <Badge
              dense
              tone={activeCount === slots.length ? 'ok' : activeCount > 0 ? 'warn' : 'neutral'}
            >
              <CheckCircle2 aria-hidden="true" className="h-3 w-3" />
              {activeCount}/{slots.length} en producción
            </Badge>
            {withChallenger > 0 ? (
              <Badge dense tone="accent">
                <Layers aria-hidden="true" className="h-3 w-3" />
                {withChallenger} con candidato
              </Badge>
            ) : null}
            {onOpenArena && models.length >= 2 ? (
              <Button size="sm" variant="outline" onClick={onOpenArena}>
                <GitCompareArrows aria-hidden="true" className="h-3.5 w-3.5" />
                Comparar
              </Button>
            ) : null}
          </div>
        }
      />

      <div className="divide-y divide-line">
        {TARGET_ROWS.map((target) => {
          const rowSlots = slots.filter((slot) => slot.target === target)
          return (
            <div key={target} className="divide-y divide-line">
              <div className="flex flex-wrap items-center justify-between gap-2 bg-panel-2/40 px-3.5 py-1.5">
                <h3 className="label text-fg">{TARGET_LABELS[target]}</h3>
                <span className="text-caption text-fg-3">
                  {target === 'temperature' ? 'RMSE (°C) · Skill' : 'Brier · Skill'}
                </span>
              </div>

              <div className="grid grid-cols-1 divide-y divide-line sm:grid-cols-2 sm:divide-x sm:divide-y lg:grid-cols-5 lg:divide-y-0">
                {rowSlots.map((slot) => {
                  const champion = slot.champion
                  const isSelected =
                    selectedSlot?.target === slot.target &&
                    selectedSlot?.horizon === slot.horizon
                  const algo = champion
                    ? shortAlgorithm(champion.name, champion.model_type)
                    : null
                  const championKey = champion ? `${champion.name}-${champion.version}` : null
                  const coverage =
                    champion?.interval?.test_coverage ??
                    champion?.calibration?.test_coverage ??
                    champion?.calibration?.coverage ??
                    champion?.metrics.coverage ??
                    null
                  const level = champion?.interval?.level ?? champion?.calibration?.level ?? null
                  const skill = champion?.metrics.skill_score ?? null
                  const skillPct = isNum(skill) ? clamp(skill * 100, 0, 100) : 0

                  return (
                    <div
                      key={`${slot.target}-${slot.horizon}`}
                      className={cn(
                        'min-w-0 flex flex-col justify-between transition-[background-color] duration-150 ease-out',
                        isSelected
                          ? 'bg-accent-soft/80 ring-1 ring-inset ring-accent'
                          : 'bg-panel hover:bg-panel-2/50',
                      )}
                    >
                      <button
                        type="button"
                        aria-pressed={isSelected}
                        onClick={() =>
                          isSelected
                            ? onSelectSlot(null, null)
                            : onSelectSlot(
                                { target: slot.target, horizon: slot.horizon },
                                championKey,
                              )
                        }
                        className="flex min-h-11 w-full min-w-0 flex-1 flex-col justify-between gap-1.5 p-2 text-left focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-accent"
                      >
                        <div className="flex min-w-0 items-center justify-between gap-1">
                          <span className="nums shrink-0 rounded-chip border border-line bg-panel-2 px-1.5 py-0.5 text-caption font-semibold text-fg">
                            +{slot.horizon} h
                          </span>
                          {algo ? (
                            <Badge
                              dense
                              tone="model"
                              className="min-w-0 truncate"
                              title={champion?.model_type ?? champion?.name}
                            >
                              {algo}
                            </Badge>
                          ) : (
                            <span className="truncate text-caption text-fg-3">Sin campeón</span>
                          )}
                        </div>

                        {champion ? (
                          <>
                            <div className="min-w-0 space-y-1">
                              <div className="flex min-w-0 items-baseline justify-between gap-1">
                                <span
                                  className="nums min-w-0 truncate text-label font-semibold text-fg"
                                  title={
                                    target === 'temperature' ? ML_GLOSSARY.rmse : ML_GLOSSARY.brier
                                  }
                                >
                                  {target === 'temperature'
                                    ? isNum(champion.metrics.rmse)
                                      ? `RMSE ${formatNumber(champion.metrics.rmse, PRECISION.error)} °C`
                                      : EMPTY
                                    : isNum(champion.metrics.brier)
                                      ? `Brier ${formatNumber(champion.metrics.brier, PRECISION.error)}`
                                      : EMPTY}
                                </span>
                                <Badge
                                  dense
                                  tone={slotSkillTone(skill)}
                                  className="shrink-0"
                                  title={
                                    target === 'temperature'
                                      ? `Skill: ${ML_GLOSSARY.skillTemp}`
                                      : `Skill: ${ML_GLOSSARY.skillRain}`
                                  }
                                >
                                  {formatNumber(skill, PRECISION.skill)}
                                </Badge>
                              </div>

                              <span
                                aria-hidden="true"
                                className="block h-1 w-full overflow-hidden rounded-chip bg-panel-2"
                              >
                                <span
                                  className={cn('block h-full rounded-chip', skillBarColor(skill))}
                                  style={{ width: `${skillPct}%` }}
                                />
                              </span>
                            </div>

                            <div className="flex min-w-0 items-center justify-between gap-1 text-caption text-fg-3">
                              {target === 'temperature' ? (
                                <span className="nums min-w-0 truncate" title={ML_GLOSSARY.cqr}>
                                  Cob.
                                  {isNum(level)
                                    ? ` ${formatPercent(level * 100, PRECISION.percent)}`
                                    : ''}{' '}
                                  <strong className="font-medium text-fg-2">
                                    {isNum(coverage)
                                      ? formatPercent(coverage * 100, PRECISION.percent)
                                      : EMPTY}
                                  </strong>
                                </span>
                              ) : (
                                <span className="nums min-w-0 truncate" title={ML_GLOSSARY.aucRoc}>
                                  AUC{' '}
                                  <strong className="font-medium text-fg-2">
                                    {formatNumber(champion.metrics.auc_roc ?? null, PRECISION.skill)}
                                  </strong>
                                </span>
                              )}
                              <DriftBadge model={champion} />
                            </div>
                          </>
                        ) : (
                          <div className="py-2 text-caption text-fg-3">
                            {slot.stagingCount > 0
                              ? `${slot.stagingCount} en staging`
                              : 'Sin artefacto'}
                          </div>
                        )}
                      </button>

                      {champion && slot.challenger ? (
                        <div className="flex min-w-0 items-center justify-between gap-1 border-t border-line/60 bg-panel-2/30 px-2 py-1">
                          <span
                            className={cn(
                              'nums inline-flex min-w-0 items-center gap-1 truncate text-caption',
                              isNum(slot.challengerSkillDelta) && slot.challengerSkillDelta > 0
                                ? 'font-semibold text-ok'
                                : 'text-fg-3',
                            )}
                            title={`Candidato staging: ${shortAlgorithm(slot.challenger.name, slot.challenger.model_type)}`}
                          >
                            <TrendingUp aria-hidden="true" className="h-3 w-3 shrink-0" />
                            <span className="truncate">
                              {isNum(slot.challengerSkillDelta)
                                ? `Δ ${formatSigned(slot.challengerSkillDelta, PRECISION.skill)}`
                                : `${slot.stagingCount} staging`}
                            </span>
                          </span>

                          {onComparePair ? (
                            <button
                              type="button"
                              onClick={() => onComparePair(champion, slot.challenger!)}
                              aria-label={`Comparar ${TARGET_LABELS[slot.target]} +${slot.horizon} h`}
                              className="inline-flex min-h-9 shrink-0 items-center gap-1 rounded-control px-1.5 py-1 text-caption font-medium text-accent hover:bg-accent-soft focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent sm:min-h-0 sm:py-0.5 pointer-coarse:min-h-9"
                            >
                              <GitCompareArrows aria-hidden="true" className="h-3 w-3" />
                              Comparar
                            </button>
                          ) : null}
                        </div>
                      ) : null}
                    </div>
                  )
                })}
              </div>
            </div>
          )
        })}
      </div>
    </Panel>
  )
}
