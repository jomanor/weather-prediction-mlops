import type { RegistryModel } from '@/api/schemas'
import { isNum } from '@/lib/format'

/** Structural subset shared by both `RegistryModel` and normalized `SystemModel`. */
export type RegistryModelLike = Pick<
  RegistryModel,
  'name' | 'target' | 'horizon_hours' | 'created_at' | 'stage' | 'metrics'
>

/**
 * Pure model-slot selection and formatting helpers shared across the `/sistema`
 * MLOps workbench (Modelos, Observabilidad and Benchmark).
 */
export const MODEL_TARGETS = ['temperature', 'rain'] as const
export type ModelTarget = (typeof MODEL_TARGETS)[number]

export const TARGET_LABELS: Record<ModelTarget, string> = {
  temperature: 'Temperatura',
  rain: 'Lluvia',
}

/** Concise tooltip definitions for ML metrics in `/sistema`. */
export const ML_GLOSSARY = {
  mae: 'Error absoluto medio',
  rmse: 'Raíz del error cuadrático medio',
  bias: 'Sesgo medio',
  brier: 'Índice Brier (0 = perfecto)',
  skillTemp: 'Mejora frente a persistencia',
  skillRain: 'Mejora frente a climatología',
  psi: 'Índice de estabilidad poblacional',
  ece: 'Error de calibración esperado',
  cqr: 'Intervalo conforme 80 %',
  aucRoc: 'Área bajo curva ROC',
  aucPr: 'Área bajo curva precisión-recuerdo',
  hitRate: 'Tasa de acierto',
  recall: 'Sensibilidad en episodios de lluvia',
  falseAlarm: 'Tasa de falsas alarmas',
} as const

/**
 * The registry stores `temperature`/`rain`; the fallback to the name covers a
 * legacy document whose `target` key predates the normalised field.
 */
export function targetOf(model: Pick<RegistryModel, 'name' | 'target'>): ModelTarget | null {
  const declared = model.target.trim().toLowerCase()
  if (declared === 'temperature' || declared === 'temp') return 'temperature'
  if (declared === 'rain' || declared === 'precipitation') return 'rain'
  const name = model.name.toLowerCase()
  if (name.startsWith('rain_prediction_')) return 'rain'
  if (name.startsWith('temp_prediction_')) return 'temperature'
  return null
}

/** Horizons the registry actually has for a target, ascending. */
export function horizonsFor(
  models: readonly Pick<RegistryModel, 'name' | 'target' | 'horizon_hours'>[],
  target: ModelTarget,
): number[] {
  const horizons = new Set<number>()
  for (const model of models) {
    if (targetOf(model) === target && model.horizon_hours > 0) {
      horizons.add(model.horizon_hours)
    }
  }
  return [...horizons].sort((a, b) => a - b)
}

const STAGE_RANK: Record<string, number> = { production: 0, staging: 1, superseded: 2 }

/** Newest artefact of the same model name wins; stage breaks a timestamp tie. */
function newerThan(candidate: RegistryModelLike, current: RegistryModelLike): boolean {
  const created = candidate.created_at ?? ''
  const currentCreated = current.created_at ?? ''
  if (created !== currentCreated) return created > currentCreated
  return (STAGE_RANK[candidate.stage] ?? 3) < (STAGE_RANK[current.stage] ?? 3)
}

/** Highest stored skill first (nulls last), then by registry name. */
function bySkillThenName(a: RegistryModelLike, b: RegistryModelLike): number {
  const aSkill = isNum(a.metrics.skill_score) ? a.metrics.skill_score : -Infinity
  const bSkill = isNum(b.metrics.skill_score) ? b.metrics.skill_score : -Infinity
  return bSkill - aSkill || a.name.localeCompare(b.name)
}

/**
 * One artefact per algorithm name for the selected slot: the newest version.
 */
export function slotCandidates<T extends RegistryModelLike>(
  models: readonly T[],
  target: ModelTarget,
  horizon: number,
): T[] {
  const byName = new Map<string, T>()
  for (const model of models) {
    if (targetOf(model) !== target || model.horizon_hours !== horizon) continue
    const current = byName.get(model.name)
    if (!current || newerThan(model, current)) byName.set(model.name, model)
  }
  return [...byName.values()].sort(bySkillThenName)
}

/**
 * The reference every scored candidate on screen shares, or `null` when a
 * scored row predates `skill_reference` or the scored references are mixed.
 */
export function sharedSkillReference(
  candidates: readonly Pick<RegistryModel, 'metrics'>[],
): string | null {
  const references = new Set<string>()
  for (const model of candidates) {
    if (!isNum(model.metrics.skill_score)) continue
    const reference = model.metrics.skill_reference
    if (!reference) return null
    references.add(reference)
  }
  return references.size === 1 ? [...references][0] : null
}

/** The artefact whose stored metrics and slices a diagnostic panel shows. */
export function diagnosticCandidate<T extends Pick<RegistryModel, 'stage'>>(
  candidates: readonly T[],
): T | null {
  return candidates.find((model) => model.stage === 'production') ?? candidates[0] ?? null
}

/** `"7"` -> `"07:00"`; anything the pipeline did not label as an hour stays raw. */
export function hourLabel(label: string): string {
  const hour = Number(label)
  return Number.isInteger(hour) && hour >= 0 && hour <= 23
    ? `${String(hour).padStart(2, '0')}:00`
    : label
}

/** Stable identifier for a registry artefact row or diff pair selector. */
export function modelKey(model: Pick<RegistryModel, 'name' | 'version'>): string {
  return `${model.name}-${model.version}`
}
