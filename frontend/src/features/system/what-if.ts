import type { RegistryModel } from '@/api/schemas'
import { isNum } from '@/lib/format'

/**
 * Pure selection logic of the read-only what-if explorer (UI-08).
 *
 * Nothing here trains or fetches: it narrows the registry document to one
 * target/horizon slot and decides what the stored metrics can honestly say
 * about the candidates in it.
 */

export const WHAT_IF_TARGETS = ['temperature', 'rain'] as const
export type WhatIfTarget = (typeof WHAT_IF_TARGETS)[number]

export const TARGET_LABELS: Record<WhatIfTarget, string> = {
  temperature: 'Temperatura',
  rain: 'Lluvia',
}

/**
 * The registry stores `temperature`/`rain`; the fallback to the name covers a
 * legacy document whose `target` key predates the normalised field.
 */
export function targetOf(model: RegistryModel): WhatIfTarget | null {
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
  models: readonly RegistryModel[],
  target: WhatIfTarget,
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
function newerThan(candidate: RegistryModel, current: RegistryModel): boolean {
  const created = candidate.created_at ?? ''
  const currentCreated = current.created_at ?? ''
  if (created !== currentCreated) return created > currentCreated
  return (STAGE_RANK[candidate.stage] ?? 3) < (STAGE_RANK[current.stage] ?? 3)
}

/** Highest stored skill first (nulls last), then by registry name. */
function bySkillThenName(a: RegistryModel, b: RegistryModel): number {
  const aSkill = isNum(a.metrics.skill_score) ? a.metrics.skill_score : -Infinity
  const bSkill = isNum(b.metrics.skill_score) ? b.metrics.skill_score : -Infinity
  return bSkill - aSkill || a.name.localeCompare(b.name)
}

/**
 * One artefact per algorithm name for the selected slot: the newest version.
 * Superseded histories would otherwise repeat the same algorithm and make the
 * "which algorithm wins" question look like a version-count question.
 */
export function slotCandidates(
  models: readonly RegistryModel[],
  target: WhatIfTarget,
  horizon: number,
): RegistryModel[] {
  const byName = new Map<string, RegistryModel>()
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
 * Skill is only comparable within one reference.
 */
export function sharedSkillReference(candidates: readonly RegistryModel[]): string | null {
  const references = new Set<string>()
  for (const model of candidates) {
    if (!isNum(model.metrics.skill_score)) continue
    const reference = model.metrics.skill_reference
    if (!reference) return null
    references.add(reference)
  }
  return references.size === 1 ? [...references][0] : null
}

/** The artefact whose stored metrics and slices the diagnosis panel shows. */
export function diagnosticCandidate(candidates: readonly RegistryModel[]): RegistryModel | null {
  return candidates.find((model) => model.stage === 'production') ?? candidates[0] ?? null
}

/** `"7"` -> `"07:00"`; anything the pipeline did not label as an hour stays raw. */
export function hourLabel(label: string): string {
  const hour = Number(label)
  return Number.isInteger(hour) && hour >= 0 && hour <= 23
    ? `${String(hour).padStart(2, '0')}:00`
    : label
}
