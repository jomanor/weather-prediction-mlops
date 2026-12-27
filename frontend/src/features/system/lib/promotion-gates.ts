import { targetOf, type ModelTarget } from '@/features/system/lib/model-utils'
import type { ShadowPair, SystemModel } from '@/features/system/queries'
import {
  EMPTY,
  formatInteger,
  formatNumber,
  formatPercent,
  formatSigned,
  isNum,
  PRECISION,
} from '@/lib/format'

/**
 * Pure TypeScript mirror of `scripts/promote_model.py` (`evaluate_promotion_gates`).
 *
 * Keeps exact thresholds and semantics so the Champion-vs-Challenger Diff Arena
 * shows the exact verdict the CLI promoter enforces without inventing client-side
 * mutation endpoints.
 */
export const PROMOTION_CONSTANTS = {
  artifactFormat: 'joblib-v1',
  minTestSamples: 200,
  maxIntervalCalibrationError: 0.12,
  promotionNoiseBand: 0.01,
  maxRainEceAdvisory: 0.05,
} as const

export type GateTier = 'hard' | 'quality' | 'advisory'
export type PromotionVerdict = 'APROBADO' | 'EN ESPERA' | 'BLOQUEADO'

export interface PromotionGateResult {
  id:
    | 'artifact_format'
    | 'artifact_integrity'
    | 'min_test_samples'
    | 'positive_skill'
    | 'interval_calibration'
    | 'probability_calibration'
    | 'beats_incumbent'
    | 'shadow_disagreement'
  label: string
  tier: GateTier
  passed: boolean
  detail: string
}

export interface PromotionEvaluation {
  verdict: PromotionVerdict
  passedCount: number
  requiredCount: number
  hardFailed: boolean
  qualityFailed: boolean
  gates: PromotionGateResult[]
}

function resolveIntervalCoverage(model: SystemModel): { coverage: number | null; level: number } {
  const level = model.interval?.level ?? model.calibration?.level ?? 0.8
  const candidates = [
    model.metrics.coverage,
    model.calibration?.coverage,
    model.calibration?.test_coverage,
    model.interval?.test_coverage,
  ]
  for (const value of candidates) {
    if (isNum(value)) return { coverage: value, level }
  }
  return { coverage: null, level }
}

function resolvePrimaryMetric(
  model: SystemModel,
  peer: SystemModel | null,
  target: ModelTarget | null,
): { name: string; direction: 'lower' | 'higher'; value: number | null } {
  if (target === 'rain') {
    if (isNum(model.metrics.brier) && (!peer || isNum(peer.metrics.brier))) {
      return { name: 'Brier', direction: 'lower', value: model.metrics.brier }
    }
    if (isNum(model.metrics.auc_pr) && (!peer || isNum(peer.metrics.auc_pr))) {
      return { name: 'AUC PR', direction: 'higher', value: model.metrics.auc_pr }
    }
    return { name: 'Brier', direction: 'lower', value: model.metrics.brier ?? null }
  }
  return { name: 'RMSE', direction: 'lower', value: model.metrics.rmse ?? null }
}

export function evaluatePromotionGates(
  candidate: SystemModel,
  incumbent: SystemModel | null = null,
  shadow: ShadowPair | null = null,
): PromotionEvaluation {
  const target = targetOf(candidate)
  const gates: PromotionGateResult[] = []

  // 1. Hard gate: artifact_format compatibility.
  const fmt = candidate.artifact_format ?? null
  const formatOk = fmt === PROMOTION_CONSTANTS.artifactFormat
  gates.push({
    id: 'artifact_format',
    label: 'Formato de artefacto compatible',
    tier: 'hard',
    passed: formatOk,
    detail: fmt
      ? `Formato ${fmt} (esperado ${PROMOTION_CONSTANTS.artifactFormat})`
      : `Sin formato registrado (esperado ${PROMOTION_CONSTANTS.artifactFormat})`,
  })

  // 2. Hard gate (API proxy): artifact integrity SHA-256 + binary size.
  const sha = candidate.lineage?.artifact_sha256 ?? null
  const bytes = candidate.lineage?.artifact_bytes ?? null
  const integrityOk = Boolean(sha) && isNum(bytes) && bytes > 0
  gates.push({
    id: 'artifact_integrity',
    label: 'Integridad del binario (SHA-256)',
    tier: 'hard',
    passed: integrityOk,
    detail: integrityOk
      ? `SHA ${sha!.slice(0, 10)} · ${formatInteger(Math.round((bytes as number) / 1024))} KiB (GridFS validado en CLI)`
      : 'Sin huella SHA-256 o tamaño binario en el registro',
  })

  // 3. Quality gate: minimum held-out test samples.
  const nTest = candidate.metrics.n_test ?? null
  const samplesOk = isNum(nTest) && nTest >= PROMOTION_CONSTANTS.minTestSamples
  gates.push({
    id: 'min_test_samples',
    label: 'Muestra mínima de evaluación',
    tier: 'quality',
    passed: samplesOk,
    detail: isNum(nTest)
      ? `${formatInteger(Math.round(nTest))} muestras (mín. ${formatInteger(PROMOTION_CONSTANTS.minTestSamples)})`
      : `Sin n_test registrado (mín. ${formatInteger(PROMOTION_CONSTANTS.minTestSamples)})`,
  })

  // 4. Quality gate: positive skill against reference baseline.
  const skill = candidate.metrics.skill_score ?? null
  const skillOk = isNum(skill) && skill > 0
  gates.push({
    id: 'positive_skill',
    label: 'Habilidad positiva frente a referencia',
    tier: 'quality',
    passed: skillOk,
    detail: isNum(skill)
      ? `Skill ${formatNumber(skill, PRECISION.skill)} (debe ser > 0)`
      : 'Sin valor de habilidad registrado',
  })

  // 5. Calibration gate: CQR interval coverage (temp) or advisory ECE (rain).
  if (target === 'rain') {
    const ece = candidate.metrics.ece ?? candidate.calibration?.ece ?? null
    const eceOk = !isNum(ece) || ece <= PROMOTION_CONSTANTS.maxRainEceAdvisory
    gates.push({
      id: 'probability_calibration',
      label: 'Calibración probabilística (ECE)',
      tier: 'advisory',
      passed: eceOk,
      detail: isNum(ece)
        ? `ECE ${formatNumber(ece, PRECISION.error)} (referencia ≤ ${formatNumber(PROMOTION_CONSTANTS.maxRainEceAdvisory, PRECISION.error)})`
        : 'Sin ECE guardado en el artefacto',
    })
  } else {
    const { coverage, level } = resolveIntervalCoverage(candidate)
    if (!isNum(coverage)) {
      gates.push({
        id: 'interval_calibration',
        label: 'Cobertura del intervalo 80 %',
        tier: 'quality',
        passed: true,
        detail: 'Sin cobertura de intervalo registrada',
      })
    } else {
      const error = Math.abs(coverage - level)
      const ok = error <= PROMOTION_CONSTANTS.maxIntervalCalibrationError
      gates.push({
        id: 'interval_calibration',
        label: 'Cobertura del intervalo 80 %',
        tier: 'quality',
        passed: ok,
        detail: `${formatPercent(coverage * 100, PRECISION.percent)} frente a ${formatPercent(level * 100, PRECISION.percent)} nominal (desviación ${formatPercent(error * 100, PRECISION.percent)} ≤ ${formatPercent(PROMOTION_CONSTANTS.maxIntervalCalibrationError * 100, PRECISION.percent)})`,
      })
    }
  }

  // 6. Quality gate: beats or matches incumbent within 1% noise band.
  const hasDistinctIncumbent =
    incumbent !== null &&
    (incumbent.name !== candidate.name || incumbent.version !== candidate.version)
  if (hasDistinctIncumbent && incumbent) {
    const candRef = candidate.metrics.skill_reference ?? null
    const incRef = incumbent.metrics.skill_reference ?? null
    if (candRef && incRef && candRef !== incRef) {
      gates.push({
        id: 'beats_incumbent',
        label: 'Supera al campeón vigente',
        tier: 'quality',
        passed: true,
        detail: `Referencia actualizada (${incRef} -> ${candRef})`,
      })
    } else {
      const candPrimary = resolvePrimaryMetric(candidate, incumbent, target)
      const incPrimary = resolvePrimaryMetric(incumbent, candidate, target)
      if (!isNum(candPrimary.value) || !isNum(incPrimary.value)) {
        gates.push({
          id: 'beats_incumbent',
          label: 'Supera al campeón vigente',
          tier: 'quality',
          passed: true,
          detail: `${candPrimary.name} no disponible para comparación directa`,
        })
      } else {
        const band = PROMOTION_CONSTANTS.promotionNoiseBand
        const ok =
          candPrimary.direction === 'lower'
            ? candPrimary.value <=
              (incPrimary.value > 0 ? incPrimary.value * (1 + band) : incPrimary.value)
            : candPrimary.value >=
              (incPrimary.value > 0 ? incPrimary.value * (1 - band) : incPrimary.value)
        const relPct =
          incPrimary.value !== 0
            ? ((candPrimary.value - incPrimary.value) / Math.abs(incPrimary.value)) * 100
            : 0
        gates.push({
          id: 'beats_incumbent',
          label: 'Supera al campeón vigente',
          tier: 'quality',
          passed: ok,
          detail: `${candPrimary.name} ${formatNumber(candPrimary.value, PRECISION.error)} vs ${formatNumber(incPrimary.value, PRECISION.error)} (${formatSigned(relPct, PRECISION.probability)} %)`,
        })
      }
    }
  } else {
    gates.push({
      id: 'beats_incumbent',
      label: 'Supera al campeón vigente',
      tier: 'quality',
      passed: true,
      detail: 'Sin campeón previo distinto en esta ranura',
    })
  }

  // 7. Advisory: live shadow A/B telemetry when present.
  if (shadow) {
    const parts: string[] = [`${formatInteger(shadow.n_samples)} muestras`]
    if (isNum(shadow.temp_abs_delta_mean)) {
      parts.push(`Δ medio ${formatNumber(shadow.temp_abs_delta_mean, PRECISION.error)} °C`)
    }
    if (isNum(shadow.rain_prob_delta_mean)) {
      parts.push(`Δ prob. ${formatNumber(shadow.rain_prob_delta_mean, PRECISION.error)}`)
    }
    if (isNum(shadow.rain_disagreement_rate)) {
      parts.push(
        `desacuerdo ${formatPercent(shadow.rain_disagreement_rate * 100, PRECISION.percent)}`,
      )
    }
    gates.push({
      id: 'shadow_disagreement',
      label: 'Seguimiento en sombra (Shadow A/B)',
      tier: 'advisory',
      passed: true,
      detail: parts.join(' · '),
    })
  }

  const requiredGates = gates.filter((gate) => gate.tier !== 'advisory')
  const hardFailed = gates.some((gate) => gate.tier === 'hard' && !gate.passed)
  const qualityFailed = gates.some((gate) => gate.tier === 'quality' && !gate.passed)
  const passedCount = requiredGates.filter((gate) => gate.passed).length
  const verdict: PromotionVerdict = hardFailed
    ? 'BLOQUEADO'
    : qualityFailed
      ? 'EN ESPERA'
      : 'APROBADO'

  return {
    verdict,
    passedCount,
    requiredCount: requiredGates.length,
    hardFailed,
    qualityFailed,
    gates,
  }
}

export type HyperparamChangeKind = 'added' | 'removed' | 'changed' | 'unchanged'

export interface HyperparamDiffRow {
  key: string
  valueA: string
  valueB: string
  kind: HyperparamChangeKind
}

function formatParamValue(value: unknown): string {
  if (value === null || value === undefined) return EMPTY
  if (typeof value === 'object') return JSON.stringify(value)
  return String(value)
}

/** Git-diff style hyperparameter comparison between Model A and Model B. */
export function diffHyperparams(
  modelA: Pick<SystemModel, 'params'>,
  modelB: Pick<SystemModel, 'params'>,
): HyperparamDiffRow[] {
  const paramsA = modelA.params ?? {}
  const paramsB = modelB.params ?? {}
  const keys = [...new Set([...Object.keys(paramsA), ...Object.keys(paramsB)])].sort((a, b) =>
    a.localeCompare(b),
  )

  return keys.map((key) => {
    const hasA = Object.prototype.hasOwnProperty.call(paramsA, key)
    const hasB = Object.prototype.hasOwnProperty.call(paramsB, key)
    const valA = hasA ? formatParamValue(paramsA[key]) : EMPTY
    const valB = hasB ? formatParamValue(paramsB[key]) : EMPTY
    let kind: HyperparamChangeKind = 'unchanged'
    if (!hasA && hasB) kind = 'added'
    else if (hasA && !hasB) kind = 'removed'
    else if (valA !== valB) kind = 'changed'
    return { key, valueA: valA, valueB: valB, kind }
  })
}

export interface FeatureRankShiftRow {
  feature: string
  rankA: number | null
  rankB: number | null
  /** Positive means moved up in rank from A to B; `null` when new or dropped. */
  rankShift: number | null
  importanceA: number
  importanceB: number
}

/** Top-N union of feature importances across two models with rank-shift badges. */
export function diffFeatureImportances(
  modelA: Pick<SystemModel, 'feature_importance'>,
  modelB: Pick<SystemModel, 'feature_importance'>,
  limit = 8,
): FeatureRankShiftRow[] {
  const listA = modelA.feature_importance ?? []
  const listB = modelB.feature_importance ?? []
  const mapA = new Map(listA.map((item, idx) => [item.name, { rank: idx + 1, value: item.importance }]))
  const mapB = new Map(listB.map((item, idx) => [item.name, { rank: idx + 1, value: item.importance }]))

  const union = new Set<string>()
  for (const item of listB.slice(0, limit)) union.add(item.name)
  for (const item of listA.slice(0, limit)) union.add(item.name)

  return [...union]
    .map((feature): FeatureRankShiftRow => {
      const a = mapA.get(feature)
      const b = mapB.get(feature)
      const rankA = a?.rank ?? null
      const rankB = b?.rank ?? null
      const rankShift = rankA !== null && rankB !== null ? rankA - rankB : null
      return {
        feature,
        rankA,
        rankB,
        rankShift,
        importanceA: a?.value ?? 0,
        importanceB: b?.value ?? 0,
      }
    })
    .sort((a, b) => Math.max(Math.abs(b.importanceB), Math.abs(b.importanceA)) - Math.max(Math.abs(a.importanceB), Math.abs(a.importanceA)))
    .slice(0, limit)
}

/** Exact read-only CLI command matching `scripts/promote_model.py` flags. */
export function buildPromoteCliCommand(
  model: Pick<SystemModel, 'name' | 'target' | 'horizon_hours' | 'stage'>,
  verdict?: PromotionVerdict,
): string {
  const target = targetOf(model)
  const prefix = target === 'rain' ? 'rain_prediction_' : 'temp_prediction_'
  const horizon = model.horizon_hours > 0 ? model.horizon_hours : 1
  if (model.stage === 'production') {
    return `python scripts/promote_model.py --model-name ${prefix} --horizon ${horizon} --rollback --dry-run`
  }
  if (model.stage === 'superseded') {
    return `python scripts/promote_model.py --model-name ${prefix} --horizon ${horizon} --rollback`
  }
  if (verdict === 'EN ESPERA') {
    return `python scripts/promote_model.py --model-name ${prefix} --horizon ${horizon} --force --reason "Auditoria manual"`
  }
  return `python scripts/promote_model.py --model-name ${prefix} --horizon ${horizon} --dry-run`
}
