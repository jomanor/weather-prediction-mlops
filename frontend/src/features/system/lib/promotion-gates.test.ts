import { describe, expect, it } from 'vitest'

import {
  buildPromoteCliCommand,
  diffFeatureImportances,
  diffHyperparams,
  evaluatePromotionGates,
} from '@/features/system/lib/promotion-gates'
import type { ShadowPair, SystemModel } from '@/features/system/queries'

function makeModel(overrides: Partial<SystemModel> = {}): SystemModel {
  return {
    name: 'temp_prediction_6h_HistGradientBoostingRegressor',
    version: '20261217_023500',
    target: 'temperature',
    horizon_hours: 6,
    created_at: '2026-12-17T02:35:00Z',
    stage: 'staging',
    model_type: 'HistGradientBoostingRegressor',
    artifact_format: 'joblib-v1',
    metrics: {
      rmse: 1.38,
      mae: 1.02,
      r2: 0.89,
      skill_score: 0.52,
      skill_reference: 'persistence_rmse',
      coverage: 0.81,
      n_test: 1200,
    },
    split: null,
    interval: { level: 0.8, test_coverage: 0.81, mean_width: 2.1 },
    diagnostics: {
      by_city: [],
      by_hour_of_day: [],
      by_rain_bucket: [],
      drift_psi: {},
      drift_details: {},
      calibration_curve: [],
    },
    drift_psi_max: 0.08,
    commit: 'abc123def456',
    feature_importance: [
      { name: 'pressure_change_3h', importance: 0.34 },
      { name: 'temperature', importance: 0.29 },
      { name: 'humidity', importance: 0.14 },
    ],
    importance_method: 'permutation',
    params: { max_depth: 6, learning_rate: 0.05, l2_regularization: 0.1 },
    data_snapshot: null,
    lineage: {
      artifact_sha256: 'a1b2c3d4e5f67890abcd',
      artifact_bytes: 512000,
    },
    promotion: null,
    promoted_at: null,
    promoted_by: null,
    superseded_at: null,
    superseded_via: null,
    calibration: null,
    ...overrides,
  }
}

describe('evaluatePromotionGates', () => {
  it('returns APROBADO when all 6 required gates pass and includes shadow advisory when present', () => {
    const champion = makeModel({
      version: '20261216_023500',
      stage: 'production',
      metrics: { rmse: 1.44, mae: 1.09, skill_score: 0.5, skill_reference: 'persistence_rmse', n_test: 1200 },
    })
    const challenger = makeModel()
    const shadow: ShadowPair = {
      target: 'temperature',
      horizon_hours: 6,
      production_model_name: champion.name,
      production_model_version: champion.version,
      shadow_model_name: challenger.name,
      shadow_model_version: challenger.version,
      n_samples: 42,
      temp_abs_delta_mean: 0.18,
      temp_abs_delta_max: 0.49,
      rain_prob_delta_mean: null,
      rain_disagreement_rate: null,
      last_source_timestamp: null,
      updated_at: null,
    }

    const result = evaluatePromotionGates(challenger, champion, shadow)
    expect(result.verdict).toBe('APROBADO')
    expect(result.passedCount).toBe(6)
    expect(result.requiredCount).toBe(6)
    expect(result.gates).toHaveLength(7)
    expect(result.gates.find((g) => g.id === 'shadow_disagreement')?.tier).toBe('advisory')
  })

  it('returns EN ESPERA when quality gates fail (interval coverage & beats incumbent)', () => {
    const champion = makeModel({
      version: '20261216_023500',
      stage: 'production',
      horizon_hours: 24,
      metrics: { rmse: 2.16, skill_score: 0.35, skill_reference: 'persistence_rmse', n_test: 1000 },
    })
    const weakChallenger = makeModel({
      name: 'temp_prediction_24h_ElasticNet',
      horizon_hours: 24,
      metrics: {
        rmse: 2.38,
        skill_score: 0.25,
        skill_reference: 'persistence_rmse',
        coverage: 0.65,
        n_test: 1000,
      },
      interval: { level: 0.8, test_coverage: 0.65 },
    })

    const result = evaluatePromotionGates(weakChallenger, champion)
    expect(result.verdict).toBe('EN ESPERA')
    expect(result.hardFailed).toBe(false)
    expect(result.qualityFailed).toBe(true)
    expect(result.gates.find((g) => g.id === 'interval_calibration')?.passed).toBe(false)
    expect(result.gates.find((g) => g.id === 'beats_incumbent')?.passed).toBe(false)
  })

  it('returns BLOQUEADO when a hard gate fails (incompatible format or missing SHA-256)', () => {
    const broken = makeModel({ artifact_format: 'pickle-v0', lineage: null })
    const result = evaluatePromotionGates(broken, null)
    expect(result.verdict).toBe('BLOQUEADO')
    expect(result.hardFailed).toBe(true)
    expect(result.gates.find((g) => g.id === 'artifact_format')?.passed).toBe(false)
    expect(result.gates.find((g) => g.id === 'artifact_integrity')?.passed).toBe(false)
  })

  it('treats rain probability calibration (ECE) as advisory while enforcing Brier comparison', () => {
    const rainChamp = makeModel({
      name: 'rain_prediction_3h_LogisticRegression',
      target: 'rain',
      horizon_hours: 3,
      stage: 'production',
      metrics: { brier: 0.068, skill_score: 0.24, skill_reference: 'climatology_brier', n_test: 800 },
    })
    const rainChallenger = makeModel({
      name: 'rain_prediction_3h_RandomForestClassifier',
      target: 'rain',
      horizon_hours: 3,
      stage: 'staging',
      metrics: {
        brier: 0.061,
        skill_score: 0.31,
        skill_reference: 'climatology_brier',
        ece: 0.07,
        n_test: 800,
      },
    })

    const result = evaluatePromotionGates(rainChallenger, rainChamp)
    expect(result.verdict).toBe('APROBADO')
    const eceGate = result.gates.find((g) => g.id === 'probability_calibration')
    expect(eceGate?.tier).toBe('advisory')
    expect(eceGate?.passed).toBe(false)
  })
})

describe('diffHyperparams, diffFeatureImportances and CLI command builder', () => {
  it('classifies added, removed, changed and unchanged hyperparameters', () => {
    const rows = diffHyperparams(
      { params: { alpha: 0.1, max_depth: 5, old_flag: true } },
      { params: { alpha: 0.1, max_depth: 8, new_flag: 'auto' } },
    )
    expect(rows.find((r) => r.key === 'alpha')?.kind).toBe('unchanged')
    expect(rows.find((r) => r.key === 'max_depth')?.kind).toBe('changed')
    expect(rows.find((r) => r.key === 'old_flag')?.kind).toBe('removed')
    expect(rows.find((r) => r.key === 'new_flag')?.kind).toBe('added')
  })

  it('computes feature importance rank shifts accurately', () => {
    const rows = diffFeatureImportances(
      {
        feature_importance: [
          { name: 'temperature', importance: 0.5 },
          { name: 'humidity', importance: 0.3 },
          { name: 'pressure', importance: 0.1 },
        ],
      },
      {
        feature_importance: [
          { name: 'pressure', importance: 0.45 },
          { name: 'temperature', importance: 0.4 },
          { name: 'wind_speed', importance: 0.2 },
        ],
      },
    )
    const pressure = rows.find((r) => r.feature === 'pressure')
    expect(pressure?.rankShift).toBe(2) // moved from #3 to #1
    const wind = rows.find((r) => r.feature === 'wind_speed')
    expect(wind?.rankA).toBeNull()
    expect(wind?.rankB).toBe(3)
  })

  it('builds exact promote_model.py commands for staging PASS, staging EN ESPERA, and rollback', () => {
    const stagingTemp = makeModel({ target: 'temperature', horizon_hours: 6, stage: 'staging' })
    expect(buildPromoteCliCommand(stagingTemp, 'APROBADO')).toBe(
      'python scripts/promote_model.py --model-name temp_prediction_ --horizon 6 --dry-run',
    )
    expect(buildPromoteCliCommand(stagingTemp, 'EN ESPERA')).toContain('--force --reason')

    const prodRain = makeModel({
      name: 'rain_prediction_3h_RandomForest',
      target: 'rain',
      horizon_hours: 3,
      stage: 'production',
    })
    expect(buildPromoteCliCommand(prodRain)).toBe(
      'python scripts/promote_model.py --model-name rain_prediction_ --horizon 3 --rollback --dry-run',
    )
  })
})
