import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'

import { HorizonDecayChart } from '@/features/system/components/HorizonDecayChart'
import type { ModelsVerification, SystemModel } from '@/features/system/queries'

function makeProdModel(target: 'temperature' | 'rain', horizon: number, value: number): SystemModel {
  return {
    name: `${target === 'rain' ? 'rain' : 'temp'}_prediction_${horizon}h_HistGradientBoosting`,
    version: '20261217_023500',
    target,
    horizon_hours: horizon,
    created_at: '2026-12-17T02:35:00Z',
    stage: 'production',
    model_type: 'HistGradientBoosting',
    artifact_format: 'joblib-v1',
    metrics:
      target === 'temperature'
        ? { mae: value, rmse: value * 1.25, skill_score: 0.55 - horizon * 0.01, persistence_rmse: value * 1.8 }
        : { brier: value, auc_roc: 0.92 - horizon * 0.004, persistence_brier: value * 1.5, skill_score: 0.34 },
    split: null,
    interval: null,
    diagnostics: {
      by_city: [],
      by_hour_of_day: [],
      by_rain_bucket: [],
      drift_psi: {},
      drift_details: {},
      calibration_curve: [],
    },
    drift_psi_max: 0.07,
    commit: 'abc123',
    feature_importance: [],
    importance_method: null,
    params: null,
    data_snapshot: null,
    lineage: null,
    promotion: null,
    promoted_at: null,
    promoted_by: null,
    superseded_at: null,
    superseded_via: null,
    calibration: null,
  }
}

const MODELS: SystemModel[] = [
  makeProdModel('temperature', 1, 0.72),
  makeProdModel('temperature', 6, 1.12),
  makeProdModel('temperature', 24, 1.68),
  makeProdModel('rain', 1, 0.032),
  makeProdModel('rain', 6, 0.056),
  makeProdModel('rain', 24, 0.088),
]

const VERIFICATION: ModelsVerification = {
  generated_at: '2026-12-17T10:00:00Z',
  window_end: '2026-12-17T09:00:00Z',
  days: 30,
  horizon_hours: null,
  city: null,
  overall: null,
  by_city: [],
  recent_trend: [],
  horizons: [
    {
      horizon_hours: 1,
      window_label: '30d',
      n: 600,
      mae: 0.76,
      rmse: 0.98,
      bias: 0.01,
      persistence_mae: 1.24,
      skill: 0.39,
      interval_n: 600,
      coverage: 0.82,
      interval_level: 0.8,
      mean_width: 1.9,
      rain_n: 600,
      rain_brier: 0.035,
      rain_skill: 0.34,
      latest_target_at: '2026-12-17T09:00:00Z',
    },
    {
      horizon_hours: 6,
      window_label: '30d',
      n: 580,
      mae: 1.18,
      rmse: 1.48,
      bias: 0.02,
      persistence_mae: 1.95,
      skill: 0.39,
      interval_n: 580,
      coverage: 0.8,
      interval_level: 0.8,
      mean_width: 2.3,
      rain_n: 580,
      rain_brier: 0.06,
      rain_skill: 0.29,
      latest_target_at: '2026-12-17T09:00:00Z',
    },
  ],
}

describe('HorizonDecayChart', () => {
  it('compares live verified error against offline test and baseline across horizons and switches metrics cleanly', async () => {
    const user = userEvent.setup()
    render(<HorizonDecayChart models={MODELS} verification={VERIFICATION} />)

    expect(screen.getByText('Evolución del error y habilidad por horizonte')).toBeInTheDocument()
    expect(screen.getByText('580 verificaciones reales')).toBeInTheDocument()
    expect(screen.getByText('1,18 °C')).toBeInTheDocument()

    /* Switch inspected horizon to +1 h via keyboard-accessible pill. */
    await user.click(screen.getByRole('button', { name: '+1 h' }))
    expect(screen.getByText('600 verificaciones reales')).toBeInTheDocument()
    expect(screen.getByText('0,76 °C')).toBeInTheDocument()

    /* Switch metric mode to Lluvia · Brier / AUC. */
    await user.click(screen.getByRole('radio', { name: 'Lluvia · Brier / AUC' }))
    expect(screen.getByText(/AUC ROC:/)).toBeInTheDocument()
    expect(screen.getByText('0,92')).toBeInTheDocument()
  })
})
