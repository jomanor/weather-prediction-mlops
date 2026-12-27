import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { PreferencesProvider } from '@/app/preferences'
import { RainBenchmarkSection } from '@/features/system/components/RainBenchmarkSection'
import type {
  HorizonBenchmark,
  HorizonBenchmarkSummary,
  RainBenchmarkMetrics,
  SystemModel,
} from '@/features/system/queries'

const RAIN_METRICS: RainBenchmarkMetrics = {
  n_samples: 48,
  rain_events: 9,
  prevalence: 0.1875,
  model_brier: 0.054,
  climatology_brier: 0.089,
  persistence_brier: 0.095,
  brier_skill: 0.39,
  hit_rate: 0.896,
  recall: 0.778,
  false_alarm_rate: 0.077,
  mean_predicted_prob: 0.19,
  auc_roc: 0.91,
}

const BENCHMARK_WITH_RAIN: HorizonBenchmark = {
  city: 'Madrid',
  hours: 48,
  horizon_hours: 6,
  generated_at: '2026-12-17T10:00:00Z',
  aemet: { available: true, error: null, issued_at: null },
  metrics: {
    model: { mae: 1.1, rmse: 1.4, bias: 0.0, n: 48 },
    aemet: { mae: 1.4, rmse: 1.7, bias: 0.1, n: 48 },
  },
  rain: RAIN_METRICS,
  series: [
    {
      timestamp: '2026-12-17T08:00:00Z',
      observed: 12.0,
      model: 12.2,
      aemet: 11.8,
      residual_model: 0.2,
      residual_aemet: -0.2,
      observed_rain_mm: 0.0,
      observed_will_rain: false,
      model_rain_prob: 0.12,
    },
    {
      timestamp: '2026-12-17T09:00:00Z',
      observed: 11.5,
      model: 11.8,
      aemet: 11.4,
      residual_model: 0.3,
      residual_aemet: -0.1,
      observed_rain_mm: 2.4,
      observed_will_rain: true,
      model_rain_prob: 0.82,
    },
  ],
}

const SUMMARY_WITH_RAIN: HorizonBenchmarkSummary = {
  generated_at: '2026-12-17T10:00:00Z',
  aemet_configured: true,
  horizon_hours: 6,
  rain: RAIN_METRICS,
  cities: [
    {
      city: 'Madrid',
      n: 48,
      model: { mae: 1.1, rmse: 1.4, bias: 0, n: 48 },
      aemet: { mae: 1.4, rmse: 1.7, bias: 0.1, n: 48 },
      rain: RAIN_METRICS,
    },
    {
      city: 'Vigo',
      n: 48,
      model: { mae: 1.0, rmse: 1.3, bias: 0, n: 48 },
      aemet: { mae: 1.3, rmse: 1.6, bias: 0.1, n: 48 },
      rain: { ...RAIN_METRICS, rain_events: 16, model_brier: 0.062, brier_skill: 0.32 },
    },
  ],
}

const RAIN_CHAMPION: SystemModel = {
  name: 'rain_prediction_6h_HistGradientBoostingClassifier',
  version: '20261217_023500',
  target: 'rain',
  horizon_hours: 6,
  created_at: '2026-12-17T02:35:00Z',
  stage: 'production',
  model_type: 'HistGradientBoostingClassifier',
  artifact_format: 'joblib-v1',
  metrics: {
    brier: 0.058,
    skill_score: 0.33,
    auc_roc: 0.88,
    prevalence: 0.14,
    n_test: 900,
  },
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
  drift_psi_max: 0.06,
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

describe('RainBenchmarkSection', () => {
  beforeEach(() => {
    localStorage.clear()
  })

  it('renders plain-Spanish rain KPI cards, dual timeline SVG and selectable station leaderboard', async () => {
    const user = userEvent.setup()
    const onSelectCity = vi.fn()

    render(
      <PreferencesProvider>
        <RainBenchmarkSection
          city="Madrid"
          hours={48}
          horizon={6}
          benchmark={BENCHMARK_WITH_RAIN}
          summary={SUMMARY_WITH_RAIN}
          summaryCities={SUMMARY_WITH_RAIN.cities}
          models={[RAIN_CHAMPION]}
          verification={null}
          onSelectCity={onSelectCity}
        />
      </PreferencesProvider>,
    )

    expect(screen.getByText('Índice Brier')).toBeInTheDocument()
    expect(screen.getByText('Mejora frente a climatología')).toBeInTheDocument()
    expect(screen.getByText('Tasa de acierto')).toBeInTheDocument()
    expect(screen.getByText('Lluvias detectadas')).toBeInTheDocument()
    expect(screen.getByText('Falsas alarmas')).toBeInTheDocument()
    expect(screen.getByText('Discriminación (AUC)')).toBeInTheDocument()
    expect(screen.getByText('89,6%')).toBeInTheDocument()
    expect(screen.getByText('77,8%')).toBeInTheDocument()
    expect(screen.getByText('0,91')).toBeInTheDocument()
    expect(
      screen.getByRole('img', {
        name: /Línea temporal de lluvia observada frente a probabilidad prevista en Madrid/,
      }),
    ).toBeInTheDocument()

    const grid = screen.getByRole('grid', { name: 'Benchmark de lluvia por estación' })
    await user.click(within(grid).getByText('Vigo'))
    expect(onSelectCity).toHaveBeenCalledWith('Vigo')
  })

  it('falls back gracefully to rain champion and verification metrics when backend payload lacks rain block', () => {
    const legacyBenchmark: HorizonBenchmark = {
      ...BENCHMARK_WITH_RAIN,
      rain: null,
      series: [],
    }
    const legacySummary: HorizonBenchmarkSummary = {
      ...SUMMARY_WITH_RAIN,
      rain: null,
      cities: SUMMARY_WITH_RAIN.cities.map((c) => ({ ...c, rain: null })),
    }

    render(
      <PreferencesProvider>
        <RainBenchmarkSection
          city="Madrid"
          hours={48}
          horizon={6}
          benchmark={legacyBenchmark}
          summary={legacySummary}
          summaryCities={legacySummary.cities}
          models={[RAIN_CHAMPION]}
          verification={null}
          onSelectCity={vi.fn()}
        />
      </PreferencesProvider>,
    )

    expect(screen.getByText('Respaldo registro/verificación')).toBeInTheDocument()
    expect(screen.getByText('0,06')).toBeInTheDocument()
    expect(screen.getByText('0,33')).toBeInTheDocument()
    expect(screen.getByText('0,88')).toBeInTheDocument()
  })
})
