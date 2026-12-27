import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { FeatureDriftChart } from '@/features/system/components/FeatureDriftChart'
import { ObservabilityPanel } from '@/features/system/components/ObservabilityPanel'
import type { SystemModel } from '@/features/system/queries'

const RAIN_MODEL: SystemModel = {
  name: 'rain_prediction_3h_RandomForestClassifier',
  version: '20261217_023500',
  target: 'rain',
  horizon_hours: 3,
  created_at: '2026-12-17T02:35:00Z',
  stage: 'production',
  model_type: 'RandomForestClassifier',
  artifact_format: 'joblib-v1',
  metrics: {
    brier: 0.048,
    auc_roc: 0.91,
    skill_score: 0.34,
    skill_reference: 'climatology_brier',
    ece: 0.017,
    log_loss: 0.168,
    n_test: 1200,
  },
  split: null,
  interval: null,
  diagnostics: {
    by_city: [],
    by_hour_of_day: [{ label: '14', n: 120, rmse: null, mae: null, bias: null, brier: 0.052 }],
    by_rain_bucket: [
      { label: 'dry', n: 900, rmse: null, mae: null, bias: null, brier: 0.018 },
      { label: 'moderate', n: 110, rmse: null, mae: null, bias: null, brier: 0.14 },
    ],
    drift_psi: { pressure_delta_3h: 0.27 },
    drift_details: {},
    calibration_curve: [],
  },
  drift_psi_max: 0.27,
  commit: 'abc1234',
  feature_importance: [],
  importance_method: null,
  params: null,
  data_snapshot: { rows: 60480, from: '2026-06-01T00:00:00Z', to: '2026-12-17T00:00:00Z', cities: 14, feature_count: 46 },
  lineage: { artifact_sha256: 'abc123456789', artifact_bytes: 320000, training_duration_seconds: 18.4 },
  promotion: null,
  promoted_at: null,
  promoted_by: null,
  superseded_at: null,
  superseded_via: null,
  calibration: {
    method: 'isotonic',
    ece: 0.017,
    log_loss: 0.168,
    brier_uncalibrated: 0.059,
    mean_width: null,
    reliability_bins: [
      { bin_mid: 0.05, mean_pred: 0.04, frac_pos: 0.038, n: 5400 },
      { bin_mid: 0.35, mean_pred: 0.36, frac_pos: 0.34, n: 410 },
      { bin_mid: 0.75, mean_pred: 0.75, frac_pos: 0.74, n: 240 },
    ],
  },
}

const TEMP_MODEL: SystemModel = {
  ...RAIN_MODEL,
  name: 'temp_prediction_6h_HistGradientBoostingRegressor',
  target: 'temperature',
  horizon_hours: 6,
  model_type: 'HistGradientBoostingRegressor',
  metrics: {
    rmse: 1.42,
    mae: 1.05,
    skill_score: 0.49,
    skill_reference: 'persistence_rmse',
    coverage: 0.81,
    n_test: 1200,
  },
  interval: { level: 0.8, test_coverage: 0.81, mean_width: 2.16 },
  diagnostics: {
    by_city: [],
    by_hour_of_day: [
      { label: '0', n: 80, rmse: 1.1, mae: 0.82, bias: -0.04, brier: null },
      { label: '15', n: 80, rmse: 1.6, mae: 1.24, bias: 0.18, brier: null },
    ],
    by_rain_bucket: [
      { label: 'dry', n: 900, rmse: 1.32, mae: 0.98, bias: 0.02, brier: null },
      { label: 'heavy', n: 45, rmse: 2.01, mae: 1.56, bias: -0.35, brier: null },
    ],
    drift_psi: { pressure_delta_3h: 0.27, temperature: 0.14 },
    drift_details: {},
    calibration_curve: [],
  },
  calibration: null,
}

vi.mock('@/api/queries', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@/api/queries')>()
  return {
    ...actual,
    useCities: () => ({
      data: [{ name: 'Madrid', country: 'ES', latitude: 40.42, longitude: -3.7 }],
    }),
    useWeatherQuality: () => ({
      data: {
        generated_at: '2026-12-17T10:00:00Z',
        days: 7,
        cities: [
          {
            city: 'Madrid',
            expected_hours: 168,
            observed_hours: 166,
            completeness: 0.988,
            max_gap_hours: 2,
            null_rate: 0.004,
            last_observed_at: '2026-12-17T09:00:00Z',
            age_hours: 1,
            status: 'ok' as const,
          },
        ],
      },
      isLoading: false,
      isError: false,
      error: null,
      refetch: vi.fn(),
    }),
  }
})

vi.mock('@/features/system/queries', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@/features/system/queries')>()
  return {
    ...actual,
    useModels: () => ({
      data: { count: 2, models: [TEMP_MODEL, RAIN_MODEL] },
      isLoading: false,
      isError: false,
      error: null,
    }),
    useModelsFull: () => ({
      data: { count: 2, models: [TEMP_MODEL, RAIN_MODEL] },
      isLoading: false,
      isError: false,
      error: null,
    }),
    useServiceMetrics: () => ({
      data: {
        started_at: '2026-12-17T08:00:00Z',
        uptime_seconds: 7200,
        requests: {
          total: 320,
          by_status_class: { '2xx': 320 },
          errors_5xx: 0,
          cache_hits: 280,
          cache_misses: 40,
          cache_hit_rate: 0.875,
        },
        routes: [],
        slo: { latency_p95_ms_target: 2000, p95_ms: 140, p50_ms: 35, p99_ms: 280, met: true },
        database: { indexes: { ok: true, error: null } },
        cache: null,
        upstreams: { aemet: { state: 'closed', consecutive_failures: 0, retry_after_seconds: 0 } },
      },
      isLoading: false,
      isError: false,
      error: null,
      refetch: vi.fn(),
    }),
    useModelsVerification: () => ({
      data: {
        generated_at: '2026-12-17T10:00:00Z',
        window_end: '2026-12-17T09:00:00Z',
        days: 30,
        horizon_hours: null,
        city: null,
        overall: {
          horizon_hours: 0,
          window_label: '30d',
          n: 1200,
          mae: 1.04,
          rmse: 1.38,
          bias: 0.02,
          persistence_mae: 1.72,
          skill: 0.4,
          interval_n: 1200,
          coverage: 0.804,
          interval_level: 0.8,
          mean_width: 2.16,
          rain_n: 1200,
          rain_brier: 0.049,
          rain_skill: 0.31,
          latest_target_at: '2026-12-17T09:00:00Z',
        },
        horizons: [
          {
            horizon_hours: 6,
            window_label: '30d',
            n: 400,
            mae: 1.04,
            rmse: 1.38,
            bias: 0.02,
            persistence_mae: 1.72,
            skill: 0.4,
            interval_n: 400,
            coverage: 0.81,
            interval_level: 0.8,
            mean_width: 2.16,
            rain_n: 400,
            rain_brier: 0.049,
            rain_skill: 0.31,
            latest_target_at: '2026-12-17T09:00:00Z',
          },
        ],
        by_city: [],
        recent_trend: [
          { date: '2026-12-16', n_samples: 110, mae: 1.01, rmse: 1.3, bias: 0, interval_coverage: 0.8 },
          { date: '2026-12-17', n_samples: 120, mae: 1.05, rmse: 1.4, bias: 0.03, interval_coverage: 0.82 },
        ],
      },
      isLoading: false,
      isError: false,
      error: null,
    }),
    useModelsShadow: () => ({
      data: { count: 0, updated_at: null, summary: null, pairs: [] },
      isLoading: false,
      isError: false,
      error: null,
    }),
    useModelsDrift: () => ({
      data: {
        generated_at: '2026-12-17T09:45:00Z',
        window_days: 7,
        status: 'drift',
        max_psi: 0.27,
        has_live_report: true,
        features: [
          {
            feature: 'pressure_delta_3h',
            psi: 0.27,
            ks_stat: 0.19,
            ks_pvalue: 0.002,
            wasserstein: 2.4,
            status: 'drift',
            source: 'live',
          },
          {
            feature: 'temperature',
            psi: 0.08,
            ks_stat: 0.05,
            ks_pvalue: 0.41,
            wasserstein: 0.6,
            status: 'ok',
            source: 'live',
          },
        ],
        production_models: [],
      },
      isLoading: false,
      isError: false,
      error: null,
    }),
  }
})

describe('ObservabilityPanel', () => {
  beforeEach(() => {
    localStorage.clear()
  })

  it('renders 7-node Pipeline DAG, calibration SVG, conformal coverage, drift, diurnal slices and plain Spanish copy', async () => {
    const user = userEvent.setup()
    render(
      <MemoryRouter>
        <ObservabilityPanel />
      </MemoryRouter>,
    )

    /* Zero banned jargon terms anywhere in Tab 2. */
    expect(screen.queryByText(/\bSLO\b/)).toBeNull()
    expect(screen.queryByText(/frescura/i)).toBeNull()
    expect(screen.queryByText(/completitud/i)).toBeNull()

    /* Click node 3 ("Variables") in the 7-node Pipeline DAG to inspect its guarantees. */
    const dag = screen.getByRole('list', { name: 'Etapas del flujo de datos MLOps' })
    expect(dag.className).toContain('lg:grid-cols-7')
    expect(dag.className).not.toContain('min-w-')
    expect(dag.parentElement?.className).not.toContain('overflow-x-auto')
    expect(within(dag).getAllByRole('listitem')).toHaveLength(7)
    /* Node 1 ("Fuentes") shows Open-Meteo + AEMET once (subtitle) without duplicating it as metric. */
    const fuentesButton = within(dag).getByRole('button', { name: /Fuentes/ })
    expect(fuentesButton.textContent?.match(/Open-Meteo \+ AEMET/g)).toHaveLength(1)
    expect(fuentesButton).toHaveTextContent('2 fuentes activas')
    await user.click(within(dag).getByRole('button', { name: /Variables/ }))
    expect(
      screen.getByRole('region', { name: 'Detalle de etapa Variables' }),
    ).toBeInTheDocument()
    expect(screen.getByText(/merge_asof \(tolerancia/)).toBeInTheDocument()

    /* Calibration SVG + Conformal coverage sparkline present. */
    expect(screen.getByText('Calibración de lluvia')).toBeInTheDocument()
    expect(screen.getByText('ECE 0,02')).toBeInTheDocument()
    expect(screen.getByText('Cobertura de intervalos 80 %')).toBeInTheDocument()
    expect(screen.getByText('80,4%')).toBeInTheDocument()

    /* Drift summary ribbon + toggle to rain-regime slice table. */
    expect(screen.getByText('1 en deriva')).toBeInTheDocument()
    await user.click(screen.getByRole('radio', { name: 'Por lluvia' }))
    expect(screen.getByText('Seco (0 mm)')).toBeInTheDocument()
    expect(screen.getByText('Lluvia fuerte')).toBeInTheDocument()

    /* Section customizer hides and restores a band. */
    const customizer = screen.getByRole('group', { name: 'Personalizar vista' })
    await user.click(within(customizer).getByRole('button', { name: 'Flujo de datos' }))
    expect(screen.queryByRole('list', { name: 'Etapas del flujo de datos MLOps' })).toBeNull()
    await user.click(within(customizer).getByRole('button', { name: 'Restablecer' }))
    expect(screen.getByRole('list', { name: 'Etapas del flujo de datos MLOps' })).toBeInTheDocument()
  })

  it('translates Open-Meteo drift feature keys into plain Spanish labels in FeatureDriftChart', () => {
    render(
      <FeatureDriftChart
        modelDriftPsi={{
          surface_pressure: 0.28,
          wind_speed_10m: 0.16,
          relative_humidity_2m: 0.12,
          temperature_2m: 0.08,
          wind_direction_10m: 0.04,
        }}
        liveDrift={null}
      />,
    )

    expect(screen.getByText('Presión superficial')).toBeInTheDocument()
    expect(screen.getByText('Velocidad del viento (10 m)')).toBeInTheDocument()
    expect(screen.getByText('Humedad relativa (2 m)')).toBeInTheDocument()
    expect(screen.getByText('Temperatura (2 m)')).toBeInTheDocument()
    expect(screen.getByText('Dirección del viento (10 m)')).toBeInTheDocument()
  })
})
