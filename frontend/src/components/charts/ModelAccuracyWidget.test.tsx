import { render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { beforeEach, describe, expect, it } from 'vitest'

import { PreferencesProvider } from '@/app/preferences'
import type {
  ExtendedBenchmarkSummary,
  ModelAccuracyVerification,
} from '@/components/charts/climate-queries'
import { ModelAccuracyWidget } from '@/components/charts/ModelAccuracyWidget'

const VERIFICATION: ModelAccuracyVerification = {
  generated_at: '2026-12-17T10:00:00Z',
  days: 30,
  overall: {
    horizon_hours: 0,
    n: 1420,
    mae: 0.82,
    rmse: 1.09,
    bias: -0.05,
    persistence_mae: 1.39,
    skill: 0.41,
    interval_n: 1420,
    coverage: 0.81,
    interval_level: 0.8,
    mean_width: 2.3,
    rain_n: 1420,
    rain_brier: 0.07,
    rain_skill: 0.26,
    rain_hit_rate: 0.88,
  },
  horizons: [
    {
      horizon_hours: 1,
      n: 300,
      mae: 0.54,
      rmse: 0.72,
      bias: 0.01,
      persistence_mae: 0.92,
      skill: 0.41,
      interval_n: 300,
      coverage: 0.82,
      interval_level: 0.8,
      mean_width: 1.6,
      rain_n: 300,
      rain_brier: 0.05,
      rain_skill: 0.31,
      rain_hit_rate: 0.91,
    },
    {
      horizon_hours: 24,
      n: 280,
      mae: 1.24,
      rmse: 1.62,
      bias: -0.08,
      persistence_mae: 1.98,
      skill: 0.37,
      interval_n: 280,
      coverage: 0.79,
      interval_level: 0.8,
      mean_width: 3.1,
      rain_n: 280,
      rain_brier: 0.11,
      rain_skill: 0.19,
      rain_hit_rate: 0.82,
    },
  ],
}

const BENCHMARK_FALLBACK: ExtendedBenchmarkSummary = {
  generated_at: '2026-12-17T10:00:00Z',
  aemet_configured: true,
  rain: {
    n_samples: 400,
    rain_events: 48,
    prevalence: 0.12,
    model_brier: 0.08,
    climatology_brier: 0.11,
    persistence_brier: 0.14,
    brier_skill: 0.27,
    hit_rate: 0.87,
    recall: 0.71,
    false_alarm_rate: 0.08,
    mean_predicted_prob: 0.13,
    auc_roc: 0.89,
  },
  cities: [
    {
      city: 'Madrid',
      n: 200,
      model: { mae: 0.9, rmse: 1.2, bias: 0, n: 200 },
      aemet: { mae: 1.2, rmse: 1.5, bias: 0.1, n: 200 },
    },
  ],
}

beforeEach(() => {
  localStorage.clear()
})

describe('ModelAccuracyWidget', () => {
  it('renders live Temp MAE, 80% coverage, Rain Brier + hit-rate, and the horizon ladder', () => {
    render(
      <MemoryRouter>
        <PreferencesProvider>
          <ModelAccuracyWidget verification={VERIFICATION} days={30} />
        </PreferencesProvider>
      </MemoryRouter>,
    )

    expect(screen.getByText('0,82 °C')).toBeInTheDocument()
    expect(screen.getByText('+41% vs base')).toBeInTheDocument()
    expect(screen.getByText('81%')).toBeInTheDocument()
    expect(screen.getByText('Brier 0,07')).toBeInTheDocument()
    expect(screen.getByText('Tasa de acierto 88%')).toBeInTheDocument()
    expect(screen.getByTestId('ml-accuracy-ladder')).toHaveTextContent('+1 h')
    expect(screen.getByTestId('ml-accuracy-ladder')).toHaveTextContent('+24 h')
    expect(screen.getByText(/1420 predicciones comprobadas|1\.420 predicciones comprobadas/)).toBeInTheDocument()
  })

  it('converts Temp MAE delta cleanly to °F under imperial units', () => {
    localStorage.setItem('meteoml.units', 'imperial')
    render(
      <PreferencesProvider>
        <ModelAccuracyWidget verification={VERIFICATION} days={30} />
      </PreferencesProvider>,
    )

    /* 0.82 * 1.8 = 1.476 -> 1,48 °F */
    expect(screen.getByText('1,48 °F')).toBeInTheDocument()
    expect(screen.queryByText(/°C/)).toBeNull()
  })

  it('falls back gracefully to national Temp + Rain benchmark when verification has 0 rows', () => {
    render(
      <PreferencesProvider>
        <ModelAccuracyWidget verification={null} benchmark={BENCHMARK_FALLBACK} days={30} />
      </PreferencesProvider>,
    )

    expect(screen.getByText('0,90 °C')).toBeInTheDocument()
    expect(screen.getByText('Brier 0,08')).toBeInTheDocument()
    expect(screen.getByText('Tasa de acierto 87%')).toBeInTheDocument()
  })
})
