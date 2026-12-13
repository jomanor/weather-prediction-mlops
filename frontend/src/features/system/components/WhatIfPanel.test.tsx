import type { UseQueryResult } from '@tanstack/react-query'
import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { ModelsResponse } from '@/api/schemas'
import { useModelsFull } from '@/features/system/queries'
import { WhatIfPanel } from '@/features/system/components/WhatIfPanel'
import { StationSelectionProvider } from '@/hooks/useStationSelection'

vi.mock('@/features/system/queries', () => ({ useModelsFull: vi.fn() }))
const citiesQuery = vi.hoisted(() => ({
  value: {
    data: [
      { name: 'Madrid', latitude: 40.4, longitude: -3.7, country: 'ES' },
      { name: 'Alicante', latitude: 38.3, longitude: -0.5, country: 'ES' },
    ],
    isError: false,
  },
}))

vi.mock('@/api/queries', () => ({ useCities: () => citiesQuery.value }))

const mocked = vi.mocked(useModelsFull)

function slice(label: string, n: number, values: Record<string, number | null>) {
  return { label, n, rmse: null, mae: null, bias: null, brier: null, ...values }
}

const MODELS = [
  {
    name: 'temp_prediction_1h_GradientBoostedTrees',
    version: 'v2',
    target: 'temperature',
    horizon_hours: 1,
    created_at: '2026-12-01T10:00:00Z',
    metrics: {
      mae: 1.12,
      rmse: 1.44,
      skill_score: 0.53,
      skill_reference: 'persistence_rmse',
      auc_roc: null,
    },
    diagnostics: {
      by_city: [
        slice('Madrid', 24, { mae: 1, rmse: 1.2, bias: -0.1 }),
        slice('Alicante', 0, {}),
      ],
      by_hour_of_day: [slice('0', 10, { mae: 1.1, rmse: 1.3 }), slice('9', 8, { mae: 0.9 })],
      by_rain_bucket: [],
      drift_psi: { temperature: 0.08 },
    },
    stage: 'production',
  },
  {
    name: 'temp_prediction_1h_HistGradientBoosting',
    version: 'v1',
    target: 'temperature',
    horizon_hours: 1,
    created_at: '2026-11-01T10:00:00Z',
    metrics: { mae: null, rmse: null, skill_score: null, skill_reference: null, auc_roc: null },
    diagnostics: { by_city: [], by_hour_of_day: [], by_rain_bucket: [], drift_psi: {} },
    stage: 'staging',
  },
  {
    name: 'temp_prediction_3h_ElasticNet',
    version: 'v1',
    target: 'temperature',
    horizon_hours: 3,
    created_at: '2026-12-02T10:00:00Z',
    metrics: {
      mae: 1.71,
      rmse: 2.02,
      skill_score: -0.04,
      skill_reference: 'persistence_rmse',
      auc_roc: null,
    },
    diagnostics: { by_city: [], by_hour_of_day: [], by_rain_bucket: [], drift_psi: {} },
    stage: 'production',
  },
  {
    name: 'rain_prediction_1h_RandomForest',
    version: 'v1',
    target: 'rain',
    horizon_hours: 1,
    created_at: '2026-12-03T10:00:00Z',
    metrics: {
      mae: null,
      rmse: null,
      brier: 0.12,
      skill_score: 0.22,
      skill_reference: 'climatology_brier',
      auc_roc: 0.84,
    },
    diagnostics: {
      by_city: [slice('Madrid', 24, { brier: 0.1 })],
      by_hour_of_day: [slice('0', 10, { brier: 0.11 })],
      by_rain_bucket: [],
      drift_psi: { temperature: 0.05 },
    },
    stage: 'production',
  },
  {
    name: 'rain_prediction_1h_ElasticNet',
    version: 'v0',
    target: 'rain',
    horizon_hours: 1,
    created_at: '2026-10-01T10:00:00Z',
    metrics: { brier: null, skill_score: null, skill_reference: null, auc_roc: null },
    diagnostics: { by_city: [], by_hour_of_day: [], by_rain_bucket: [], drift_psi: {} },
    stage: 'staging',
  },
]

function mockRegistry(models: unknown[] = MODELS) {
  mocked.mockReturnValue({
    data: { count: models.length, models },
    isLoading: false,
    isError: false,
    isFetching: false,
    error: null,
    refetch: vi.fn(),
  } as unknown as UseQueryResult<ModelsResponse, Error>)
}

function renderPanel(entry = '/sistema?tab=simulador') {
  return render(
    <MemoryRouter initialEntries={[entry]}>
      <StationSelectionProvider>
        <WhatIfPanel />
      </StationSelectionProvider>
    </MemoryRouter>,
  )
}

function candidateTable() {
  return within(screen.getByRole('table', { name: 'Candidatos del hueco' }))
}

describe('WhatIfPanel slot selection', () => {
  beforeEach(() => {
    mocked.mockReset()
    mockRegistry()
  })

  it('lists only the candidates of the selected target and horizon', () => {
    renderPanel()

    expect(candidateTable().getByText('GradientBoostedTrees')).toBeInTheDocument()
    expect(candidateTable().getByText('HistGradientBoosting')).toBeInTheDocument()
    expect(candidateTable().queryByText('ElasticNet')).not.toBeInTheDocument()
    expect(candidateTable().queryByText('RandomForest')).not.toBeInTheDocument()
  })

  it('switches the shown rows when the horizon changes', async () => {
    const user = userEvent.setup()
    renderPanel()

    await user.click(screen.getByRole('radio', { name: '3 h' }))

    expect(candidateTable().getByText('ElasticNet')).toBeInTheDocument()
    expect(candidateTable().queryByText('GradientBoostedTrees')).not.toBeInTheDocument()
    expect(
      screen.getByText(/Un único candidato en este hueco/),
    ).toBeInTheDocument()
  })

  it('switches target and falls back to that target’s horizons', async () => {
    const user = userEvent.setup()
    renderPanel()

    await user.click(screen.getByRole('radio', { name: '3 h' }))
    await user.click(screen.getByRole('radio', { name: 'Lluvia' }))

    expect(candidateTable().getByText('RandomForest')).toBeInTheDocument()
    expect(candidateTable().queryByText('GradientBoostedTrees')).not.toBeInTheDocument()
    expect(candidateTable().getByText('referencia no registrada')).toBeInTheDocument()
    expect(screen.getByRole('radio', { name: '1 h' })).toBeChecked()
  })

  it('explains a legacy artefact with no skill reference', () => {
    renderPanel()

    expect(candidateTable().getByText('referencia no registrada')).toBeInTheDocument()
    expect(candidateTable().getByText(/GradientBoostedTrees/)).toBeInTheDocument()
  })

  it('marks the selected city in the stored per-city diagnostics', async () => {
    const user = userEvent.setup()
    renderPanel()

    const table = within(screen.getByRole('table', { name: 'Diagnóstico por ciudad' }))
    expect(within(table.getByText('Madrid').closest('tr')!).getByText('selección')).toBeInTheDocument()

    await user.selectOptions(screen.getByLabelText('Ciudad'), 'Alicante')

    expect(
      within(table.getByText('Alicante').closest('tr')!).getByText('selección'),
    ).toBeInTheDocument()
    expect(within(table.getByText('Madrid').closest('tr')!).queryByText('selección')).toBeNull()
  })

  it('says the city list failed instead of showing an empty select', () => {
    citiesQuery.value = { data: undefined, isError: true } as never
    renderPanel()

    expect(screen.getByText('No se pudieron cargar las ciudades.')).toBeInTheDocument()
    expect(screen.getByLabelText('Ciudad')).toBeDisabled()
  })

  it('shows a dash instead of inventing a missing AUC', async () => {
    const user = userEvent.setup()
    renderPanel()

    await user.click(screen.getByRole('radio', { name: 'Lluvia' }))

    expect(candidateTable().getByText('0,84')).toBeInTheDocument()
    expect(
      candidateTable().getAllByTitle('El registro no guardó AUC ROC para este artefacto').length,
    ).toBeGreaterThan(0)
  })
})
