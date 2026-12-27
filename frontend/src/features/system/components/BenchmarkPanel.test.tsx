import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { City } from '@/api/schemas'
import { PreferencesProvider } from '@/app/preferences'
import { BenchmarkPanel } from '@/features/system/components/BenchmarkPanel'
import { StationSelectionProvider } from '@/hooks/useStationSelection'

const REGISTRY: City[] = [
  { name: 'Madrid', country: 'ES', latitude: 40.42, longitude: -3.7 },
  { name: 'Sevilla', country: 'ES', latitude: 37.39, longitude: -5.98 },
  { name: 'Pasadena', country: 'US', latitude: 34.15, longitude: -118.14 },
]

const SUMMARY = {
  generated_at: '2026-09-25T12:00:00Z',
  aemet_configured: true,
  horizon_hours: 1,
  cities: [
    { city: 'Madrid', n: 24, model: { mae: 1.1, n: 24 }, aemet: { mae: 1.4, n: 24 } },
    { city: 'Pasadena', n: 24, model: { mae: 2.0, n: 24 }, aemet: { mae: null, n: 0 } },
  ],
}

const BENCHMARK = {
  city: 'Madrid',
  hours: 24,
  horizon_hours: 1,
  generated_at: '2026-09-25T12:00:00Z',
  aemet: { available: true, error: null, issued_at: null },
  series: [],
  metrics: {
    model: { mae: 1.1, rmse: 1.3, bias: -0.1, n: 24 },
    aemet: { mae: 1.4, rmse: 1.7, bias: 0.2, n: 24 },
  },
}

const CHAMPIONS = {
  count: 2,
  models: [
    {
      name: 'temp_prediction_1h_ElasticNet',
      version: 'v1',
      target: 'temperature',
      horizon_hours: 1,
      stage: 'production',
      metrics: { skill_score: 0.45 },
      diagnostics: { by_city: [], by_hour_of_day: [], by_rain_bucket: [], drift_psi: {} },
    },
    {
      name: 'temp_prediction_6h_RandomForestRegressor',
      version: 'v2',
      target: 'temperature',
      horizon_hours: 6,
      stage: 'production',
      metrics: { skill_score: 0.38 },
      diagnostics: { by_city: [], by_hour_of_day: [], by_rain_bucket: [], drift_psi: {} },
    },
  ],
}

const mocks = vi.hoisted(() => ({
  requested: [] as Array<{ city: string; hours: number; horizon: number }>,
  summaryHorizons: [] as number[],
  summary: null as typeof SUMMARY | null,
  benchmarkError: false,
  summaryError: false,
  refetchBenchmark: vi.fn(),
  refetchSummary: vi.fn(),
}))

vi.mock('@/api/queries', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@/api/queries')>()
  return {
    ...actual,
    useCities: () => ({ data: REGISTRY, isError: false, error: null }),
  }
})

vi.mock('@/features/system/queries', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@/features/system/queries')>()
  return {
    ...actual,
    useModels: () => ({ data: CHAMPIONS, isLoading: false, isError: false, error: null }),
    useModelsVerification: () => ({ data: null, isLoading: false, isError: false, error: null }),
    useBenchmark: (city: string, hours = 24, horizon = 1) => {
      mocks.requested.push({ city, hours, horizon })
      if (mocks.benchmarkError) {
        return {
          data: undefined,
          isLoading: false,
          isError: true,
          error: new Error('fallo benchmark'),
          refetch: mocks.refetchBenchmark,
        }
      }
      return {
        data: { ...BENCHMARK, city, hours, horizon_hours: horizon },
        isLoading: false,
        isError: false,
        error: null,
        refetch: mocks.refetchBenchmark,
      }
    },
    useBenchmarkSummaryByHorizon: (horizon = 1) => {
      mocks.summaryHorizons.push(horizon)
      if (mocks.summaryError) {
        return {
          data: undefined,
          isLoading: false,
          isError: true,
          error: new Error('fallo resumen'),
          refetch: mocks.refetchSummary,
        }
      }
      return {
        data: mocks.summary ?? SUMMARY,
        isLoading: false,
        isError: false,
        error: null,
        refetch: mocks.refetchSummary,
      }
    },
  }
})

vi.mock('@/components/charts/BenchmarkChart', () => ({
  BenchmarkChart: () => <p>grafico benchmark</p>,
}))
vi.mock('@/components/charts/ResidualChart', () => ({
  ResidualChart: () => <p>grafico residuo</p>,
}))

function renderPanel(entry = '/sistema?tab=benchmark') {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[entry]}>
        <PreferencesProvider>
          <StationSelectionProvider>
            <BenchmarkPanel />
          </StationSelectionProvider>
        </PreferencesProvider>
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

const options = () => screen.getAllByRole('option').map((option) => option.textContent)

beforeEach(() => {
  mocks.requested.length = 0
  mocks.summaryHorizons.length = 0
  mocks.summary = null
  mocks.benchmarkError = false
  mocks.summaryError = false
  mocks.refetchBenchmark.mockReset()
  mocks.refetchSummary.mockReset()
})

describe('BenchmarkPanel city coverage and horizon switcher', () => {
  it('offers only AEMET-covered stations in the city selector', () => {
    renderPanel()
    expect(screen.getByLabelText('Estación')).toBeInTheDocument()
    expect(options()).toEqual(['Madrid', 'Sevilla'])
    expect(options()).not.toContain('Pasadena')
  })

  it('falls back to a Spanish station for a Pasadena deep link', () => {
    renderPanel('/sistema?tab=benchmark&city=Pasadena')
    expect(screen.getByLabelText('Estación')).toHaveValue('Madrid')
    expect(mocks.requested.map((r) => r.city)).toContain('Madrid')
    expect(mocks.requested.map((r) => r.city)).not.toContain('Pasadena')
  })

  it('keeps a covered deep link and drops Pasadena from the national table', () => {
    renderPanel('/sistema?tab=benchmark&city=Sevilla')
    expect(screen.getByLabelText('Estación')).toHaveValue('Sevilla')
    expect(mocks.requested.map((r) => r.city)).toContain('Sevilla')
    const table = screen.getByRole('grid', { name: 'MAE por estación' })
    expect(within(table).getByText('Madrid')).toBeInTheDocument()
    expect(within(table).queryByText('Pasadena')).not.toBeInTheDocument()
  })

  it('switches forecast horizon (+1 h .. +24 h) and wires it to both queries with real champion names', async () => {
    const user = userEvent.setup()
    renderPanel()

    expect(screen.getByText('Campeón +1 h: ElasticNet')).toBeInTheDocument()
    expect(screen.getByText('Modelo (ElasticNet)')).toBeInTheDocument()
    expect(screen.queryByText(/\bGBT\b/)).not.toBeInTheDocument()

    await user.click(screen.getByRole('radio', { name: '+6 h' }))

    expect(mocks.requested.some((call) => call.horizon === 6)).toBe(true)
    expect(mocks.summaryHorizons).toContain(6)
    expect(screen.getByText('Campeón +6 h: RandomForest')).toBeInTheDocument()
    expect(screen.getByText('Modelo (RandomForest)')).toBeInTheDocument()
  })
})

describe('BenchmarkPanel residual copy, error recovery, and national table semantics', () => {
  it('describes diverging Predicción − observado bars accurately without red/blue contradiction', () => {
    renderPanel()
    expect(
      screen.getByText(/Predicción − observado, por hora\. Barras cálidas por encima de cero/),
    ).toBeInTheDocument()
    expect(screen.queryByText(/Rojo: el modelo se pasa/)).not.toBeInTheDocument()
  })

  it('provides working Reintentar buttons on both benchmark and national summary errors', async () => {
    const user = userEvent.setup()
    mocks.benchmarkError = true
    mocks.summaryError = true
    renderPanel()

    const retryButtons = screen.getAllByRole('button', { name: 'Reintentar' })
    expect(retryButtons).toHaveLength(2)
    await user.click(retryButtons[0])
    await user.click(retryButtons[1])
    expect(mocks.refetchBenchmark).toHaveBeenCalledTimes(1)
    expect(mocks.refetchSummary).toHaveBeenCalledTimes(1)
  })

  it('publishes the selected station as a selected row of a grid and prints 2 dp MAE', () => {
    renderPanel()
    const grid = screen.getByRole('grid', { name: 'MAE por estación' })
    const body = within(grid)
      .getAllByRole('row')
      .filter((row) => row.hasAttribute('aria-selected'))

    expect(body).toHaveLength(1)
    expect(body[0]).toHaveAttribute('aria-selected', 'true')
    expect(body[0]).toHaveTextContent('Madrid')
    expect(body[0]).toHaveAttribute('tabindex', '0')
    expect(within(grid).getByText('1,10')).toBeInTheDocument()
    expect(within(grid).getByText('1,40')).toBeInTheDocument()
    expect(within(grid).getByText('−0,30')).toBeInTheDocument()
    expect(screen.queryByText('1,100')).not.toBeInTheDocument()
  })
})

const TWO_CITIES = {
  ...SUMMARY,
  cities: [
    ...SUMMARY.cities,
    { city: 'Sevilla', n: 30, model: { mae: 1.6, n: 30 }, aemet: { mae: 1.2, n: 30 } },
  ],
}

function gridRows(): HTMLElement[] {
  const grid = screen.getByRole('grid', { name: 'MAE por estación' })
  return within(grid)
    .getAllByRole('row')
    .filter((row) => row.hasAttribute('aria-selected'))
}

describe('BenchmarkPanel national table selection and verdict', () => {
  it('marks the chosen station and selects via Enter or Space', async () => {
    mocks.summary = TWO_CITIES
    renderPanel()

    expect(gridRows().map((row) => row.getAttribute('aria-selected'))).toEqual(['true', 'false'])

    const sevilla = gridRows()[1]
    sevilla.focus()
    await userEvent.keyboard('{Enter}')
    expect(screen.getByLabelText('Estación')).toHaveValue('Sevilla')
    expect(gridRows()[1]).toHaveAttribute('aria-selected', 'true')

    gridRows()[0].focus()
    await userEvent.keyboard(' ')
    expect(screen.getByLabelText('Estación')).toHaveValue('Madrid')
  })

  it('prints the verdict difference with the active champion algorithm at 2 dp', () => {
    renderPanel()
    expect(
      screen.getByText('El modelo ElasticNet reduce el MAE en 0,30 °C frente a AEMET.'),
    ).toBeInTheDocument()
  })

  it('switches cleanly between Temperatura (vs AEMET), Lluvia (probabilidad) and Ambos modes', async () => {
    const user = userEvent.setup()
    renderPanel()

    await user.click(screen.getByRole('radio', { name: 'Lluvia (probabilidad)' }))
    expect(screen.getByText('Benchmark de lluvia (probabilidad)')).toBeInTheDocument()
    expect(screen.queryByRole('grid', { name: 'MAE por estación' })).toBeNull()

    await user.click(screen.getByRole('radio', { name: 'Ambos' }))
    expect(screen.getByText('Benchmark de lluvia (probabilidad)')).toBeInTheDocument()
    expect(screen.getByRole('grid', { name: 'MAE por estación' })).toBeInTheDocument()
  })
})
