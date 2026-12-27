import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { currentWeatherSchema, predictionSchema } from '@/api/schemas'
import type { CurrentWeather, Prediction, SeriesResponse, WeatherPoint } from '@/api/schemas'
import { PreferencesProvider } from '@/app/preferences'
import { StationPage } from '@/features/station/StationPage'
import { StationSelectionProvider } from '@/hooks/useStationSelection'
import { formatDateTime } from '@/lib/format'

interface MockSeries {
  data?: SeriesResponse
  isLoading: boolean
  isError: boolean
  error: Error | null
}

const mocks = vi.hoisted(() => ({
  series: { data: undefined, isLoading: true, isError: false, error: null } as MockSeries,
  /* Every `useStationSeries(city, hours)` call, so the window switch is provable. */
  seriesArgs: [] as Array<{ city: string; hours: number }>,
  chart: {
    points: [] as WeatherPoint[],
    predictions: [] as Prediction[],
    compareCity: '' as string,
    comparePoints: [] as WeatherPoint[],
  },
  predictions: { data: [] as Prediction[], isLoading: true },
}))

vi.mock('@/api/queries', () => ({
  useCities: () => ({
    data: [
      { name: 'Madrid', latitude: 40.42, longitude: -3.7 },
      { name: 'Sevilla', latitude: 37.39, longitude: -5.98 },
      { name: 'Pasadena', latitude: 34.15, longitude: -118.14 },
    ],
  }),
  useStationSeries: (city: string, hours: number) => {
    mocks.seriesArgs.push({ city, hours })
    return { ...mocks.series, refetch: vi.fn(), isFetching: false }
  },
}))

vi.mock('@/features/station/queries', () => ({
  PREDICTION_HORIZONS: [1, 3, 6, 12, 24],
  usePredictions: () => mocks.predictions,
}))

/* The chart's own rendering is covered by HistoryChart.test.tsx; here the
   contract that matters is *what the page hands it* — ascending points,
   latest prediction run (including rain predictions) and peer comparison. */
vi.mock('@/components/charts/HistoryChart', () => ({
  HistoryChart: ({
    points,
    predictions = [],
    compareCity = '',
    comparePoints = [],
  }: {
    points: WeatherPoint[]
    predictions?: Prediction[]
    compareCity?: string
    comparePoints?: WeatherPoint[]
  }) => {
    mocks.chart.points = points
    mocks.chart.predictions = predictions
    mocks.chart.compareCity = compareCity
    mocks.chart.comparePoints = comparePoints
    return (
      <div data-testid="history-chart" data-compare-city={compareCity}>
        {points.map((point) => point.observed_at).join('|')}
      </div>
    )
  },
}))

/* jsdom has no ResizeObserver; Recharts' ResponsiveContainer needs one. */
class ResizeObserverStub {
  observe() {}
  unobserve() {}
  disconnect() {}
}
globalThis.ResizeObserver = ResizeObserverStub as unknown as typeof ResizeObserver

function renderPage(search: string) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[`/${search}`]}>
        <PreferencesProvider>
          <StationSelectionProvider>
            <StationPage />
          </StationSelectionProvider>
        </PreferencesProvider>
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

function point(observedAt: string, overrides: Partial<CurrentWeather> = {}): WeatherPoint {
  return currentWeatherSchema.parse({
    city: 'Madrid',
    temperature: 22,
    humidity: 60,
    pressure: 1014,
    wind_speed: 10,
    wind_direction: 200,
    precipitation: 0.2,
    observed_at: observedAt,
    ...overrides,
  })
}

/* Ascending, as `/weather/series` serves it: oldest first, newest last. */
const OLDEST = '2026-09-25T08:00:00Z'
const MIDDLE = '2026-09-25T09:00:00Z'
const NEWEST = '2026-09-25T10:00:00Z'

function seriesResponse(points: WeatherPoint[], city = 'Madrid'): SeriesResponse {
  return {
    hours: 48,
    count: 1,
    cities: [
      {
        city,
        count: points.length,
        latest_timestamp: points.at(-1)?.observed_at ?? null,
        points,
      },
    ],
  }
}

function loadStationData() {
  mocks.series = {
    data: seriesResponse([
      point(OLDEST, { temperature: 18 }),
      point(MIDDLE, { temperature: 20 }),
      point(NEWEST, {
        temperature: 22,
        apparent_temperature: 21.5,
        precipitation: 1.6,
        cloud_cover: 20,
      }),
    ]),
    isLoading: false,
    isError: false,
    error: null,
  }
  mocks.predictions = {
    data: [
      predictionSchema.parse({
        city: 'Madrid',
        source_timestamp: '2026-09-25T09:00:00Z',
        prediction_timestamp: '2026-09-25T10:00:00Z',
        horizon_hours: 1,
        predicted_temperature: 22.4,
        observed_temperature: 22,
        predicted_rain: 0.12,
        temp_lower: 21.2,
        temp_upper: 23.6,
        interval_level: 0.8,
        temp_model_name: 'temp_1h_gbt',
        temp_model_version: '20260925093000',
        rain_model_name: 'rain_prediction_1h_HistGradientBoostingClassifier',
        rain_model_version: '20260925093100',
      }),
      predictionSchema.parse({
        city: 'Madrid',
        source_timestamp: '2026-09-25T09:00:00Z',
        prediction_timestamp: '2026-09-25T10:00:00Z',
        horizon_hours: 6,
        predicted_temperature: 24.8,
        observed_temperature: 22,
        predicted_rain: 0.76,
        temp_lower: 23.0,
        temp_upper: 26.6,
        interval_level: 0.8,
        temp_model_name: 'temp_6h_gbt',
        temp_model_version: '20260925093000',
        rain_model_name: 'rain_prediction_6h_LogisticRegression',
        rain_model_version: '20260925093200',
      }),
    ],
    isLoading: false,
  }
}

beforeEach(() => {
  mocks.series = { data: undefined, isLoading: true, isError: false, error: null }
  mocks.seriesArgs.length = 0
  mocks.chart.points = []
  mocks.chart.predictions = []
  mocks.chart.compareCity = ''
  mocks.chart.comparePoints = []
  mocks.predictions = { data: [], isLoading: true }
})

describe('StationPage city validation', () => {
  it('falls back to the first station for an unknown URL city', () => {
    renderPage('?city=Unknown')
    expect(screen.getByLabelText('Estación')).toHaveValue('Madrid')
  })

  it('keeps a known URL city', () => {
    renderPage('?city=Sevilla')
    expect(screen.getByLabelText('Estación')).toHaveValue('Sevilla')
  })

  it('keeps the US station selectable: hiding it is a Sistema-only rule', () => {
    renderPage('?city=Pasadena')
    expect(screen.getByLabelText('Estación')).toHaveValue('Pasadena')
    const select = screen.getByLabelText('Estación')
    expect(within(select).getByRole('option', { name: 'Pasadena' })).toBeInTheDocument()
    expect(screen.getByRole('heading', { level: 1, name: 'Pasadena' })).toBeInTheDocument()
  })
})

describe('StationPage unified experience', () => {
  it('deletes the Temp | Lluvia | Viento toggle completely and shows the unified chart + co-equal predictions', () => {
    loadStationData()
    renderPage('?city=Madrid')

    expect(screen.getByRole('heading', { level: 1, name: 'Madrid' })).toBeInTheDocument()
    expect(screen.getByText('Evolución y predicción')).toBeInTheDocument()
    expect(screen.getByText('Predicción')).toBeInTheDocument()
    expect(screen.getByText('Intervalo')).toBeInTheDocument()
    expect(screen.getByText('Nivel')).toBeInTheDocument()

    /* The Temp | Lluvia | Viento segmented control must never return. */
    expect(screen.queryByRole('radiogroup', { name: 'Variable' })).toBeNull()
    expect(screen.queryByRole('radio', { name: 'Temp' })).toBeNull()
    expect(screen.queryByRole('radio', { name: 'Lluvia' })).toBeNull()
    expect(screen.queryByRole('radio', { name: 'Viento' })).toBeNull()

    /* Co-equal rain prediction block sits prominently alongside temperature. */
    expect(screen.getByTestId('prediction-temp-block')).toBeInTheDocument()
    expect(screen.getByTestId('prediction-rain-block')).toBeInTheDocument()
    expect(screen.getByTestId('predicted-temp-value')).toHaveTextContent('22,4°')
    expect(screen.getByTestId('predicted-rain-value')).toHaveTextContent('12%')
    expect(screen.getByTestId('rain-regime-badge')).toHaveTextContent('Seco')
    expect(screen.getByTestId('observed-rain-context')).toHaveTextContent('1,6 mm')

    /* The +h selector lives with the numbers it changes, not in the page header. */
    const card = screen.getByRole('heading', { level: 2, name: 'Predicción' }).closest('section')
    expect(card).not.toBeNull()
    expect(within(card as HTMLElement).getByRole('radio', { name: '+1 h' })).toHaveAttribute(
      'aria-checked',
      'true',
    )
    expect(screen.queryByText('Últimas 48 horas · modelo a +1 h')).not.toBeInTheDocument()
  })

  it('switches both temperature and rain predictions simultaneously when changing horizon', async () => {
    loadStationData()
    renderPage('?city=Madrid')

    expect(screen.getByTestId('predicted-temp-value')).toHaveTextContent('22,4°')
    expect(screen.getByTestId('predicted-rain-value')).toHaveTextContent('12%')
    expect(screen.getByTestId('rain-regime-badge')).toHaveTextContent('Seco')

    await userEvent.click(screen.getByRole('radio', { name: '+6 h' }))

    expect(screen.getByTestId('predicted-temp-value')).toHaveTextContent('24,8°')
    expect(screen.getByTestId('predicted-rain-value')).toHaveTextContent('76%')
    expect(screen.getByTestId('rain-regime-badge')).toHaveTextContent('Alta')
    expect(screen.getByText('LogisticRegression')).toBeInTheDocument()
  })

  it('drops the derived-quantities panel', () => {
    loadStationData()
    renderPage('?city=Madrid')
    expect(screen.queryByText('Variables derivadas')).not.toBeInTheDocument()
    expect(screen.queryByText('Punto de rocío')).not.toBeInTheDocument()
  })

  it('keeps raw model lineage collapsed by default and reveals both temp and rain lineage on demand', async () => {
    loadStationData()
    renderPage('?city=Madrid')
    expect(screen.queryByText(/temp_1h_gbt/)).not.toBeInTheDocument()
    expect(screen.queryByText(/20260925093000/)).not.toBeInTheDocument()
    expect(screen.queryByText('Últimas ejecuciones')).not.toBeInTheDocument()

    await userEvent.click(screen.getByRole('button', { name: /Linaje del modelo/ }))
    expect(screen.getByText('temp_1h_gbt')).toBeInTheDocument()
    expect(screen.getByText('20260925093000')).toBeInTheDocument()
    expect(screen.getByText('rain_prediction_1h_HistGradientBoostingClassifier')).toBeInTheDocument()
    expect(screen.getByText('20260925093100')).toBeInTheDocument()
  })

  it('constrains the station select on narrow phones and supports prev/next station stepping', async () => {
    loadStationData()
    renderPage('?city=Madrid')
    const select = screen.getByLabelText('Estación')
    expect(select.className).toContain('min-w-0')
    expect(select.className).toContain('max-w-full')

    /* On narrow phones (<sm), the stepper wrapper spans row 1 full-width so the city name never squishes behind range pills. */
    const picker = select.closest('[data-station-picker]') as HTMLElement
    expect(picker).not.toBeNull()
    expect(picker.className).toContain('basis-full')
    expect(picker.className).toContain('sm:basis-auto')
    expect(picker.className).not.toMatch(/(?:^|\s)flex-1(?:\s|$)/)

    await userEvent.click(screen.getByRole('button', { name: 'Siguiente estación' }))
    expect(screen.getByLabelText('Estación')).toHaveValue('Sevilla')

    await userEvent.click(screen.getByRole('button', { name: 'Estación anterior' }))
    expect(screen.getByLabelText('Estación')).toHaveValue('Madrid')
  })

  it('opens opt-in station-to-station comparison and forwards compareCity to HistoryChart without adding mount requests', async () => {
    loadStationData()
    renderPage('?city=Madrid')
    expect(new Set(mocks.seriesArgs.map((entry) => entry.city))).toEqual(new Set(['Madrid']))
    expect(mocks.chart.compareCity).toBe('')

    await userEvent.click(screen.getByRole('button', { name: 'Comparar' }))
    expect(screen.getByText('Comparar Madrid frente a otra estación')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'Sevilla' }))
    expect(mocks.seriesArgs.at(-1)).toEqual({ city: 'Sevilla', hours: 48 })
    expect(mocks.chart.compareCity).toBe('Sevilla')
  })
})

/**
 * One `/weather/series` request feeds both halves of the surface: the hero is
 * the *newest* point and the chart is the same points oldest -> newest. These
 * tests pin the derivation, not the transport (see StationPageRequests).
 */
describe('StationPage derives hero and chart from one series', () => {
  it('shows the newest point in the hero, not the first one', () => {
    loadStationData()
    renderPage('?city=Madrid')

    /* 22.0 °C is the newest point; 18.0 °C is the oldest. */
    expect(screen.getByText('22,0')).toBeInTheDocument()
    expect(screen.queryByText('18,0')).not.toBeInTheDocument()
    /* `Registrado` must read the newest timestamp, never the window start. */
    expect(screen.getByText(formatDateTime(NEWEST))).toBeInTheDocument()
    expect(screen.queryByText(formatDateTime(OLDEST))).not.toBeInTheDocument()
  })

  it('hands the chart the series oldest -> newest plus the latest prediction run', () => {
    loadStationData()
    renderPage('?city=Madrid')

    expect(screen.getByTestId('history-chart')).toHaveTextContent(
      [OLDEST, MIDDLE, NEWEST].join('|'),
    )
    expect(mocks.chart.points.map((entry) => entry.observed_at)).toEqual([
      OLDEST,
      MIDDLE,
      NEWEST,
    ])
    expect(mocks.chart.predictions.map((entry) => entry.predicted_rain)).toEqual([0.12, 0.76])
  })

  it('asks for the series with the selected window and refetches when it changes', async () => {
    loadStationData()
    renderPage('?city=Madrid')

    /* URL default is 48 h. */
    expect(mocks.seriesArgs.at(-1)).toEqual({ city: 'Madrid', hours: 48 })

    await userEvent.click(screen.getByRole('radio', { name: '24 h' }))

    expect(mocks.seriesArgs.at(-1)).toEqual({ city: 'Madrid', hours: 24 })
    expect(screen.getByRole('radio', { name: '24 h' })).toHaveAttribute('aria-checked', 'true')
  })

  it('renders an empty series as an empty state, not as a stale hero', () => {
    mocks.series = {
      data: seriesResponse([]),
      isLoading: false,
      isError: false,
      error: null,
    }
    renderPage('?city=Madrid')

    expect(screen.getByText('Todavía no hay observaciones en esta ventana')).toBeInTheDocument()
    expect(screen.getByText(/No hay observaciones de Madrid en las últimas 48 h/)).toBeInTheDocument()
    expect(screen.queryByText('Observación')).not.toBeInTheDocument()
  })

  /* Audit S3: the empty state's action used to refetch the same empty window,
     which can only ever return the same nothing. It widens the window instead. */
  it('widens the window to 168 h from the empty state instead of refetching it', async () => {
    mocks.series = {
      data: seriesResponse([]),
      isLoading: false,
      isError: false,
      error: null,
    }
    renderPage('?city=Madrid')

    const widen = screen.getByRole('button', { name: 'Ampliar a 7 días' })
    /* The old no-op is gone: no "Reintentar" beside an empty (not failed) series. */
    expect(screen.queryByRole('button', { name: 'Reintentar' })).toBeNull()

    await userEvent.click(widen)

    expect(mocks.seriesArgs.at(-1)).toEqual({ city: 'Madrid', hours: 168 })
    expect(screen.getByRole('radio', { name: '7 d' })).toHaveAttribute('aria-checked', 'true')
  })

  it('drops the widen action once the window is already the widest', () => {
    mocks.series = {
      data: seriesResponse([]),
      isLoading: false,
      isError: false,
      error: null,
    }
    renderPage('?city=Madrid&hours=168')

    expect(screen.getByText(/en las últimas 168 h/)).toBeInTheDocument()
    expect(screen.getByText(/la ventana ya es la más amplia/)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Ampliar a 7 días' })).toBeNull()
  })

  it('keeps the failure state (and its retry) for both halves', () => {
    mocks.series = {
      data: undefined,
      isLoading: false,
      isError: true,
      error: new Error("City 'Madrid' not found"),
    }
    renderPage('?city=Madrid')

    expect(screen.getByText('No se pudo cargar la observación')).toBeInTheDocument()
    /* One failed request, both halves reporting it: hero and chart panel. */
    expect(screen.getAllByText("City 'Madrid' not found")).toHaveLength(2)
    expect(screen.getByRole('button', { name: 'Reintentar' })).toBeInTheDocument()
    expect(screen.getByText('Sin histórico')).toBeInTheDocument()
  })

  it('shows the loading state while the series is in flight', () => {
    renderPage('?city=Madrid')
    /* The prediction card owns another loading block; the point here is that the
       observed half is a placeholder, not an empty or stale hero. */
    expect(screen.getAllByRole('status').length).toBeGreaterThan(0)
    expect(screen.queryByText('Observación')).not.toBeInTheDocument()
    expect(screen.queryByTestId('history-chart')).not.toBeInTheDocument()
  })
})
