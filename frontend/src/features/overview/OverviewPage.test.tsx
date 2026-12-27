import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter, useLocation } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { WARM_SNAPSHOT_PREFIX } from '@/api/cache'
import type { CurrentWeather } from '@/api/schemas'
import { PreferencesProvider } from '@/app/preferences'
import { OverviewPage } from '@/features/overview/OverviewPage'
import { StationSelectionProvider } from '@/hooks/useStationSelection'

/**
 * The Resumen mount budget is the point of this test. The transport is mocked,
 * not the hooks, so the real query hooks run and every request the page would
 * make is recorded: the list must be exactly `/cities`, `/weather/current` and
 * `/map/stations` — no `usePredictions`, no `/benchmark`, no `/weather/quality`.
 */
const mocks = vi.hoisted(() => ({
  paths: [] as string[],
  /* `X-Data-Age-Seconds` the fake transport reports; null = header absent. */
  dataAgeSeconds: null as number | null,
  /* When set, every station's `observed_at` is this many minutes old. */
  stationMinutesAgo: null as number | null,
  /* When set, `/weather/current` carries no stations at all. */
  emptyStations: false,
  /* Custom station overrides for extremes/pluralization tests. */
  customStations: null as CurrentWeather[] | null,
  /* Optional error injection per endpoint (clears after failing once if requested). */
  failCities: false,
  failStations: false,
  /* Optional enriched map GeoJSON collection. */
  mapCollection: null as unknown,
  /* When true, `/map/stations` stays pending so first-paint non-blocking map mount can be asserted. */
  pendingMap: false,
  /* Records the latest `selectedCity` prop handed to `StationMap`. */
  lastMapSelectedCity: null as string | null,
}))

const NOW = Date.now()

function makeStation(
  city: string,
  minutesAgo: number,
  overrides: { temperature?: number; wind_speed?: number } = {},
): CurrentWeather {
  const age = mocks.stationMinutesAgo ?? minutesAgo
  return {
    city,
    latitude: 40.42,
    longitude: -3.7,
    temperature: overrides.temperature ?? 21.5,
    apparent_temperature: 21,
    humidity: 40,
    pressure: 1015,
    wind_speed: overrides.wind_speed ?? 10,
    wind_direction: 180,
    precipitation: 0,
    cloud_cover: 10,
    weather_code: 0,
    is_day: 1,
    observed_at: new Date(NOW - age * 60_000).toISOString(),
  }
}

/** Payloads behind both transports; the path list records every request once. */
function payloadFor(path: string) {
  if (path === '/cities') {
    if (mocks.failCities) throw new Error('Error al cargar ciudades')
    return [
      { name: 'Madrid', latitude: 40.42, longitude: -3.7 },
      { name: 'Sevilla', latitude: 37.39, longitude: -5.98 },
      /* The US station stays on Resumen; only Sistema filters it out. */
      { name: 'Pasadena', latitude: 34.15, longitude: -118.14 },
    ]
  }
  if (path === '/weather/current') {
    if (mocks.failStations) throw new Error('Error al cargar observaciones')
    return {
      generated_at: new Date(NOW).toISOString(),
      stations: mocks.emptyStations
        ? []
        : (mocks.customStations ?? [
            makeStation('Madrid', 5),
            makeStation('Sevilla', 65),
            makeStation('Pasadena', 5),
          ]),
    }
  }
  if (path === '/map/stations') {
    if (mocks.pendingMap) return new Promise(() => {})
    return mocks.mapCollection
  }
  throw new Error(`unexpected request: ${path}`)
}

vi.mock('@/api/client', () => ({
  apiGet: vi.fn(async (path: string) => {
    mocks.paths.push(path.split('?')[0])
    return payloadFor(path)
  }),
  apiGetWithDataAge: vi.fn(async (path: string) => ({
    data: (mocks.paths.push(path.split('?')[0]), payloadFor(path)),
    dataAgeSeconds: mocks.dataAgeSeconds,
  })),
  apiSend: vi.fn(),
}))

/* The interactive map is MapLibre; the assertion here is the wiring, so the
   mock renders the pin as a button that calls the same `onSelect`. */
vi.mock('@/components/map/StationMap', () => ({
  StationMap: ({
    onSelect,
    selectedCity,
  }: {
    onSelect: (city: string) => void
    selectedCity: string | null
  }) => {
    mocks.lastMapSelectedCity = selectedCity
    return (
      <div data-testid="map-probe" data-selected-city={selectedCity ?? ''}>
        <button type="button" onClick={() => onSelect('Sevilla')}>
          pin Sevilla
        </button>
      </div>
    )
  },
}))

function LocationProbe() {
  const location = useLocation()
  return <output data-testid="location">{location.pathname + location.search}</output>
}

function renderOverview() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={['/']}>
        <PreferencesProvider>
          <StationSelectionProvider>
            <OverviewPage />
            <LocationProbe />
          </StationSelectionProvider>
        </PreferencesProvider>
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

beforeEach(() => {
  localStorage.clear()
  mocks.paths.length = 0
  mocks.dataAgeSeconds = null
  mocks.stationMinutesAgo = null
  mocks.emptyStations = false
  mocks.customStations = null
  mocks.failCities = false
  mocks.failStations = false
  mocks.mapCollection = null
  mocks.pendingMap = false
  mocks.lastMapSelectedCity = null
})

describe('Resumen mount budget', () => {
  it('fires only /cities, /weather/current and /map/stations', () => {
    renderOverview()
    expect(mocks.paths).toEqual(['/cities', '/weather/current', '/map/stations'])
    expect(mocks.paths).not.toContain('/predictions/latest')
    expect(mocks.paths).not.toContain('/benchmark')
    expect(mocks.paths).not.toContain('/weather/quality')
  })

  /**
   * Finding 15: the header button duplicated a poll that already runs every
   * 300 s (plus focus refetch, see `src/test/query-defaults.test.ts`). Nothing on
   * this page may bring a manual refresh back; the error states keep
   * `Reintentar`, which is a different affordance and stays.
   */
  it('offers no manual refresh control', async () => {
    renderOverview()
    /* Wait for the network so the assertion is not made on the loading tree. */
    expect(await screen.findByText(/3 estaciones/)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Actualizar/ })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Recargar|Refrescar/ })).not.toBeInTheDocument()
  })
})

describe('Resumen content', () => {
  it('shows one live relative update line for the observed network', async () => {
    renderOverview()
    expect(await screen.findByText(/3 estaciones · Actualizado hace \d+ min/)).toBeInTheDocument()
    /* Fresh data, so no stale suffix. */
    expect(screen.queryByText(/datos con más de 12 h/)).not.toBeInTheDocument()
  })

  /**
   * S10: the update line carried a pulsing ok/neutral `StatusDot` next to the
   * sentence. The text is the signal (and the only signal a colour-blind or
   * screen-reader user gets), so the dot is gone; this pins its absence — the
   * `StatusDot` primitive is `aria-hidden`, which is what makes it findable.
   */
  it('tells update age in text without a status dot', async () => {
    renderOverview()
    const line = (await screen.findByText(/3 estaciones · Actualizado hace/)).closest('p')
    expect(line).not.toBeNull()
    expect(line!.querySelector('[aria-hidden="true"]')).toBeNull()
  })

  it('still announces a stale network in words, not colour', async () => {
    mocks.stationMinutesAgo = 20 * 60
    renderOverview()
    expect(await screen.findByText(/datos con más de 12 h/)).toBeInTheDocument()
  })

  it('keeps Pasadena in the station list and its link', async () => {
    renderOverview()
    const link = await screen.findByRole('link', { name: 'Pasadena' })
    expect(link).toHaveAttribute('href', '/estaciones?city=Pasadena')
  })

  it('does not render the data-quality meter, a city manager or the MAE', () => {
    renderOverview()
    expect(screen.queryByText('Calidad de datos')).not.toBeInTheDocument()
    expect(screen.queryByText('Añadir estación')).not.toBeInTheDocument()
    expect(screen.queryByText(/MAE/)).not.toBeInTheDocument()
  })

  it('opens the station page when a map pin is selected', async () => {
    renderOverview()
    await userEvent.click(await screen.findByRole('button', { name: 'pin Sevilla' }))
    expect(screen.getByTestId('location')).toHaveTextContent('/estaciones?city=Sevilla')
  })

  it('opens the station page from the compact list', async () => {
    renderOverview()
    expect(await screen.findByRole('link', { name: 'Sevilla' })).toHaveAttribute(
      'href',
      '/estaciones?city=Sevilla',
    )
    await userEvent.click(screen.getByRole('link', { name: 'Sevilla' }))
    expect(screen.getByTestId('location')).toHaveTextContent('/estaciones?city=Sevilla')
  })
})

/**
 * F1/F6: `X-Data-Age-Seconds` is a floor, never live authority. `/weather/current`
 * is cacheable, so a 304 revalidation replays the header stored at the last 200
 * and React Query resets the baseline: trusting the header alone froze the age
 * while a stalled pipeline kept the payload identical. The rendered age is now
 * `max(carried header, observed_at math)`, and the '>12 h' suffix keys on that
 * result rather than on the presence of a payload timestamp.
 */
describe('Resumen freshness (server age can only raise the estimate)', () => {
  it('keeps the payload age when a replayed header would look fresher', async () => {
    /* Stalled pipeline: payload frozen for 20 h, header replayed at 5 min on
       every 304. The old header-wins rule painted this fresh; max() does not. */
    mocks.stationMinutesAgo = 20 * 60
    mocks.dataAgeSeconds = 300
    renderOverview()
    expect(await screen.findByText(/3 estaciones/)).toBeInTheDocument()
    expect(screen.getByText(/datos con más de 12 h/)).toBeInTheDocument()
  })

  it('raises a fresh-looking payload to the server age when that is larger', async () => {
    /* Client clock: 5 min old. Server: 13 h, past the window. */
    mocks.dataAgeSeconds = 13 * 60 * 60
    renderOverview()
    expect(await screen.findByText(/datos con más de 12 h/)).toBeInTheDocument()
  })

  it('falls back to the payload timestamps when the header is absent', async () => {
    mocks.stationMinutesAgo = 20 * 60
    mocks.dataAgeSeconds = null
    renderOverview()
    expect(await screen.findByText(/datos con más de 12 h/)).toBeInTheDocument()
  })

  it('shows the stale line from the server age alone', async () => {
    /* F6: with no stations there is no payload timestamp, so `newest` is null
       while the age exists. The suffix must still render. */
    mocks.emptyStations = true
    mocks.dataAgeSeconds = 13 * 60 * 60
    renderOverview()
    /* `0 estaciones` also renders while loading, so wait for the age itself. */
    expect(await screen.findByText(/datos con más de 12 h/)).toBeInTheDocument()
    expect(screen.getByText(/0 estaciones/)).toBeInTheDocument()
  })

  it('shows no stale line while both sources agree it is fresh', async () => {
    mocks.dataAgeSeconds = 300
    renderOverview()
    expect(await screen.findByText(/3 estaciones/)).toBeInTheDocument()
    expect(screen.queryByText(/datos con más de 12 h/)).not.toBeInTheDocument()
  })
})

describe('Atlas Command Header, national extremes and error retry', () => {
  it('renders clickable national extremes (warmest, coolest, peak wind) and focuses the map', async () => {
    mocks.customStations = [
      makeStation('Madrid', 5, { temperature: 19.2, wind_speed: 12 }),
      makeStation('Sevilla', 5, { temperature: 28.4, wind_speed: 8.5 }),
      makeStation('Pasadena', 5, { temperature: 11.0, wind_speed: 34.6 }),
    ]
    renderOverview()

    const maxChip = await screen.findByRole('button', { name: /Máx 28,4° en Sevilla/ })
    const minChip = screen.getByRole('button', { name: /Mín 11,0° en Pasadena/ })
    const windChip = screen.getByRole('button', { name: /Viento 34,6 km\/h en Pasadena/ })
    expect(maxChip).toBeInTheDocument()
    expect(minChip).toBeInTheDocument()
    expect(windChip).toBeInTheDocument()

    /* Clicking an extreme selects that station on the map without navigating away. */
    await userEvent.click(maxChip)
    expect(screen.getByTestId('map-probe')).toHaveAttribute('data-selected-city', 'Sevilla')
    expect(screen.getByTestId('location')).toHaveTextContent('/?city=Sevilla')
    expect(maxChip).toHaveAttribute('aria-pressed', 'true')
  })

  it('links to Modelos and Mi panel from the command header', async () => {
    renderOverview()
    const modelsLink = await screen.findByRole('link', { name: /Modelos/ })
    expect(modelsLink).toHaveAttribute('href', '/sistema?tab=modelos')
    const panelLink = screen.getByRole('link', { name: /Mi panel/ })
    expect(panelLink).toHaveAttribute('href', '/panel')
  })

  it('formats singular station count cleanly', async () => {
    mocks.customStations = [makeStation('Madrid', 5, { temperature: 20 })]
    renderOverview()
    expect(await screen.findByText(/1 estación · Actualizado hace \d+ min/)).toBeInTheDocument()
  })

  it('refetches citiesQuery, stationsQuery, and mapStationsQuery when Retry is clicked after /cities fails', async () => {
    mocks.failCities = true
    renderOverview()

    expect(
      await screen.findByText('No se pudo cargar la red de estaciones', {}, { timeout: 3000 }),
    ).toBeInTheDocument()

    /* Heal /cities and click Retry: all three queries refetch and the map renders. */
    mocks.failCities = false
    const beforeRetryCount = mocks.paths.length
    await userEvent.click(screen.getByRole('button', { name: 'Reintentar' }))

    expect(await screen.findByText(/3 estaciones/)).toBeInTheDocument()
    const retryPaths = mocks.paths.slice(beforeRetryCount)
    expect(retryPaths).toContain('/cities')
    expect(retryPaths).toContain('/weather/current')
    expect(retryPaths).toContain('/map/stations')
  })

  it('threads enriched model_name and predicted_rain from /map/stations with zero extra requests', async () => {
    const originalMatchMedia = window.matchMedia
    window.matchMedia = vi.fn(
      (query: string) =>
        ({
          matches: query === '(min-width: 640px)',
          media: query,
          onchange: null,
          addEventListener: vi.fn(),
          removeEventListener: vi.fn(),
          addListener: vi.fn(),
          removeListener: vi.fn(),
          dispatchEvent: vi.fn(),
        }) as unknown as MediaQueryList,
    )
    mocks.mapCollection = {
      type: 'FeatureCollection',
      features: [
        {
          type: 'Feature',
          geometry: { type: 'Point', coordinates: [-3.7, 40.42] },
          properties: {
            city: 'Madrid',
            temperature: 21.5,
            apparent_temperature: 21,
            relative_humidity: 40,
            wind_speed: 10,
            wind_direction: 180,
            precipitation: 0,
            weather_code: 0,
            is_day: 1,
            observed_at: new Date(NOW - 5 * 60_000).toISOString(),
            predicted_rain: 0.42,
            model_name: 'temp_1h_HistGradientBoostingRegressor',
          },
        },
      ],
    }
    try {
      renderOverview()
      expect(await screen.findByRole('link', { name: /Modelos · HistGBT/ })).toBeInTheDocument()
      expect(await screen.findByText('42%')).toBeInTheDocument()
      expect(mocks.paths).toEqual(['/cities', '/weather/current', '/map/stations'])
    } finally {
      window.matchMedia = originalMatchMedia
    }
  })

  it('mounts StationMap immediately while /map/stations is pending and hydrates warm snapshots cleanly on refresh failure', async () => {
    mocks.pendingMap = true
    const { unmount } = renderOverview()
    /* Map mounts immediately without blocking behind /map/stations loading. */
    expect(await screen.findByTestId('map-probe')).toBeInTheDocument()
    expect(screen.getByText('Conectando con el servidor…')).toBeInTheDocument()
    unmount()

    /* Returning visitor with stale warm snapshots: renders instantly and degrades to an inline banner if background refresh fails. */
    mocks.pendingMap = false
    mocks.failStations = true
    const staleEpoch = Date.now() - 20 * 60_000
    localStorage.setItem(
      `${WARM_SNAPSHOT_PREFIX}cities`,
      JSON.stringify({
        version: 1,
        updatedAt: staleEpoch,
        data: [
          { name: 'Madrid', latitude: 40.42, longitude: -3.7 },
          { name: 'Sevilla', latitude: 37.39, longitude: -5.98 },
        ],
      }),
    )
    localStorage.setItem(
      `${WARM_SNAPSHOT_PREFIX}stations`,
      JSON.stringify({
        version: 1,
        updatedAt: staleEpoch,
        data: {
          count: 2,
          stations: [makeStation('Madrid', 20), makeStation('Sevilla', 20)],
        },
      }),
    )

    renderOverview()
    expect(screen.getByText(/2 estaciones/)).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Madrid' })).toBeInTheDocument()
    expect(await screen.findByText(/Mostrando datos guardados/)).toBeInTheDocument()
    expect(screen.queryByText('No se pudo cargar la red de estaciones')).toBeNull()
  })
})
