import { QueryClientProvider, type QueryClient } from '@tanstack/react-query'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import type { ReactNode } from 'react'
import { Link, MemoryRouter, Route, Routes } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { CACHE_RETENTION, FRESHNESS } from '@/api/cache'
import {
  useAnalyticsDiurnal,
  useAnalyticsWindRose,
  useBenchmarkSummary,
  useCities,
  useStationSeries,
  useWeatherQuality,
} from '@/api/queries'
import { createQueryClient } from '@/app/queryClient'
import { useMapStations, useStations } from '@/features/overview/queries'
import { usePredictions } from '@/features/station/queries'
import { useBenchmark, useModels } from '@/features/system/queries'

/**
 * What a route swap costs. React Router unmounts the previous surface and
 * mounts the next one; React Query then refetches only when a query is stale.
 * These probes mount the real hooks (the transport is mocked), so this is the
 * cache behaviour the pages get, not a reimplementation of it.
 */
const mocks = vi.hoisted(() => ({ calls: [] as string[] }))

vi.mock('@/api/client', () => ({
  apiGet: vi.fn(async (path: string) => {
    mocks.calls.push(path)
    return {}
  }),
  apiGetWithDataAge: vi.fn(async (path: string) => {
    mocks.calls.push(path)
    return { data: {}, dataAgeSeconds: null }
  }),
  apiSend: vi.fn(),
}))

function requests(path: string): string[] {
  return mocks.calls.filter((call) => call.split('?')[0] === path)
}

function OverviewProbe() {
  useStations()
  useMapStations()
  return <p>resumen</p>
}

function StationProbe() {
  useStationSeries('Madrid')
  return <p>estación</p>
}

/** A route swap is exactly an unmount of one surface and a mount of the next. */
function NavigationHarness() {
  return (
    <MemoryRouter initialEntries={['/']}>
      <Routes>
        <Route path="/" element={<OverviewProbe />} />
        <Route path="/estaciones" element={<StationProbe />} />
      </Routes>
      <Link to="/">Resumen</Link>
      <Link to="/estaciones">Estación</Link>
    </MemoryRouter>
  )
}

function AllQueriesProbe() {
  useCities()
  useWeatherQuality()
  useBenchmarkSummary()
  useModels()
  useBenchmark('Madrid')
  useAnalyticsDiurnal()
  useAnalyticsWindRose('Madrid')
  usePredictions('Madrid')
  useStations()
  useMapStations()
  useStationSeries('Madrid')
  return null
}

function withClient(client: QueryClient, ui: ReactNode) {
  return <QueryClientProvider client={client}>{ui}</QueryClientProvider>
}

interface ResolvedOptions {
  staleTime?: number
  gcTime?: number
  refetchInterval?: number | false
}

beforeEach(() => {
  mocks.calls.length = 0
})

describe('navigation does not re-request fresh data', () => {
  it('serves Resumen from cache after a trip through Estación', async () => {
    const client = createQueryClient()
    const user = userEvent.setup()
    render(withClient(client, <NavigationHarness />))

    await waitFor(() => expect(requests('/weather/current')).toHaveLength(1))
    expect(requests('/map/stations')).toHaveLength(1)

    await user.click(screen.getByRole('link', { name: 'Estación' }))
    expect(await screen.findByText('estación')).toBeInTheDocument()
    await waitFor(() => expect(requests('/weather/series')).toHaveLength(1))

    await user.click(screen.getByRole('link', { name: 'Resumen' }))
    expect(await screen.findByText('resumen')).toBeInTheDocument()
    /* Let any mount effect settle before asserting the absence of a request. */
    await new Promise<void>((resolve) => setTimeout(resolve, 20))
    expect(requests('/weather/current')).toHaveLength(1)
    expect(requests('/map/stations')).toHaveLength(1)
  })
})

describe('per-endpoint freshness windows', () => {
  it('matches each window to the writer cadence and only polls live surfaces', async () => {
    const client = createQueryClient()
    render(withClient(client, <AllQueriesProbe />))

    await waitFor(() => expect(client.getQueryCache().getAll()).toHaveLength(11))

    const query = (key: readonly unknown[]) => {
      const match = client
        .getQueryCache()
        .getAll()
        .find((entry) => JSON.stringify(entry.queryKey) === JSON.stringify(key))
      expect(match, `no query cached for ${JSON.stringify(key)}`).toBeDefined()
      return match!
    }

    const windows: Array<[readonly unknown[], number]> = [
      [['cities'], FRESHNESS.registry],
      [['weather', 'quality', 7], FRESHNESS.quality],
      [['benchmark', 'summary'], FRESHNESS.pipeline],
      [['models'], FRESHNESS.pipeline],
      [['benchmark', 'Madrid', 24], FRESHNESS.pipeline],
      [['analytics', 'diurnal', 90], FRESHNESS.pipeline],
      [['analytics', 'wind-rose', 'Madrid', 90], FRESHNESS.pipeline],
      [['predictions', 'Madrid', 200], FRESHNESS.pipeline],
      [['stations'], FRESHNESS.currentWeather],
      [['stations', 'map'], FRESHNESS.currentWeather],
      [['series', 'Madrid', 24], FRESHNESS.series],
    ]

    for (const [key, staleTime] of windows) {
      const options = query(key).options as ResolvedOptions
      expect(options.staleTime, JSON.stringify(key)).toBe(staleTime)
      expect(options.gcTime, JSON.stringify(key)).toBe(CACHE_RETENTION)
    }

    /* Only the overview's live observation table/map and the station hero poll. */
    expect((query(['stations']).options as ResolvedOptions).refetchInterval).toBe(
      FRESHNESS.currentWeather,
    )
    expect((query(['stations', 'map']).options as ResolvedOptions).refetchInterval).toBe(
      FRESHNESS.currentWeather,
    )
    expect((query(['series', 'Madrid', 24]).options as ResolvedOptions).refetchInterval).toBe(
      FRESHNESS.series,
    )
    for (const key of [
      ['cities'],
      ['weather', 'quality', 7],
      ['benchmark', 'summary'],
      ['models'],
      ['benchmark', 'Madrid', 24],
      ['analytics', 'diurnal', 90],
      ['analytics', 'wind-rose', 'Madrid', 90],
      ['predictions', 'Madrid', 200],
    ] as const) {
      const options = query(key).options as ResolvedOptions
      expect(options.refetchInterval ?? false, JSON.stringify(key)).toBe(false)
    }
  })
})
