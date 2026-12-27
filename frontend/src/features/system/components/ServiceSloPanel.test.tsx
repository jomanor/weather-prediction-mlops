import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { ServiceSloPanel } from '@/features/system/components/ServiceSloPanel'
import { useServiceMetrics, type ServiceMetrics } from '@/features/system/queries'

vi.mock('@/features/system/queries', () => ({
  useServiceMetrics: vi.fn(),
}))

const mocked = vi.mocked(useServiceMetrics)

const HEALTHY_METRICS: ServiceMetrics = {
  started_at: '2026-12-17T08:00:00Z',
  uptime_seconds: 8040,
  requests: {
    total: 520,
    by_status_class: { '2xx': 518, '4xx': 2 },
    errors_5xx: 0,
    cache_hits: 442,
    cache_misses: 78,
    cache_hit_rate: 0.85,
  },
  routes: [
    {
      method: 'GET',
      route: '/api/v1/models',
      count: 200,
      error_count: 0,
      cache_hit_rate: 0.92,
      p50_ms: 25,
      p95_ms: 100,
      p99_ms: 250,
      max_ms: 280,
    },
    {
      method: 'GET',
      route: '/api/v1/weather/current',
      count: 320,
      error_count: 0,
      cache_hit_rate: 0.8,
      p50_ms: 50,
      p95_ms: 250,
      p99_ms: 500,
      max_ms: 540,
    },
  ],
  slo: {
    latency_p95_ms_target: 2000,
    p95_ms: 250,
    p50_ms: null,
    p99_ms: null,
    met: true,
  },
  database: {
    indexes: { ok: true, error: null },
  },
  cache: {
    core: { entries: 14, max_entries: 128, hits: 400, misses: 60, evictions: 0 },
    proxy: { entries: 4, max_entries: 128, hits: 42, misses: 18, evictions: 0 },
    entries: 18,
    max_entries: 128,
    hits: 442,
    misses: 78,
    hit_rate: 0.85,
  },
  upstreams: {
    aemet: { state: 'closed', consecutive_failures: 0, retry_after_seconds: null },
    opensky: { state: 'closed', consecutive_failures: 0, retry_after_seconds: null },
    open_meteo: { state: 'closed', consecutive_failures: 0, retry_after_seconds: null },
  },
}

function mockMetrics(overrides: Record<string, unknown>) {
  mocked.mockReturnValue({
    data: undefined,
    isLoading: false,
    isError: false,
    error: null,
    refetch: vi.fn(),
    ...overrides,
  } as unknown as ReturnType<typeof useServiceMetrics>)
}

describe('ServiceSloPanel (Rendimiento del servicio)', () => {
  beforeEach(() => {
    mocked.mockReset()
  })

  it('renders plain-Spanish response time, cache hits, 5xx count, uptime, and MongoDB indexes without SLO acronym', () => {
    mockMetrics({ data: HEALTHY_METRICS })
    render(<ServiceSloPanel />)

    expect(screen.getByText('Rendimiento del servicio')).toBeInTheDocument()
    expect(screen.getByText('Tiempo de respuesta p95')).toBeInTheDocument()
    expect(screen.getByText('Aciertos de caché')).toBeInTheDocument()
    expect(screen.getByText('Errores de servidor')).toBeInTheDocument()
    expect(screen.getByText('Objetivo < 2000 ms')).toBeInTheDocument()
    expect(screen.queryByText(/\bSLO\b/)).toBeNull()
    expect(screen.getAllByText('250 ms').length).toBeGreaterThanOrEqual(1)
    expect(screen.getByText('85,0%')).toBeInTheDocument()
    expect(screen.getByText('Sin 5xx')).toBeInTheDocument()
    expect(screen.getByText('Activos')).toBeInTheDocument()
    expect(screen.getByText(/Activo 2 h 14 min/)).toBeInTheDocument()
    expect(screen.getByText(/13% del margen consumido/)).toBeInTheDocument()
    expect(screen.getByText('AEMET')).toBeInTheDocument()
    expect(screen.getByText('OpenSky')).toBeInTheDocument()
    expect(screen.getByText('Open-Meteo')).toBeInTheDocument()
    expect(screen.queryByText('OPEN_METEO')).toBeNull()
  })

  it('expands the per-route breakdown table on demand', async () => {
    const user = userEvent.setup()
    mockMetrics({ data: HEALTHY_METRICS })
    render(<ServiceSloPanel />)

    expect(screen.queryByRole('table')).toBeNull()
    await user.click(screen.getByRole('button', { name: /Desglose por ruta/ }))

    const table = screen.getByRole('table')
    expect(within(table).getByText('/api/v1/models')).toBeInTheDocument()
    expect(within(table).getByText('/api/v1/weather/current')).toBeInTheDocument()
  })

  it('flags breached response-time target and 5xx errors clearly', () => {
    mockMetrics({
      data: {
        ...HEALTHY_METRICS,
        requests: { ...HEALTHY_METRICS.requests, errors_5xx: 5 },
        slo: { ...HEALTHY_METRICS.slo, p95_ms: 2500, met: false },
      },
    })
    render(<ServiceSloPanel />)

    expect(screen.getByText('Objetivo de respuesta superado')).toBeInTheDocument()
    expect(screen.getByText('5 errores')).toBeInTheDocument()
  })

  it('degrades quietly when /metrics returns 404 (data === null)', () => {
    mockMetrics({ data: null })
    render(<ServiceSloPanel />)

    expect(
      screen.getByText(/no expone telemetría de tiempo de respuesta en \/metrics/),
    ).toBeInTheDocument()
  })

  it('renders a retry button on error', () => {
    mockMetrics({ isError: true, error: new Error('timeout') })
    render(<ServiceSloPanel />)

    expect(screen.getByText('No se pudo consultar la telemetría de la API')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Reintentar' })).toBeInTheDocument()
  })
})
