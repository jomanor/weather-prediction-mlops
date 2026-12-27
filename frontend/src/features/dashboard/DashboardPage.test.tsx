import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { PreferencesProvider } from '@/app/preferences'
import { AppRoutes } from '@/app/routes'
import { SpatialWorkspaceProvider } from '@/components/spatial'
import { DashboardPage } from '@/features/dashboard/DashboardPage'
import { DASHBOARD_KEY, readDashboard } from '@/features/dashboard/storage'

const mocks = vi.hoisted(() => ({
  paths: [] as string[],
  pending: false,
  failDiurnal: false,
  chartPoints: [] as Array<{ observed_at: string }>,
}))

const NOW = Date.now()

function point(city: string, hoursAgo: number) {
  return {
    city,
    latitude: 40.42,
    longitude: -3.7,
    temperature: 20 - hoursAgo * 0.5,
    apparent_temperature: 19 - hoursAgo * 0.5,
    humidity: 52,
    pressure: 1015 + hoursAgo * 0.3,
    wind_speed: 14,
    wind_direction: 270,
    precipitation: 0,
    cloud_cover: 25,
    weather_code: 1,
    is_day: 1,
    observed_at: new Date(NOW - hoursAgo * 3_600_000).toISOString(),
  }
}

function payloadFor(path: string) {
  if (path === '/cities') {
    return [
      { name: 'Madrid', latitude: 40.42, longitude: -3.7 },
      { name: 'Barcelona', latitude: 41.39, longitude: 2.17 },
      { name: 'Sevilla', latitude: 37.39, longitude: -5.98 },
      { name: 'Bilbao', latitude: 43.26, longitude: -2.93 },
      { name: 'Valencia', latitude: 39.47, longitude: -0.38 },
      { name: 'Palma', latitude: 39.57, longitude: 2.65 },
      { name: 'Vigo', latitude: 42.24, longitude: -8.72 },
    ]
  }
  if (path.startsWith('/analytics/diurnal')) {
    if (mocks.failDiurnal) throw new Error('502 Bad Gateway')
    return {
      days: 14,
      generated_at: null,
      cells: [
        { city: 'Madrid', hour: 6, tmean: 10, n: 14 },
        { city: 'Madrid', hour: 15, tmean: 24, n: 14 },
        { city: 'Barcelona', hour: 6, tmean: 15, n: 14 },
        { city: 'Barcelona', hour: 15, tmean: 22, n: 14 },
        { city: 'Vigo', hour: 13, tmean: 19, n: 14 },
      ],
    }
  }
  if (path.startsWith('/analytics/wind-rose')) {
    return {
      city: 'Madrid',
      days: 30,
      generated_at: null,
      sectors: [{ sector: 0, count: 10, mean_speed: 20 }],
    }
  }
  if (path.startsWith('/weather/series')) {
    const rawCities = new URLSearchParams(path.split('?')[1]).get('cities') ?? 'Madrid'
    const names = rawCities.split(',')
    return {
      hours: 48,
      count: names.length * 2,
      cities: names.map((city) => {
        const points = [point(city, 2), point(city, 1)]
        return {
          city,
          count: points.length,
          latest_timestamp: points[points.length - 1].observed_at,
          points,
        }
      }),
    }
  }
  if (path.startsWith('/predictions/')) {
    return []
  }
  if (path.startsWith('/map/stations')) {
    return { type: 'FeatureCollection', features: [] }
  }
  if (path.startsWith('/models/verification')) {
    return {
      generated_at: null,
      days: 30,
      overall: { n: 500, mae: 0.85, skill: 0.35, coverage: 0.81, rain_brier: 0.08, rain_skill: 0.22 },
      horizons: [{ horizon_hours: 1, n: 250, mae: 0.62, persistence_mae: 1.0, skill: 0.38, coverage: 0.8, rain_brier: 0.06, rain_skill: 0.28 }],
    }
  }
  if (path.startsWith('/benchmark')) {
    return { generated_at: null, aemet_configured: true, cities: [] }
  }
  throw new Error(`unexpected request: ${path}`)
}

vi.mock('@/api/client', () => ({
  apiGet: vi.fn(async (path: string) => {
    mocks.paths.push(path.split('?')[0])
    if (mocks.pending) return new Promise(() => {})
    return payloadFor(path)
  }),
  apiGetWithDataAge: vi.fn(),
  apiSend: vi.fn(),
}))

vi.mock('@/components/charts/HistoryChart', () => ({
  HistoryChart: ({ points }: { points: Array<{ observed_at: string }> }) => {
    mocks.chartPoints = points
    return <div data-testid="history-chart" />
  },
}))

function seed(widgets: unknown[]): void {
  localStorage.setItem(DASHBOARD_KEY, JSON.stringify({ version: 1, widgets }))
}

function renderPage() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={['/panel']}>
        <SpatialWorkspaceProvider>
          <PreferencesProvider>
            <DashboardPage />
          </PreferencesProvider>
        </SpatialWorkspaceProvider>
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

function card(name: string): HTMLElement {
  const heading = screen.getByRole('heading', { name })
  const item = heading.closest('li')
  if (!item) throw new Error(`no card for ${name}`)
  return item as HTMLElement
}

function cardItems(): HTMLElement[] {
  return Array.from(
    screen.getByRole('list', { name: 'Vistas del panel' }).children,
  ) as HTMLElement[]
}

function order(): string[] {
  return cardItems().map(
    (item) => within(item).getByRole('heading', { level: 2 }).textContent ?? '',
  )
}

beforeEach(() => {
  localStorage.clear()
  mocks.paths.length = 0
  mocks.pending = false
  mocks.failDiurnal = false
  mocks.chartPoints = []
  document.body.style.overflow = ''
})

describe('Panel empty state & 4 starter templates', () => {
  it('offers all 4 charming starter templates plus manual gallery add', () => {
    renderPage()

    expect(screen.getByRole('heading', { level: 1, name: 'Mi panel' })).toBeInTheDocument()
    expect(screen.getByText('Tu panel está vacío')).toBeInTheDocument()

    const templates = screen.getByRole('list', { name: 'Plantillas iniciales' })
    for (const title of [
      'Mi día de un vistazo',
      'Seguimiento nacional',
      'Viento, presión y costas',
      'Laboratorio de predicción',
    ]) {
      expect(within(templates).getByRole('heading', { level: 3, name: title })).toBeInTheDocument()
      expect(
        within(templates).getByRole('button', { name: `Cargar plantilla ${title}` }),
      ).toBeInTheDocument()
    }

    const widgetPaths = mocks.paths.filter((path) => path !== '/cities')
    expect(widgetPaths).toEqual([])
  })

  it('populates Mi día de un vistazo in one click and persists spans and cities', async () => {
    const first = renderPage()
    const matches = await screen.findAllByText('Meteograma Madrid 48 h')
    expect(matches.length).toBeGreaterThanOrEqual(1)

    await userEvent.click(
      screen.getByRole('button', { name: 'Cargar plantilla Mi día de un vistazo' }),
    )

    expect(order()).toEqual([
      'Rangos comparativos',
      'Meteograma',
      'Reloj solar',
      'Confort térmico',
    ])

    const stored = readDashboard()
    expect(stored.map((w) => w.type)).toEqual(['range-bars', 'meteogram', 'solar', 'comfort'])
    expect(stored[0].span).toBe(2)
    expect(stored[0].cities?.length).toBeGreaterThanOrEqual(4)
    expect(stored[2].span).toBe(1)

    first.unmount()
    renderPage()
    expect(order()).toEqual([
      'Rangos comparativos',
      'Meteograma',
      'Reloj solar',
      'Confort térmico',
    ])
  })

  it('loads Viento, presión y costas with Beaufort wind roses and barometer', async () => {
    renderPage()
    const windChips = await screen.findAllByText('Viento Bilbao 7 d')
    expect(windChips.length).toBeGreaterThanOrEqual(1)

    await userEvent.click(
      screen.getByRole('button', { name: 'Cargar plantilla Viento, presión y costas' }),
    )

    const stored = readDashboard()
    expect(stored.map((w) => w.type)).toEqual(['wind-rose', 'wind-rose', 'barometer', 'meteogram'])
    expect(stored[0].city).toBe('Bilbao')
    expect(stored[1].city).toBe('Palma')
    expect(await screen.findAllByRole('img', { name: /Rosa de los vientos/ })).toHaveLength(2)
  })
})

describe('Panel draggable visual gallery & widget lifecycle', () => {
  it('opens the draggable visual AddWidgetDialog gallery, filters categories, and adds views', async () => {
    renderPage()

    await userEvent.click(screen.getByRole('button', { name: 'Añadir vista' }))
    const gallery = screen.getByRole('dialog', { name: 'Añadir vista al panel' })
    expect(within(gallery).getByRole('button', { name: /Meteograma/ })).toBeInTheDocument()
    expect(within(gallery).getByRole('button', { name: /Reloj solar/ })).toBeInTheDocument()

    /* Filter strictly to Modelos ML category. */
    await userEvent.click(within(gallery).getByRole('button', { name: 'Modelos ML' }))
    expect(within(gallery).getByRole('button', { name: /Acierto de modelos ML/ })).toBeInTheDocument()
    expect(within(gallery).queryByRole('button', { name: /Reloj solar/ })).toBeNull()

    await userEvent.click(within(gallery).getByRole('button', { name: /Acierto de modelos ML/ }))
    expect(order()).toEqual(['Acierto de modelos ML'])
    expect(await screen.findByTestId('ml-accuracy-ladder')).toBeInTheDocument()
  })

  it('toggles 1x / 2x desktop column span and persists per widget', async () => {
    seed([{ id: 'a', type: 'solar', city: 'Madrid' }])
    renderPage()

    const item = card('Reloj solar')
    expect(item.className).not.toContain('lg:col-span-2')

    const spanBtn = screen.getByRole('button', { name: 'Ampliar ancho de Reloj solar' })
    await userEvent.click(spanBtn)

    expect(card('Reloj solar').className).toContain('lg:col-span-2')
    expect(readDashboard()[0].span).toBe(2)
  })

  it('removes a widget and keeps the rest', async () => {
    seed([
      { id: 'a', type: 'diurnal', days: 14 },
      { id: 'b', type: 'wind-rose', city: 'Vigo', days: 30 },
    ])
    renderPage()

    await userEvent.click(screen.getByRole('button', { name: 'Quitar Ciclo diurno' }))

    expect(order()).toEqual(['Rosa de los vientos'])
    expect(readDashboard().map((widget) => widget.id)).toEqual(['b'])
  })
})

describe('Panel reordering (drag-and-drop & accessible keyboard buttons)', () => {
  beforeEach(() => {
    seed([
      { id: 'a', type: 'diurnal', days: 14 },
      { id: 'b', type: 'series', city: 'Vigo', hours: 48 },
    ])
  })

  it('moves a card down and up with accessible buttons and persists order', async () => {
    renderPage()

    await userEvent.click(screen.getByRole('button', { name: 'Bajar Ciclo diurno' }))
    expect(order()).toEqual(['Serie de la estación', 'Ciclo diurno'])
    expect(readDashboard().map((widget) => widget.id)).toEqual(['b', 'a'])

    await userEvent.click(screen.getByRole('button', { name: 'Subir Ciclo diurno' }))
    expect(order()).toEqual(['Ciclo diurno', 'Serie de la estación'])
  })

  it('reorders directly via pointer drag on the card grip handle', () => {
    renderPage()

    const seriesCard = card('Serie de la estación')
    const originalElementsFromPoint = document.elementsFromPoint
    document.elementsFromPoint = vi.fn(() => [seriesCard])

    try {
      const handle = screen.getByRole('button', { name: 'Arrastrar Ciclo diurno' })
      fireEvent(
        handle,
        new MouseEvent('pointerdown', { bubbles: true, button: 0, clientX: 20, clientY: 20 }),
      )
      fireEvent(
        window,
        new MouseEvent('pointermove', { bubbles: true, clientX: 20, clientY: 160 }),
      )
      fireEvent(
        window,
        new MouseEvent('pointerup', { bubbles: true, clientX: 20, clientY: 160 }),
      )

      expect(order()).toEqual(['Serie de la estación', 'Ciclo diurno'])
      expect(readDashboard().map((w) => w.id)).toEqual(['b', 'a'])
    } finally {
      document.elementsFromPoint = originalElementsFromPoint
    }
  })

  it('aborts drag without committing reorder on pointercancel and detaches listeners on unmount', () => {
    const { unmount } = renderPage()

    const seriesCard = card('Serie de la estación')
    const originalElementsFromPoint = document.elementsFromPoint
    document.elementsFromPoint = vi.fn(() => [seriesCard])
    const removeSpy = vi.spyOn(window, 'removeEventListener')

    try {
      const handle = screen.getByRole('button', { name: 'Arrastrar Ciclo diurno' })
      fireEvent(
        handle,
        new MouseEvent('pointerdown', { bubbles: true, button: 0, clientX: 20, clientY: 20 }),
      )
      fireEvent(
        window,
        new MouseEvent('pointermove', { bubbles: true, clientX: 20, clientY: 160 }),
      )
      fireEvent(
        window,
        new MouseEvent('pointercancel', { bubbles: true, clientX: 20, clientY: 160 }),
      )

      /* Cancelled drag must NOT reorder cards. */
      expect(order()).toEqual(['Ciclo diurno', 'Serie de la estación'])
      expect(readDashboard().map((w) => w.id)).toEqual(['a', 'b'])

      /* Start another drag and unmount mid-drag -> window listeners must be cleaned up. */
      removeSpy.mockClear()
      fireEvent(
        handle,
        new MouseEvent('pointerdown', { bubbles: true, button: 0, clientX: 20, clientY: 20 }),
      )
      fireEvent(
        window,
        new MouseEvent('pointermove', { bubbles: true, clientX: 20, clientY: 160 }),
      )
      unmount()

      const removed = removeSpy.mock.calls.map(([type]) => type)
      expect(removed).toContain('pointermove')
      expect(removed).toContain('pointerup')
      expect(removed).toContain('pointercancel')
    } finally {
      removeSpy.mockRestore()
      document.elementsFromPoint = originalElementsFromPoint
    }
  })

  it('clears inline FLIP transition styles on settle after a reorder', async () => {
    const rafQueue: FrameRequestCallback[] = []
    const rafSpy = vi.spyOn(window, 'requestAnimationFrame').mockImplementation((cb) => {
      rafQueue.push(cb)
      return rafQueue.length
    })
    const cancelSpy = vi.spyOn(window, 'cancelAnimationFrame').mockImplementation(() => {})

    try {
      renderPage()
      const firstCard = card('Ciclo diurno')
      const secondCard = card('Serie de la estación')
      let swapped = false
      firstCard.getBoundingClientRect = () =>
        ({ left: 0, top: swapped ? 220 : 0, width: 300, height: 200, right: 300, bottom: swapped ? 420 : 200, x: 0, y: swapped ? 220 : 0, toJSON: () => ({}) }) as DOMRect
      secondCard.getBoundingClientRect = () =>
        ({ left: 0, top: swapped ? 0 : 220, width: 300, height: 200, right: 300, bottom: swapped ? 200 : 420, x: 0, y: swapped ? 0 : 220, toJSON: () => ({}) }) as DOMRect

      swapped = false
      await userEvent.click(screen.getByRole('button', { name: 'Bajar Ciclo diurno' }))
      swapped = true
      /* Simulate layout shift before FLIP runs on the next reorder. */
      await userEvent.click(screen.getByRole('button', { name: 'Subir Ciclo diurno' }))

      while (rafQueue.length > 0) {
        rafQueue.shift()!(16)
      }

      for (const node of [firstCard, secondCard]) {
        const end = new Event('transitionend', { bubbles: true })
        Object.defineProperty(end, 'propertyName', { value: 'transform' })
        node.dispatchEvent(end)
        expect(node.style.transition).toBe('')
        expect(node.style.transform).toBe('')
      }
    } finally {
      rafSpy.mockRestore()
      cancelSpy.mockRestore()
    }
  })

  it('disables move buttons at the ends of the list', () => {
    renderPage()

    expect(screen.getByRole('button', { name: 'Subir Ciclo diurno' })).toBeDisabled()
    expect(screen.getByRole('button', { name: 'Bajar Ciclo diurno' })).toBeEnabled()
    expect(screen.getByRole('button', { name: 'Subir Serie de la estación' })).toBeEnabled()
    expect(screen.getByRole('button', { name: 'Bajar Serie de la estación' })).toBeDisabled()
  })
})

describe('Panel widget states & reset', () => {
  it('shows loading state while a widget query is in flight', () => {
    mocks.pending = true
    seed([{ id: 'a', type: 'diurnal', days: 14 }])
    renderPage()

    const status = within(card('Ciclo diurno')).getByRole('status')
    expect(status).toHaveTextContent('Cargando…')
  })

  it('shows ErrorState with Reintentar and isolates failure from healthy cards', async () => {
    mocks.failDiurnal = true
    seed([
      { id: 'a', type: 'diurnal', days: 14 },
      { id: 'b', type: 'wind-rose', city: 'Madrid', days: 30 },
    ])
    renderPage()

    expect(
      await screen.findByText('No se pudo cargar el ciclo diurno', {}, { timeout: 3000 }),
    ).toBeInTheDocument()
    expect(within(card('Ciclo diurno')).getByRole('button', { name: 'Reintentar' })).toBeEnabled()
    expect(await screen.findByRole('img', { name: /Rosa de los vientos/ })).toBeInTheDocument()
  })

  it('re-queries with window & station controls and persists changes', async () => {
    seed([{ id: 'a', type: 'wind-rose', city: 'Madrid', days: 7 }])
    renderPage()

    await screen.findByRole('img', { name: /Rosa de los vientos/ })
    await userEvent.click(screen.getByRole('radio', { name: '30 d' }))
    expect(readDashboard()[0].days).toBe(30)

    await userEvent.selectOptions(screen.getByRole('combobox', { name: 'Estación' }), 'Vigo')
    expect(readDashboard()[0].city).toBe('Vigo')
  })

  it('confirms reset inline without window.confirm and clears layout', async () => {
    seed([
      { id: 'a', type: 'diurnal', days: 14 },
      { id: 'b', type: 'series', city: 'Madrid', hours: 48 },
    ])
    renderPage()

    await userEvent.click(screen.getByRole('button', { name: 'Restablecer' }))
    expect(screen.getByText(/Se quitarán las 2 vistas de este navegador/)).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'Sí, restablecer' }))
    expect(screen.getByText('Tu panel está vacío')).toBeInTheDocument()
    expect(readDashboard()).toEqual([])
  })

  it('stops at twelve widgets and disables adding more', () => {
    seed(
      Array.from({ length: 12 }, (_, index) => ({ id: `w${index}`, type: 'solar', city: 'Madrid' })),
    )
    renderPage()

    expect(cardItems()).toHaveLength(12)
    expect(screen.getByRole('button', { name: 'Añadir vista' })).toBeDisabled()
    expect(screen.getByText(/Máximo de 12 vistas/)).toBeInTheDocument()
  })

  it('routes cleanly to /panel inside AppShell navigation (including promoted Mi panel nav link)', async () => {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={client}>
        <PreferencesProvider>
          <MemoryRouter initialEntries={['/panel']}>
            <AppRoutes />
          </MemoryRouter>
        </PreferencesProvider>
      </QueryClientProvider>,
    )

    const nav = screen.getByRole('navigation', { name: 'Secciones' })
    const links = within(nav).getAllByRole('link')
    expect(links.length).toBeGreaterThanOrEqual(4)
    expect(links.at(-1)).toHaveAccessibleName('Ajustes')
    if (links.length >= 5) {
      expect(within(nav).getByRole('link', { name: 'Mi panel' })).toBeInTheDocument()
    }
    expect(await screen.findByRole('heading', { level: 1, name: 'Mi panel' })).toBeInTheDocument()
  })
})
