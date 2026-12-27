import { fireEvent, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter, useLocation } from 'react-router-dom'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { CurrentWeather } from '@/api/schemas'
import { PreferencesProvider } from '@/app/preferences'
import { StationTable, type StationRow } from '@/features/overview/StationTable'

afterEach(() => {
  localStorage.clear()
})

const STATION: CurrentWeather = {
  city: 'Madrid',
  latitude: 40.42,
  longitude: -3.7,
  temperature: 21.5,
  apparent_temperature: 21,
  humidity: 40,
  pressure: 1015,
  wind_speed: 10,
  wind_direction: 180,
  precipitation: 0,
  cloud_cover: 10,
  weather_code: 0,
  is_day: 1,
  observed_at: '2026-09-25T10:00:00Z',
}

function LocationProbe() {
  const location = useLocation()
  return <output data-testid="location">{location.pathname + location.search}</output>
}

function renderTable(
  rows: StationRow[] = [{ name: 'Madrid', station: STATION }],
  search = '/',
  selectedCity: string | null = null,
) {
  return render(
    <MemoryRouter initialEntries={[search]}>
      <PreferencesProvider>
        <StationTable rows={rows} selectedCity={selectedCity} />
        <LocationProbe />
      </PreferencesProvider>
    </MemoryRouter>,
  )
}

describe('StationTable navigation', () => {
  it('opens the station page from the row link', async () => {
    renderTable()
    const link = screen.getByRole('link', { name: 'Madrid' })
    expect(link).toHaveAttribute('href', '/estaciones?city=Madrid')

    await userEvent.click(link)

    expect(screen.getByTestId('location')).toHaveTextContent('/estaciones?city=Madrid')
  })

  it('opens the station page from the keyboard', async () => {
    renderTable()
    const link = screen.getByRole('link', { name: 'Madrid' })
    link.focus()
    await userEvent.keyboard('{Enter}')
    expect(screen.getByTestId('location')).toHaveTextContent('/estaciones?city=Madrid')
  })

  it('keeps the params the surface carries', () => {
    renderTable(undefined, '/?hours=72')
    expect(screen.getByRole('link', { name: 'Madrid' })).toHaveAttribute(
      'href',
      '/estaciones?hours=72&city=Madrid',
    )
  })
})

describe('StationTable day/night labels', () => {
  it('uses each station’s own is_day, not the viewer clock', () => {
    renderTable([
      { name: 'Madrid', station: { ...STATION, city: 'Madrid', is_day: 1 } },
      { name: 'Pasadena', station: { ...STATION, city: 'Pasadena', is_day: 0 } },
    ])
    const madrid = screen.getByRole('row', { name: /Madrid/ })
    expect(within(madrid).getByText('Despejado')).toBeInTheDocument()
    const pasadena = screen.getByRole('row', { name: /Pasadena/ })
    expect(within(pasadena).getByText('Cielo despejado (noche)')).toBeInTheDocument()
  })
})

describe('StationTable data age and sorting', () => {
  const older = {
    ...STATION,
    city: 'Sevilla',
    temperature: 25,
    observed_at: new Date(Date.now() - 3 * 3_600_000).toISOString(),
  }
  const newer = {
    ...STATION,
    city: 'Madrid',
    temperature: 20,
    observed_at: new Date(Date.now() - 10 * 60_000).toISOString(),
  }

  function renderRows() {
    return renderTable([
      { name: 'Sevilla', station: older },
      { name: 'Madrid', station: newer },
    ])
  }

  it('surfaces the age of each row from its own observed_at', () => {
    renderRows()
    const sevilla = screen.getByRole('row', { name: /Sevilla/ })
    expect(within(sevilla).getByText(/hace 3 h/)).toBeInTheDocument()
    const madrid = screen.getByRole('row', { name: /Madrid/ })
    expect(within(madrid).getByText(/hace 10 min/)).toBeInTheDocument()
  })

  /**
   * S10: the per-row age stays (it answers "when did *this* station report",
   * which the network-wide line on Resumen cannot); the ok/neutral `StatusDot`
   * beside it goes, because it restated the same age in colour only. `StatusDot`
   * is the only `h-1.5` box in the primitive set.
   */
  it('prints the age as text and not as a status dot', () => {
    renderRows()
    const sevilla = screen.getByRole('row', { name: /Sevilla/ })
    expect(within(sevilla).getByText(/hace 3 h/)).toBeInTheDocument()
    expect(sevilla.querySelector('[class*="h-1.5"]')).toBeNull()
  })

  it('sorts by temperature, age and name with accessible aria-sort attributes', async () => {
    renderRows()
    /* Data rows carry the station link; the header and filter rows do not. */
    const dataRows = () =>
      screen.getAllByRole('row').filter((row) => row.querySelector('a') !== null)
    const headerOf = (name: string) => screen.getByRole('button', { name }).closest('th')

    expect(dataRows()[0].textContent).toContain('Madrid')
    expect(headerOf('Estación')).toHaveAttribute('aria-sort', 'ascending')

    await userEvent.click(screen.getByRole('button', { name: 'Temp.' }))
    expect(dataRows()[0].textContent).toContain('Sevilla')
    expect(headerOf('Temp.')).toHaveAttribute('aria-sort', 'descending')

    /* Age sort: ascending puts freshest (Madrid, 10 min) first; clicking again puts oldest (Sevilla, 3 h) first. */
    await userEvent.click(screen.getByRole('button', { name: 'Último dato' }))
    expect(dataRows()[0].textContent).toContain('Madrid')
    expect(headerOf('Último dato')).toHaveAttribute('aria-sort', 'ascending')

    await userEvent.click(screen.getByRole('button', { name: 'Último dato' }))
    expect(dataRows()[0].textContent).toContain('Sevilla')
    expect(headerOf('Último dato')).toHaveAttribute('aria-sort', 'descending')
  })

  it('sorts by predicted rain and wind speed on wide viewports with accessible aria-sort', async () => {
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
    try {
      renderTable([
        {
          name: 'Madrid',
          station: { ...STATION, city: 'Madrid', wind_speed: 8 },
          predictedRain: 0.12,
        },
        {
          name: 'Bilbao',
          station: { ...STATION, city: 'Bilbao', wind_speed: 32 },
          predictedRain: 0.74,
        },
      ])

      const dataRows = () =>
        screen.getAllByRole('row').filter((row) => row.querySelector('a') !== null)

      const rainBtn = screen.getByRole('button', { name: 'Lluvia prev.' })
      await userEvent.click(rainBtn)
      expect(dataRows()[0].textContent).toContain('Bilbao')
      expect(dataRows()[0].textContent).toContain('74%')
      expect(rainBtn.closest('th')).toHaveAttribute('aria-sort', 'descending')

      const windBtn = screen.getByRole('button', { name: 'Viento' })
      await userEvent.click(windBtn)
      expect(dataRows()[0].textContent).toContain('Bilbao')
      expect(windBtn.closest('th')).toHaveAttribute('aria-sort', 'descending')

      await userEvent.click(windBtn)
      expect(dataRows()[0].textContent).toContain('Madrid')
      expect(windBtn.closest('th')).toHaveAttribute('aria-sort', 'ascending')
    } finally {
      window.matchMedia = originalMatchMedia
    }
  })
})

describe('StationTable craft, sticky header and non-::before row interaction', () => {
  it('uses cell-level hover/selection styling without relying on tr::before or stretched link overlays', () => {
    const { container } = renderTable(undefined, '/', 'Madrid')
    const row = screen.getByRole('row', { name: /Madrid/ })
    const cells = row.querySelectorAll('td')

    /* Row carries the shared `.row-hover` class (cell-based in index.css) and
       `data-selected`, with zero `relative` stretched-link pseudo-cells. */
    expect(row.className).toContain('row-hover')
    expect(row.className).not.toContain('relative')
    expect(row).toHaveAttribute('data-selected', 'true')
    expect(row.className).not.toContain('hover:bg-panel-2')
    expect(row.className).not.toMatch(/(^|\s)(transition-(all|colors)|translate-|scale-)/)

    /* Every cell carries the non-cell group hover/selected tint and first cell carries the inset accent. */
    expect(cells.length).toBeGreaterThanOrEqual(3)
    expect(cells[0].className).toContain('group-data-[selected=true]:bg-accent-soft')
    expect(cells[0].className).toContain('shadow-[inset_2px_0_0_var(--accent)]')

    /* Sticky thead has a crisp opaque surface backdrop, compact text-label typography, and no min-w-[30rem] blow-out. */
    const thead = container.querySelector('thead')
    expect(thead?.className).toContain('sticky')
    expect(thead?.className).toContain('bg-panel')
    const table = container.querySelector('table')
    expect(table?.className).toContain('text-label')
    expect(table?.className).not.toContain('min-w-[30rem]')
    expect(table?.style.minWidth).toBe('')
    const region = screen.getByRole('region', { name: 'Tabla de estaciones' })
    expect(region.className).toContain('overflow-x-hidden')
  })

  it('supports direct keyboard column reorder, border resize, double-click auto-fit, and inline reset', async () => {
    const { container } = renderTable([
      { name: 'Madrid', station: STATION, predictedRain: 0.25 },
      { name: 'Sevilla', station: { ...STATION, city: 'Sevilla', temperature: 29.4 }, predictedRain: 0 },
    ])

    const colIds = () =>
      Array.from(container.querySelectorAll<HTMLTableCellElement>('thead th[data-col-id]')).map(
        (th) => th.dataset.colId,
      )
    const initialCols = colIds()
    expect(initialCols[0]).toBe('name')
    expect(initialCols[1]).toBe('temperature')
    expect(initialCols.at(-1)).toBe('age')

    /* Alt+ArrowLeft moves Temp. before Estación and preserves aria-sort. */
    const tempTh = screen.getByRole('button', { name: 'Temp.' }).closest('th') as HTMLTableCellElement
    fireEvent.keyDown(tempTh, { key: 'ArrowLeft', altKey: true })
    expect(colIds()).toEqual(['temperature', 'name', ...initialCols.slice(2)])
    expect(screen.getByRole('button', { name: 'Estación' }).closest('th')).toHaveAttribute(
      'aria-sort',
      'ascending',
    )

    /* Separator ArrowRight resizes column width directly on its <col> and exposes inline reset. */
    const separator = screen.getByRole('separator', { name: 'Cambiar ancho de Temp.' })
    separator.focus()
    fireEvent.keyDown(separator, { key: 'ArrowRight' })
    expect(separator).toHaveAttribute('aria-valuenow', '94')
    expect(container.querySelector<HTMLTableColElement>('col[data-col-id="temperature"]')?.style.width).toBe(
      '94px',
    )

    /* Double-clicking a column border triggers auto-fit cleanly. */
    fireEvent.doubleClick(separator)
    expect(Number(separator.getAttribute('aria-valuenow'))).toBeGreaterThanOrEqual(68)

    /* Inline reset restores default order and widths. */
    await userEvent.click(screen.getByRole('button', { name: 'Restablecer columnas' }))
    expect(colIds()).toEqual(initialCols)
  })

  it('renders a quantitative temperature-ramp micro-swatch beside each observed temperature', () => {
    renderTable()
    const swatch = screen.getByTestId('temp-swatch')
    expect(swatch).toHaveAttribute('aria-hidden', 'true')
    expect(swatch.style.backgroundColor).toMatch(/^var\(--temp-[1-7]\)$/)
  })

  it('opens the station page when clicking anywhere on the row (not just the city link)', async () => {
    renderTable()
    await userEvent.click(screen.getByText('21,5°'))
    expect(screen.getByTestId('location')).toHaveTextContent('/estaciones?city=Madrid')
  })

  it('detaches active column drag and resize window listeners on unmount', () => {
    const removeSpy = vi.spyOn(window, 'removeEventListener')
    try {
      const { unmount } = renderTable()
      const tempTh = screen.getByRole('button', { name: 'Temp.' }).closest('th') as HTMLTableCellElement
      removeSpy.mockClear()
      fireEvent(
        tempTh,
        new MouseEvent('pointerdown', { bubbles: true, button: 0, clientX: 180, clientY: 16 }),
      )
      unmount()

      const removed = removeSpy.mock.calls.map(([type]) => type)
      expect(removed).toContain('pointermove')
      expect(removed).toContain('pointerup')
      expect(removed).toContain('pointercancel')
      expect(removed).toContain('keydown')
    } finally {
      removeSpy.mockRestore()
    }
  })

  it('snapshots rendered pixel widths of sibling columns on first border resize to avoid a percent-to-px jolt', () => {
    const { container } = renderTable([
      { name: 'Madrid', station: STATION, predictedRain: 0.25 },
      { name: 'Sevilla', station: { ...STATION, city: 'Sevilla', temperature: 29.4 }, predictedRain: 0 },
    ])

    const renderedWidths: Record<string, number> = {
      name: 343,
      temperature: 171,
      rain: 196,
      wind: 229,
      age: 211,
    }
    for (const th of container.querySelectorAll<HTMLTableCellElement>('thead th[data-col-id]')) {
      const id = th.dataset.colId ?? ''
      const width = renderedWidths[id] ?? 120
      vi.spyOn(th, 'getBoundingClientRect').mockReturnValue({
        x: 0,
        y: 0,
        top: 0,
        left: 0,
        right: width,
        bottom: 32,
        width,
        height: 32,
        toJSON: () => ({}),
      })
    }

    const separator = screen.getByRole('separator', { name: 'Cambiar ancho de Temp.' })
    fireEvent(
      separator,
      new MouseEvent('pointerdown', { bubbles: true, button: 0, clientX: 500, clientY: 16 }),
    )
    fireEvent(
      window,
      new MouseEvent('pointermove', { bubbles: true, clientX: 580, clientY: 16 }),
    )
    fireEvent(
      window,
      new MouseEvent('pointerup', { bubbles: true, clientX: 580, clientY: 16 }),
    )

    /* Temp. lands cleanly at 171 + 80 = 251 px while siblings retain their snapshotted pixel widths. */
    expect(separator).toHaveAttribute('aria-valuenow', '251')
    expect(container.querySelector<HTMLTableColElement>('col[data-col-id="temperature"]')?.style.width).toBe(
      '251px',
    )
    expect(container.querySelector<HTMLTableColElement>('col[data-col-id="name"]')?.style.width).toBe(
      '343px',
    )
    expect(container.querySelector<HTMLTableColElement>('col[data-col-id="age"]')?.style.width).toBe(
      '211px',
    )
  })
})
