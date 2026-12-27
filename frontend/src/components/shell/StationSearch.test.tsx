import { QueryClient, QueryClientProvider, useQuery } from '@tanstack/react-query'
import { act, fireEvent, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { MemoryRouter, useLocation } from 'react-router-dom'

import { queryKeys } from '@/api/queries'
import { PreferencesProvider } from '@/app/preferences'
import { StationSearch } from '@/components/shell/StationSearch'

vi.mock('@/api/queries', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@/api/queries')>()
  return {
    ...actual,
    useCities: () => ({ data: [{ name: 'Madrid' }, { name: 'Sevilla' }], isLoading: false }),
  }
})

function LocationProbe() {
  const location = useLocation()
  return <output data-testid="location">{location.pathname + location.search}</output>
}

function renderSearch(entry = '/benchmark?range=48', client?: QueryClient) {
  const content = (
    <MemoryRouter initialEntries={[entry]}>
      <StationSearch />
      <LocationProbe />
    </MemoryRouter>
  )
  return render(
    client ? (
      <QueryClientProvider client={client}>
        <PreferencesProvider>{content}</PreferencesProvider>
      </QueryClientProvider>
    ) : (
      content
    ),
  )
}

function setCoarsePointer(matches: boolean) {
  window.matchMedia = vi.fn().mockImplementation(
    (query: string) =>
      ({
        matches: query === '(pointer: coarse)' ? matches : false,
        media: query,
        onchange: null,
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
        addListener: vi.fn(),
        removeListener: vi.fn(),
        dispatchEvent: vi.fn(),
      }) as unknown as MediaQueryList,
  )
}

afterEach(() => {
  setCoarsePointer(false)
  localStorage.clear()
})

describe('StationSearch', () => {
  it('keeps the surface params when a station is chosen', async () => {
    renderSearch()
    await userEvent.click(screen.getByRole('combobox', { name: 'Buscar estación' }))
    await userEvent.click(screen.getByRole('button', { name: 'Madrid' }))
    expect(screen.getByTestId('location')).toHaveTextContent('/estaciones?range=48&city=Madrid')
  })

  it('ignores the / shortcut with Ctrl/Meta/Alt and inside editable fields, while accepting Shift+/ for Spanish/European keyboards', () => {
    renderSearch()
    const input = screen.getByRole('combobox', { name: 'Buscar estación' })

    fireEvent.keyDown(document.body, { key: '/', ctrlKey: true })
    expect(input).not.toHaveFocus()
    fireEvent.keyDown(document.body, { key: '/', metaKey: true })
    expect(input).not.toHaveFocus()
    fireEvent.keyDown(document.body, { key: '/', altKey: true })
    expect(input).not.toHaveFocus()

    const textarea = document.createElement('textarea')
    document.body.appendChild(textarea)
    fireEvent.keyDown(textarea, { key: '/' })
    expect(input).not.toHaveFocus()
    fireEvent.keyDown(textarea, { key: '/', shiftKey: true })
    expect(input).not.toHaveFocus()

    /* Spanish/European QWERTY produces `/` via Shift+7 (`shiftKey: true`). */
    fireEvent.keyDown(document.body, { key: '/', code: 'Digit7', shiftKey: true })
    expect(input).toHaveFocus()
    expect(screen.getByRole('listbox')).toHaveAttribute('data-instant', 'true')

    /* Close and verify bare `/` (US layout, `shiftKey: false`) still works too. */
    fireEvent.keyDown(input, { key: 'Escape' })
    expect(input).not.toHaveFocus()
    fireEvent.keyDown(document.body, { key: '/' })
    expect(input).toHaveFocus()

    textarea.remove()
  })

  it('shows a single non-colliding shortcut hint on fine pointers and hides it on touch', async () => {
    setCoarsePointer(false)
    const { container, unmount } = renderSearch()
    const input = screen.getByRole('combobox', { name: 'Buscar estación' })

    expect([...container.querySelectorAll('kbd')].map((node) => node.textContent)).toEqual([
      expect.stringMatching(/^(Ctrl K|⌘K)$/),
    ])
    expect(input).toHaveAttribute('title', expect.stringContaining('atajos: /'))

    await userEvent.type(input, 'Ma')

    /* One trailing slot: the hint gives way to the clear button. */
    expect(container.querySelectorAll('kbd')).toHaveLength(0)
    expect(screen.getByRole('button', { name: 'Limpiar búsqueda' })).toBeInTheDocument()
    unmount()

    /* On coarse touch pointers, keyboard hints stay hidden. */
    setCoarsePointer(true)
    const touch = renderSearch()
    expect(touch.container.querySelectorAll('kbd')).toHaveLength(0)
  })

  it('renders a visible 0-result empty state and announces result counts', async () => {
    renderSearch()
    const input = screen.getByRole('combobox', { name: 'Buscar estación' })

    await userEvent.click(input)
    expect(screen.getByText('2 estaciones')).toBeInTheDocument()

    await userEvent.type(input, 'Ma')
    expect(screen.getByText('1 estación')).toBeInTheDocument()

    await userEvent.type(input, 'dridx')
    expect(screen.getByText('Sin coincidencias')).toBeInTheDocument()
    expect(screen.getByRole('listbox')).toHaveTextContent('Sin coincidencias para «Madridx»')
  })

  it('renders live cached station temperatures with zero extra network calls', async () => {
    const client = new QueryClient()
    client.setQueryData(queryKeys.stations, {
      data: {
        count: 2,
        stations: [
          { city: 'Madrid', temperature: 21.4, observed_at: '2026-12-17T10:00:00Z' },
          { city: 'Sevilla', temperature: 24.8, observed_at: '2026-12-17T10:00:00Z' },
        ],
      },
      dataAgeSeconds: 60,
    })

    renderSearch('/', client)
    await userEvent.click(screen.getByRole('combobox', { name: 'Buscar estación' }))
    const list = screen.getByRole('listbox')
    expect(within(list).getByText('21,4°')).toBeInTheDocument()
    expect(within(list).getByText('24,8°')).toBeInTheDocument()
  })

  it('supports quick navigation to /sistema and /panel', async () => {
    renderSearch('/')
    const input = screen.getByRole('combobox', { name: 'Buscar estación' })

    await userEvent.click(input)
    await userEvent.type(input, 'panel')
    fireEvent.keyDown(input, { key: 'Enter' })
    expect(screen.getByTestId('location')).toHaveTextContent('/panel')

    await userEvent.click(input)
    await userEvent.type(input, 'sistema')
    fireEvent.keyDown(input, { key: 'Enter' })
    expect(screen.getByTestId('location')).toHaveTextContent('/sistema')
  })

  it('closes on Escape and blurs the field so single-key shortcuts like ? work immediately', async () => {
    renderSearch()
    const input = screen.getByRole('combobox', { name: 'Buscar estación' })
    await userEvent.click(input)
    expect(screen.getByRole('listbox')).toBeInTheDocument()

    /* Focus may have travelled into the options with Tab. */
    const option = screen.getByRole('button', { name: 'Madrid' })
    option.focus()
    fireEvent.keyDown(option, { key: 'Escape' })

    expect(screen.queryByRole('listbox')).not.toBeInTheDocument()
    expect(input).not.toHaveFocus()

    /* Also blurs when Escape is pressed directly from the combobox input. */
    await userEvent.click(input)
    expect(input).toHaveFocus()
    fireEvent.keyDown(input, { key: 'Escape' })
    expect(screen.queryByRole('listbox')).not.toBeInTheDocument()
    expect(input).not.toHaveFocus()
  })

  it('moves the active option with the arrow keys without animating it', async () => {
    renderSearch()
    const input = screen.getByRole('combobox', { name: 'Buscar estación' })
    await userEvent.click(input)

    expect(input).toHaveAttribute('aria-activedescendant', 'station-search-option-0')

    fireEvent.keyDown(input, { key: 'ArrowDown' })

    expect(input).toHaveAttribute('aria-activedescendant', 'station-search-option-1')
    const active = screen.getByRole('option', { selected: true })
    expect(active).toHaveTextContent('Sevilla')
    /* A keyboard highlight swap is instant: no transition on the option. */
    expect(within(active).getByRole('button').className).not.toMatch(
      /transition|duration-|ease-|animate/,
    )
  })

  it('is the single search for ⌘K / Ctrl-K, opening from any focus position and toggling closed when already active', () => {
    renderSearch()
    const input = screen.getByRole('combobox', { name: 'Buscar estación' })

    /* A field elsewhere in the shell does not swallow the global command. */
    const select = document.createElement('select')
    document.body.appendChild(select)
    select.focus()
    fireEvent.keyDown(select, { key: 'k', ctrlKey: true })
    expect(input).toHaveFocus()
    expect(screen.getByRole('listbox')).toBeInTheDocument()
    select.remove()

    /* Pressing Ctrl+K again while already open & focused toggles the palette closed and blurs. */
    fireEvent.keyDown(input, { key: 'k', ctrlKey: true })
    expect(screen.queryByRole('listbox')).not.toBeInTheDocument()
    expect(input).not.toHaveFocus()

    /* Cmd+K (Meta+K) reopens cleanly even with uppercase K. */
    fireEvent.keyDown(document.body, { key: 'K', metaKey: true })
    expect(input).toHaveFocus()
    expect(screen.getByRole('listbox')).toBeInTheDocument()

    /* Escape closes cleanly even if focus moved outside the palette container. */
    input.blur()
    fireEvent.keyDown(window, { key: 'Escape' })
    expect(screen.queryByRole('listbox')).not.toBeInTheDocument()
  })

  it('opens instantaneously without popover-surface transform lag on / and Ctrl/Cmd+K, while keeping popover motion on pointer clicks', async () => {
    renderSearch()
    const input = screen.getByRole('combobox', { name: 'Buscar estación' })

    /* Pointer click keeps the subtle popover-surface enter. */
    await userEvent.click(input)
    const clickList = screen.getByRole('listbox')
    expect(clickList.className).toContain('popover-surface')
    expect(clickList).not.toHaveAttribute('data-instant')

    /* Escape closes while keeping focus on input; Ctrl+K reopens instantaneously. */
    fireEvent.keyDown(input, { key: 'Escape' })
    expect(screen.queryByRole('listbox')).not.toBeInTheDocument()

    fireEvent.keyDown(input, { key: 'k', ctrlKey: true })
    const ctrlKList = screen.getByRole('listbox')
    expect(ctrlKList.className).not.toContain('popover-surface')
    expect(ctrlKList).toHaveAttribute('data-instant', 'true')

    /* Bare `/` from document.body also opens instantaneously. */
    fireEvent.keyDown(input, { key: 'Escape' })
    input.blur()
    fireEvent.keyDown(document.body, { key: '/' })
    const slashList = screen.getByRole('listbox')
    expect(slashList.className).not.toContain('popover-surface')
    expect(slashList).toHaveAttribute('data-instant', 'true')

    /* Subsequent pointer click after closing restores popover-surface. */
    fireEvent.keyDown(input, { key: 'Escape' })
    await userEvent.click(input)
    expect(screen.getByRole('listbox').className).toContain('popover-surface')
  })

  it('toggles map layers via meteoml.layers.v1 + CustomEvent(meteoml:layer-toggle) and navigates to MLOps routes', async () => {
    const events: CustomEvent[] = []
    const onToggle = (event: Event) => events.push(event as CustomEvent)
    window.addEventListener('meteoml:layer-toggle', onToggle)

    try {
      renderSearch('/')
      const input = screen.getByRole('combobox', { name: 'Buscar estación' })

      /* Toggle Edificios 3D layer from palette. */
      await userEvent.click(input)
      await userEvent.type(input, 'edificios 3d')
      fireEvent.keyDown(input, { key: 'Enter' })

      expect(events).toHaveLength(1)
      expect(events[0].detail).toMatchObject({ id: 'buildings-3d', visible: true })
      const stored = JSON.parse(localStorage.getItem('meteoml.layers.v1') ?? '{}')
      expect(stored.version).toBe(1)
      expect(stored.layers).toContainEqual(
        expect.objectContaining({ id: 'buildings-3d', visible: true }),
      )

      /* Toggle Radar precipitaciones layer from palette. */
      await userEvent.click(input)
      await userEvent.type(input, 'radar precipitaciones')
      expect(
        within(screen.getByRole('listbox')).getByText('Capa: Radar precipitaciones'),
      ).toBeInTheDocument()
      fireEvent.keyDown(input, { key: 'Enter' })
      expect(events).toHaveLength(2)
      expect(events[1].detail).toMatchObject({ id: 'radar', visible: true })

      /* Jump to Model Diff Arena and Observabilidad directly. */
      await userEvent.click(input)
      await userEvent.type(input, 'arena diff')
      fireEvent.keyDown(input, { key: 'Enter' })
      expect(screen.getByTestId('location')).toHaveTextContent('/sistema?tab=modelos&compare=auto')

      await userEvent.click(input)
      await userEvent.type(input, 'observabilidad')
      fireEvent.keyDown(input, { key: 'Enter' })
      expect(screen.getByTestId('location')).toHaveTextContent('/sistema?tab=observabilidad')
    } finally {
      window.removeEventListener('meteoml:layer-toggle', onToggle)
    }
  })

  it('executes workspace actions: toggle theme, open ? shortcuts, and reset floating windows', async () => {
    const client = new QueryClient()
    const shortcutsEvents: Event[] = []
    const resetEvents: Event[] = []
    const onShortcuts = (event: Event) => shortcutsEvents.push(event)
    const onReset = (event: Event) => resetEvents.push(event)
    window.addEventListener('meteoml:shortcuts-toggle', onShortcuts)
    window.addEventListener('meteoml:spatial-reset', onReset)

    try {
      localStorage.setItem(
        'meteoml.spatial.v1',
        JSON.stringify({ version: 1, windows: { a: { x: 20, y: 20, minimized: false } } }),
      )
      renderSearch('/', client)
      const input = screen.getByRole('combobox', { name: 'Buscar estación' })

      /* Toggle theme flips document dark class / stored preference. */
      const wasDark = document.documentElement.classList.contains('dark')
      await userEvent.click(input)
      await userEvent.type(input, 'alternar tema')
      fireEvent.keyDown(input, { key: 'Enter' })
      expect(document.documentElement.classList.contains('dark')).toBe(!wasDark)

      /* Open ? shortcuts dispatches meteoml:shortcuts-toggle. */
      await userEvent.click(input)
      await userEvent.type(input, 'atajos')
      fireEvent.keyDown(input, { key: 'Enter' })
      expect(shortcutsEvents).toHaveLength(1)

      /* Reset floating windows clears meteoml.spatial.v1 and dispatches reset event. */
      await userEvent.click(input)
      await userEvent.type(input, 'restaurar ventanas')
      fireEvent.keyDown(input, { key: 'Enter' })
      expect(resetEvents).toHaveLength(1)
      expect(localStorage.getItem('meteoml.spatial.v1')).toBeNull()

      /* Switch navigation layout directly from the command palette and blur so compact rail collapses cleanly. */
      await userEvent.click(input)
      await userEvent.type(input, 'barra superior')
      fireEvent.keyDown(input, { key: 'Enter' })
      expect(localStorage.getItem('meteoml.navLayout')).toBe('topbar')
      expect(document.documentElement.dataset.navLayout).toBe('topbar')
      expect(input).not.toHaveFocus()
    } finally {
      window.removeEventListener('meteoml:shortcuts-toggle', onShortcuts)
      window.removeEventListener('meteoml:spatial-reset', onReset)
    }
  })

  it('never triggers React setState-during-render when sibling routes subscribe to stations queries', async () => {
    const consoleError = vi.spyOn(console, 'error').mockImplementation(() => {})
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

    function SiblingStationsReader() {
      useQuery({
        queryKey: ['stations', 'map'],
        queryFn: async () => ({ type: 'FeatureCollection', features: [] }),
        enabled: false,
      })
      return null
    }

    try {
      render(
        <QueryClientProvider client={client}>
          <PreferencesProvider>
            <MemoryRouter initialEntries={['/']}>
              <StationSearch />
              <SiblingStationsReader />
            </MemoryRouter>
          </PreferencesProvider>
        </QueryClientProvider>,
      )

      const renderWarnings = consoleError.mock.calls.filter((args) =>
        String(args[0]).includes('Cannot update a component'),
      )
      expect(renderWarnings).toEqual([])

      /* Subsequent cache updates still flow into the palette asynchronously via microtask. */
      await act(async () => {
        client.setQueryData(queryKeys.stations, {
          data: {
            count: 1,
            stations: [{ city: 'Madrid', temperature: 19.6, observed_at: '2026-12-17T10:00:00Z' }],
          },
          dataAgeSeconds: 10,
        })
        await Promise.resolve()
      })

      await userEvent.click(screen.getByRole('combobox', { name: 'Buscar estación' }))
      expect(within(screen.getByRole('listbox')).getByText('19,6°')).toBeInTheDocument()
    } finally {
      consoleError.mockRestore()
    }
  })

  it('aligns weather-fx defaultVisible=false, enforces exclusiveGroup=surface, and avoids clobbering via layers-sync', async () => {
    const toggleEvents: CustomEvent[] = []
    const syncEvents: Event[] = []
    const onToggle = (event: Event) => toggleEvents.push(event as CustomEvent)
    const onSync = (event: Event) => syncEvents.push(event)
    window.addEventListener('meteoml:layer-toggle', onToggle)
    window.addEventListener('meteoml:layers-sync', onSync)

    try {
      localStorage.setItem(
        'meteoml.layers.v1',
        JSON.stringify({
          version: 1,
          layers: [
            { id: 'ml-skill', visible: true, opacity: 0.65 },
            { id: 'thermal', visible: false, opacity: 0.38 },
          ],
        }),
      )

      renderSearch('/')
      const input = screen.getByRole('combobox', { name: 'Buscar estación' })

      /* weather-fx defaults to OFF to match layer-catalog.ts. */
      await userEvent.click(input)
      await userEvent.type(input, 'clima en vivo')
      expect(within(screen.getByRole('listbox')).getByText('OFF')).toBeInTheDocument()

      /* Toggling Campo térmico turns OFF ml-skill in storage and only dispatches layer-toggle. */
      await userEvent.clear(input)
      await userEvent.type(input, 'campo termico')
      fireEvent.keyDown(input, { key: 'Enter' })

      expect(toggleEvents).toHaveLength(1)
      expect(toggleEvents[0].detail).toMatchObject({ id: 'thermal', visible: true })
      expect(syncEvents).toHaveLength(0)

      const stored = JSON.parse(localStorage.getItem('meteoml.layers.v1') ?? '{}')
      expect(stored.layers).toContainEqual(expect.objectContaining({ id: 'thermal', visible: true }))
      expect(stored.layers).toContainEqual(expect.objectContaining({ id: 'ml-skill', visible: false }))
    } finally {
      window.removeEventListener('meteoml:layer-toggle', onToggle)
      window.removeEventListener('meteoml:layers-sync', onSync)
    }
  })

  it('exposes data-command-palette-open while open and hides shortcut kbd in compact rail from lg upward', async () => {
    const { container } = render(
      <MemoryRouter initialEntries={['/']}>
        <StationSearch compact />
      </MemoryRouter>,
    )

    expect(container.querySelector('[data-command-palette-open="true"]')).toBeNull()
    expect(container.querySelector('kbd')?.parentElement?.className).toContain('lg:hidden')

    const input = screen.getByRole('combobox', { name: 'Buscar estación' })
    expect(input.className).toContain('lg:group-focus-within/search:pl-8')
    await userEvent.click(input)
    expect(container.querySelector('[data-command-palette-open="true"]')).not.toBeNull()

    fireEvent.keyDown(input, { key: 'Escape' })
    expect(container.querySelector('[data-command-palette-open="true"]')).toBeNull()
  })
})
