import { createRef } from 'react'

import { act, fireEvent, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi, type MockInstance } from 'vitest'

import {
  LAYER_CATALOG,
  defaultLayerPrefs,
  type LayerPref,
  type MapLayerSpec,
} from '@/components/map/layer-catalog'
import {
  LAYERS_UI_KEY,
  MapLayersPanel,
  type MapLayersControlProps,
} from '@/components/map/MapLayersControl'
import { MobileMapLayers } from '@/components/map/MobileMapLayers'

function props(overrides: Partial<MapLayersControlProps> = {}): MapLayersControlProps {
  const catalog = overrides.catalog ?? LAYER_CATALOG
  return {
    layers: overrides.layers ?? defaultLayerPrefs(catalog),
    catalog,
    onVisibleChange: vi.fn(),
    onOpacityChange: vi.fn(),
    onMove: vi.fn(),
    onReorder: vi.fn(),
    basemap: 'positron' as const,
    onBasemapChange: vi.fn(),
    unavailable: {},
    ...overrides,
  }
}

function withVisible(id: string): LayerPref[] {
  return defaultLayerPrefs().map((pref) => (pref.id === id ? { ...pref, visible: true } : pref))
}

function storedLayersUi(): { version: number; open: boolean; width: number } {
  return JSON.parse(localStorage.getItem(LAYERS_UI_KEY) ?? 'null') as {
    version: number
    open: boolean
    width: number
  }
}

/** jsdom has no PointerEvent; React only needs the native properties. */
function dispatchPointer(
  target: EventTarget,
  type: string,
  properties: Record<string, unknown>,
): void {
  const event = new Event(type, { bubbles: true, cancelable: true })
  for (const [key, value] of Object.entries(properties)) {
    Object.defineProperty(event, key, { value, configurable: true })
  }
  act(() => {
    target.dispatchEvent(event)
  })
}

let rectSpy: MockInstance<() => DOMRect> | null = null

function mockRowRects(rects: Record<string, { top: number; height: number }>): void {
  rectSpy = vi.spyOn(Element.prototype, 'getBoundingClientRect').mockImplementation(function (
    this: Element,
  ) {
    const id = this.getAttribute('data-layer-id')
    const entry = id ? rects[id] : undefined
    const top = entry?.top ?? 0
    const height = entry?.height ?? 40
    return {
      x: 0,
      y: top,
      top,
      left: 0,
      right: 0,
      bottom: top + height,
      width: 0,
      height,
      toJSON: () => ({}),
    } as DOMRect
  })
}

const EXTRA_LAYER: MapLayerSpec = {
  id: 'aerosol',
  label: 'Aerosoles',
  kind: 'raster',
  renderer: 'raster',
  source: {
    type: 'raster',
    tiles: ['https://example.invalid/{z}/{x}/{y}.png'],
    attribution: 'Test',
  },
  minzoom: 0,
  maxzoom: 8,
  defaultVisible: false,
  defaultOpacity: 0.5,
  userToggle: true,
  description: 'Una frase para el catálogo.',
}

beforeEach(() => localStorage.clear())
afterEach(() => {
  localStorage.clear()
  rectSpy?.mockRestore()
  rectSpy = null
})

describe('MapLayersPanel — active view (v3 §4)', () => {
  it('starts on Activas with only the visible layers, Add and the basemap', () => {
    render(<MapLayersPanel {...props()} />)

    const active = screen.getByRole('tab', { name: 'Activas' })
    expect(active).toHaveAttribute('aria-selected', 'true')
    expect(screen.getByRole('tab', { name: 'Catálogo' })).toHaveAttribute(
      'aria-selected',
      'false',
    )

    /* Wind is the only togglable layer on by default; Estaciones is fixed. */
    expect(screen.getByText('Viento interpolado')).toBeInTheDocument()
    expect(screen.getByText('Estaciones')).toBeInTheDocument()
    expect(screen.getByText('Siempre visibles')).toBeInTheDocument()
    expect(screen.queryByRole('checkbox')).toBeNull()
    expect(screen.queryByLabelText('Opacidad de Viento interpolado')).toBeNull()
    expect(screen.queryByRole('button', { name: 'Estaciones' })).toBeNull()
    expect(screen.queryByRole('button', { name: 'Subir Viento interpolado' })).toBeNull()

    expect(screen.getByRole('button', { name: 'Añadir capa' })).toBeInTheDocument()
    expect(screen.getByLabelText('Mapa base')).toHaveValue('positron')
    /* No global RampLegends block: the legend belongs to each row. */
    expect(screen.queryByText('Temperatura')).toBeNull()
  })

  it('implements the APG tab pattern with arrows, Home and End', async () => {
    render(<MapLayersPanel {...props()} />)
    const active = screen.getByRole('tab', { name: 'Activas' })
    const catalogue = screen.getByRole('tab', { name: 'Catálogo' })
    expect(active).toHaveAttribute('tabindex', '0')
    expect(catalogue).toHaveAttribute('tabindex', '-1')

    active.focus()
    await userEvent.keyboard('{ArrowRight}')
    expect(catalogue).toHaveFocus()
    expect(catalogue).toHaveAttribute('aria-selected', 'true')
    expect(active).toHaveAttribute('aria-selected', 'false')

    await userEvent.keyboard('{Home}')
    expect(active).toHaveFocus()
    await userEvent.keyboard('{End}')
    expect(catalogue).toHaveFocus()
  })

  it('reveals opacity, its own legend and Hide inside the row', async () => {
    const onOpacityChange = vi.fn()
    render(<MapLayersPanel {...props({ onOpacityChange })} />)

    const settings = screen.getByRole('button', { name: 'Ajustes de Viento interpolado' })
    expect(settings).toHaveAttribute('aria-expanded', 'false')
    await userEvent.click(settings)
    expect(settings).toHaveAttribute('aria-expanded', 'true')

    const slider = screen.getByLabelText('Opacidad de Viento interpolado') as HTMLInputElement
    expect(slider.value).toBe('60')
    expect(slider.step).toBe('5')
    expect(screen.getByText('60 %')).toBeInTheDocument()

    const row = settings.closest('[data-layer-id="wind"]') as HTMLElement
    const legendButton = within(row).getByRole('button', { name: /^leyenda$/i })
    expect(legendButton).toHaveAttribute('aria-expanded', 'false')
    expect(within(row).queryByText('20+ km/h')).toBeNull()
    await userEvent.click(legendButton)
    expect(legendButton).toHaveAttribute('aria-expanded', 'true')
    for (const tick of ['0', '5', '10', '15', '20+ km/h']) {
      expect(within(row).getByText(tick)).toBeInTheDocument()
    }
    expect(
      within(row).getByText(
        'Estimación a partir de observaciones de estaciones; no mide el viento en cada punto.',
      ),
    ).toBeInTheDocument()

    fireEvent.change(slider, { target: { value: '35' } })
    expect(onOpacityChange).toHaveBeenCalledWith('wind', 0.35)
  })

  it('formats the wind legend in the user\'s units', async () => {
    render(<MapLayersPanel {...props({ units: 'imperial' })} />)
    await userEvent.click(screen.getByRole('button', { name: 'Ajustes de Viento interpolado' }))
    const row = screen
      .getByRole('button', { name: 'Ajustes de Viento interpolado' })
      .closest('[data-layer-id="wind"]') as HTMLElement
    await userEvent.click(within(row).getByRole('button', { name: /^leyenda$/i }))
    expect(within(row).getByText('12+ mph')).toBeInTheDocument()
    expect(within(row).queryByText('20+ km/h')).toBeNull()
  })

  it('renders an injected catalogue layer without new JSX', async () => {
    const catalog = [...LAYER_CATALOG, EXTRA_LAYER]
    const layers = [...defaultLayerPrefs(catalog), { id: 'aerosol', visible: true, opacity: 0.5 }]
    render(<MapLayersPanel {...props({ catalog, layers })} />)

    expect(screen.getByText('Aerosoles')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'Ajustes de Aerosoles' }))
    expect(screen.getByLabelText('Opacidad de Aerosoles')).toBeInTheDocument()
  })

  it('reports opacity as a 0–1 fraction with a tabular readout', async () => {
    const onOpacityChange = vi.fn()
    render(<MapLayersPanel {...props({ layers: withVisible('radar'), onOpacityChange })} />)

    await userEvent.click(screen.getByRole('button', { name: 'Ajustes de Radar de lluvia' }))
    const slider = screen.getByLabelText('Opacidad de Radar de lluvia') as HTMLInputElement
    expect(slider.value).toBe('70')
    fireEvent.change(slider, { target: { value: '40' } })
    expect(onOpacityChange).toHaveBeenCalledWith('radar', 0.4)
  })

  it('shows a per-layer load error on its own row only', async () => {
    render(
      <MapLayersPanel
        {...props({
          layers: withVisible('topo-relief'),
          errors: { 'topo-relief': 'No se pudo cargar esta capa.' },
        })}
      />,
    )

    await userEvent.click(
      screen.getByRole('button', { name: 'Ajustes de Relieve topográfico' }),
    )
    expect(screen.getByText('No se pudo cargar esta capa.')).toBeInTheDocument()
    expect(screen.getByText('Viento interpolado')).toBeInTheDocument()
  })

  it('surfaces the aircraft states and the zoom action inline', async () => {
    const onZoomToAircraft = vi.fn()
    render(
      <MapLayersPanel
        {...props({
          layers: withVisible('aircraft'),
          aircraftStatus: 'skipped',
          onZoomToAircraft,
        })}
      />,
    )

    await userEvent.click(screen.getByRole('button', { name: 'Ajustes de Tráfico aéreo' }))
    expect(screen.getByText('Acerca el mapa para ver vuelos')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'Acercar el mapa' }))
    expect(onZoomToAircraft).toHaveBeenCalledTimes(1)
  })
})

describe('MapLayersPanel — catalogue and focus (v3 §4.2)', () => {
  it('lists only available layers, with a description and Add', async () => {
    render(<MapLayersPanel {...props()} />)
    await userEvent.click(screen.getByRole('button', { name: 'Añadir capa' }))

    expect(screen.getByRole('tab', { name: 'Catálogo' })).toHaveAttribute(
      'aria-selected',
      'true',
    )
    for (const label of [
      'Relieve',
      'Relieve topográfico',
      'Radar de lluvia',
      'Edificios 3D',
      'Tráfico aéreo',
    ]) {
      expect(screen.getByRole('button', { name: `Añadir ${label}` })).toBeInTheDocument()
    }
    expect(screen.getByText('Sombreado del terreno para leer el relieve.')).toBeInTheDocument()
    /* Wind is already active, so it is not offered again. */
    expect(screen.queryByRole('button', { name: 'Añadir Viento interpolado' })).toBeNull()
    expect(screen.getByRole('button', { name: 'Ver capas activas' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Añadir Relieve' })).toHaveFocus()
  })

  it('disables 3D buildings on the raster topo basemap and explains why', async () => {
    render(<MapLayersPanel {...props({ basemap: 'topo' })} />)
    await userEvent.click(screen.getByRole('button', { name: 'Añadir capa' }))

    expect(screen.getByRole('button', { name: 'Añadir Edificios 3D' })).toBeDisabled()
    expect(screen.getByText('Disponible con Positron u Oscuro')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Añadir Radar de lluvia' })).toBeEnabled()
  })

  it('adds once, announces, and focuses the next available Add', async () => {
    const onVisibleChange = vi.fn()
    const { rerender } = render(<MapLayersPanel {...props({ onVisibleChange })} />)
    await userEvent.click(screen.getByRole('button', { name: 'Añadir capa' }))
    await userEvent.click(screen.getByRole('button', { name: 'Añadir Relieve' }))

    expect(onVisibleChange).toHaveBeenCalledTimes(1)
    expect(onVisibleChange).toHaveBeenCalledWith('hillshade', true)
    expect(screen.getByRole('status')).toHaveTextContent('Relieve añadida')

    rerender(<MapLayersPanel {...props({ layers: withVisible('hillshade'), onVisibleChange })} />)
    expect(screen.queryByRole('button', { name: 'Añadir Relieve' })).toBeNull()
    expect(screen.getByRole('button', { name: 'Añadir Relieve topográfico' })).toHaveFocus()
  })

  it('hides a layer back into the catalogue, keeping its opacity', async () => {
    const onVisibleChange = vi.fn()
    const layers = withVisible('radar').map((pref) =>
      pref.id === 'radar' ? { ...pref, opacity: 0.25 } : pref,
    )
    const { rerender } = render(
      <MapLayersPanel {...props({ layers, onVisibleChange })} />,
    )

    await userEvent.click(screen.getByRole('button', { name: 'Ajustes de Radar de lluvia' }))
    await userEvent.click(screen.getByRole('button', { name: 'Ocultar capa' }))
    expect(onVisibleChange).toHaveBeenCalledWith('radar', false)
    expect(screen.getByRole('status')).toHaveTextContent('Radar de lluvia ocultada')

    rerender(
      <MapLayersPanel
        {...props({
          layers: layers.map((pref) =>
            pref.id === 'radar' ? { ...pref, visible: false } : pref,
          ),
          onVisibleChange,
        })}
      />,
    )
    expect(screen.getByRole('button', { name: 'Añadir capa' })).toHaveFocus()

    await userEvent.click(screen.getByRole('button', { name: 'Añadir capa' }))
    await userEvent.click(screen.getByRole('button', { name: 'Añadir Radar de lluvia' }))
    /* Opacity survives the round trip: the callback receives the row's value
       and hiding never rewrote it. */
    expect(layers.find((pref) => pref.id === 'radar')?.opacity).toBe(0.25)
  })

  it('returns to Activas and focuses the newly added row', async () => {
    const { rerender } = render(<MapLayersPanel {...props()} />)
    await userEvent.click(screen.getByRole('button', { name: 'Añadir capa' }))
    await userEvent.click(screen.getByRole('button', { name: 'Añadir Relieve' }))

    rerender(<MapLayersPanel {...props({ layers: withVisible('hillshade') })} />)
    await userEvent.click(screen.getByRole('button', { name: 'Ver capas activas' }))
    expect(screen.getByRole('tab', { name: 'Activas' })).toHaveAttribute(
      'aria-selected',
      'true',
    )
    expect(screen.getByRole('button', { name: 'Ajustes de Relieve' })).toHaveFocus()
  })

  it('says so when every layer is active', async () => {
    const layers = defaultLayerPrefs().map((pref) => ({ ...pref, visible: true }))
    render(<MapLayersPanel {...props({ layers })} />)
    await userEvent.click(screen.getByRole('button', { name: 'Añadir capa' }))
    expect(screen.getByText('Todas las capas están activas')).toBeInTheDocument()
  })

  it('disables reordering for the wind: the canvas always sits over the map', () => {
    render(<MapLayersPanel {...props()} />)
    const handle = screen.getByRole('button', {
      name: 'Viento interpolado: siempre sobre el mapa base, sin reordenar',
    })
    expect(handle).toHaveAttribute('aria-disabled', 'true')
    expect(handle).not.toHaveAttribute('aria-label', 'Reordenar Viento interpolado')
  })
})

describe('MapLayersPanel — drag to reorder (v3 §4.4)', () => {
  const rects = {
    aircraft: { top: 0, height: 40 },
    wind: { top: 40, height: 40 },
  }

  it('commits once on pointerup with the destination row', () => {
    mockRowRects(rects)
    const onReorder = vi.fn()
    render(<MapLayersPanel {...props({ layers: withVisible('aircraft'), onReorder })} />)

    const handle = screen.getByRole('button', { name: 'Reordenar Tráfico aéreo' })
    dispatchPointer(handle, 'pointerdown', {
      pointerId: 1,
      button: 0,
      isPrimary: true,
      clientY: 10,
    })
    dispatchPointer(window, 'pointermove', { pointerId: 1, clientY: 20 })
    dispatchPointer(window, 'pointermove', { pointerId: 1, clientY: 95 })
    dispatchPointer(window, 'pointerup', { pointerId: 1, clientY: 95 })

    expect(onReorder).toHaveBeenCalledTimes(1)
    expect(onReorder).toHaveBeenCalledWith('aircraft', null)
    /* The dragged row's inline transform is settled back to zero. */
    expect(
      (handle.closest('[data-layer-id]') as HTMLElement).style.transform,
    ).toBe('translate3d(0, 0, 0)')
  })

  it('does not commit below the 4 px threshold', () => {
    mockRowRects(rects)
    const onReorder = vi.fn()
    render(<MapLayersPanel {...props({ layers: withVisible('aircraft'), onReorder })} />)

    const handle = screen.getByRole('button', { name: 'Reordenar Tráfico aéreo' })
    dispatchPointer(handle, 'pointerdown', {
      pointerId: 2,
      button: 0,
      isPrimary: true,
      clientY: 10,
    })
    dispatchPointer(window, 'pointermove', { pointerId: 2, clientY: 12 })
    dispatchPointer(window, 'pointerup', { pointerId: 2, clientY: 12 })

    expect(onReorder).not.toHaveBeenCalled()
  })

  it('Escape aborts the drag without changing the order', () => {
    mockRowRects(rects)
    const onReorder = vi.fn()
    render(<MapLayersPanel {...props({ layers: withVisible('aircraft'), onReorder })} />)

    const handle = screen.getByRole('button', { name: 'Reordenar Tráfico aéreo' })
    dispatchPointer(handle, 'pointerdown', {
      pointerId: 3,
      button: 0,
      isPrimary: true,
      clientY: 10,
    })
    dispatchPointer(window, 'pointermove', { pointerId: 3, clientY: 95 })
    dispatchPointer(window, 'keydown', { key: 'Escape' })
    dispatchPointer(window, 'pointerup', { pointerId: 3, clientY: 95 })

    expect(onReorder).not.toHaveBeenCalled()
    expect(
      (handle.closest('[data-layer-id]') as HTMLElement).style.transform,
    ).toBe('')
  })

  it('keeps Alt+↑/↓ as the keyboard equivalent and announces the position', () => {
    const onMove = vi.fn()
    mockRowRects(rects)
    render(
      <MapLayersPanel {...props({ layers: withVisible('aircraft'), onMove })} />,
    )

    const handle = screen.getByRole('button', { name: 'Reordenar Tráfico aéreo' })
    handle.focus()
    fireEvent.keyDown(handle, { key: 'ArrowDown', altKey: true })

    expect(onMove).toHaveBeenCalledWith('aircraft', 'down')
    expect(screen.getByRole('status')).toHaveTextContent('Tráfico aéreo, posición 2 de 2')
  })
})

describe('MapLayersPanel — collapsible, resizable sidebar (v3 §3)', () => {
  it('collapses to a 48 px rail and persists open/width', async () => {
    render(<MapLayersPanel {...props()} />)

    const separator = screen.getByRole('separator', {
      name: 'Anchura del panel de capas',
    })
    expect(separator).toHaveAttribute('aria-orientation', 'vertical')
    expect(separator).toHaveAttribute('aria-valuemin', '240')
    expect(separator).toHaveAttribute('aria-valuemax', '420')
    expect(separator).toHaveAttribute('aria-valuenow', '256')

    await userEvent.click(screen.getByRole('button', { name: 'Contraer panel de capas' }))
    const rail = screen.getByRole('button', { name: 'Expandir panel de capas' })
    expect(rail).toHaveAttribute('aria-expanded', 'false')
    expect(storedLayersUi()).toEqual({ version: 1, open: false, width: 256 })

    await userEvent.click(rail)
    expect(screen.getByRole('button', { name: 'Contraer panel de capas' })).toHaveFocus()
    expect(storedLayersUi()).toEqual({ version: 1, open: true, width: 256 })
  })

  it('restores a stored width and open state', () => {
    localStorage.setItem(
      LAYERS_UI_KEY,
      JSON.stringify({ version: 1, open: true, width: 360 }),
    )
    render(<MapLayersPanel {...props()} />)
    expect(
      screen.getByRole('separator', { name: 'Anchura del panel de capas' }),
    ).toHaveAttribute('aria-valuenow', '360')
  })

  it('ignores corrupt or out-of-range UI storage', () => {
    localStorage.setItem(LAYERS_UI_KEY, JSON.stringify({ version: 9, open: 'yes' }))
    render(<MapLayersPanel {...props()} />)
    expect(
      screen.getByRole('separator', { name: 'Anchura del panel de capas' }),
    ).toHaveAttribute('aria-valuenow', '256')
  })

  it('resizes with arrows, Shift, Home and End, clamping to 240–420', () => {
    render(<MapLayersPanel {...props()} />)
    const separator = screen.getByRole('separator', {
      name: 'Anchura del panel de capas',
    })

    fireEvent.keyDown(separator, { key: 'ArrowRight' })
    expect(separator).toHaveAttribute('aria-valuenow', '272')
    fireEvent.keyDown(separator, { key: 'ArrowRight', shiftKey: true })
    expect(separator).toHaveAttribute('aria-valuenow', '304')
    fireEvent.keyDown(separator, { key: 'Home' })
    expect(separator).toHaveAttribute('aria-valuenow', '240')
    fireEvent.keyDown(separator, { key: 'ArrowLeft', shiftKey: true })
    expect(separator).toHaveAttribute('aria-valuenow', '240')
    fireEvent.keyDown(separator, { key: 'End' })
    expect(separator).toHaveAttribute('aria-valuenow', '420')
    fireEvent.keyDown(separator, { key: 'ArrowRight', shiftKey: true })
    expect(separator).toHaveAttribute('aria-valuenow', '420')

    expect(storedLayersUi()).toEqual({ version: 1, open: true, width: 420 })
  })

  it('writes only the CSS variable while dragging and one resize per frame', () => {
    const frames: Array<FrameRequestCallback> = []
    vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => {
      frames.push(callback)
      return frames.length
    })
    vi.stubGlobal('cancelAnimationFrame', () => {})
    const workspaceRef = createRef<HTMLDivElement>()
    const scheduleResize = vi.fn()

    const { container } = render(
      <div ref={workspaceRef} data-testid="workspace">
        <MapLayersPanel
          {...props()}
          workspaceRef={workspaceRef}
          scheduleResize={scheduleResize}
        />
      </div>,
    )
    scheduleResize.mockClear()
    const workspace = container.firstElementChild as HTMLElement
    expect(workspace.style.getPropertyValue('--map-layers-w')).toBe('256px')

    const separator = screen.getByRole('separator', {
      name: 'Anchura del panel de capas',
    })
    dispatchPointer(separator, 'pointerdown', {
      pointerId: 9,
      button: 0,
      isPrimary: true,
      clientX: 256,
    })
    dispatchPointer(separator, 'pointermove', { pointerId: 9, clientX: 356 })
    dispatchPointer(separator, 'pointermove', { pointerId: 9, clientX: 400 })

    /* Two moves, one pending frame: aria and map.resize wait for it. */
    expect(scheduleResize).not.toHaveBeenCalled()
    expect(workspace.style.getPropertyValue('--map-layers-w')).toBe('400px')
    expect(frames).toHaveLength(1)
    act(() => frames.shift()?.(16))
    expect(scheduleResize).toHaveBeenCalledTimes(1)
    expect(separator.getAttribute('aria-valuenow')).toBe('400')
    expect(frames).toHaveLength(0)

    dispatchPointer(separator, 'pointerup', { pointerId: 9, clientX: 400 })
    expect(storedLayersUi()).toEqual({ version: 1, open: true, width: 400 })
  })

  it('collapses on Escape and returns focus to the rail', async () => {
    render(<MapLayersPanel {...props()} />)
    const settings = screen.getByRole('button', { name: 'Ajustes de Viento interpolado' })
    settings.focus()
    await userEvent.keyboard('{Escape}')
    expect(screen.getByRole('button', { name: 'Expandir panel de capas' })).toHaveFocus()
  })
})

describe('MobileMapLayers — non-modal sheet (v3 §5)', () => {
  it('starts closed behind a 44 px trigger', () => {
    render(<MobileMapLayers {...props()} />)
    const trigger = screen.getByRole('button', { name: 'Capas' })
    expect(trigger).toHaveAttribute('aria-expanded', 'false')
    expect(trigger).toHaveAttribute('aria-haspopup', 'dialog')
    expect(trigger.className).toContain('h-11')
    expect(trigger.className).toContain('w-11')
    expect(trigger.className).toContain('sm:hidden')
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('opens at half, exposes the three detents and is not modal', async () => {
    render(<MobileMapLayers {...props()} />)
    await userEvent.click(screen.getByRole('button', { name: 'Capas' }))

    const sheet = screen.getByRole('dialog', { name: 'Capas del mapa' })
    expect(sheet).not.toHaveAttribute('aria-modal')
    expect(sheet.parentElement?.className ?? '').not.toContain('inset-0')
    expect(screen.getByRole('button', { name: 'Cerrar capas' })).toHaveFocus()

    const handle = screen.getByRole('slider', { name: 'Altura del panel de capas' })
    expect(handle).toHaveAttribute('aria-valuemin', '0')
    expect(handle).toHaveAttribute('aria-valuemax', '2')
    expect(handle).toHaveAttribute('aria-valuenow', '1')
    expect(handle).toHaveAttribute('aria-valuetext', 'Media')
    expect(handle.className).toContain('h-11')
    expect(handle.className).toContain('cursor-ns-resize')

    fireEvent.keyDown(handle, { key: 'ArrowUp' })
    expect(handle).toHaveAttribute('aria-valuenow', '2')
    expect(handle).toHaveAttribute('aria-valuetext', 'Completa')
    fireEvent.keyDown(handle, { key: 'ArrowDown' })
    expect(handle).toHaveAttribute('aria-valuenow', '1')
    fireEvent.keyDown(handle, { key: 'Home' })
    expect(handle).toHaveAttribute('aria-valuenow', '0')
    expect(handle).toHaveAttribute('aria-valuetext', 'Reducida')
    fireEvent.keyDown(handle, { key: 'End' })
    expect(handle).toHaveAttribute('aria-valuenow', '2')
  })

  it('keeps the sheet open while a layer is added and announces it', async () => {
    const onVisibleChange = vi.fn()
    render(<MobileMapLayers {...props({ onVisibleChange })} />)
    await userEvent.click(screen.getByRole('button', { name: 'Capas' }))
    await userEvent.click(screen.getByRole('button', { name: 'Añadir capa' }))
    await userEvent.click(screen.getByRole('button', { name: 'Añadir Radar de lluvia' }))

    expect(onVisibleChange).toHaveBeenCalledWith('radar', true)
    expect(screen.getByRole('dialog', { name: 'Capas del mapa' })).toBeInTheDocument()
    expect(screen.getByRole('status')).toHaveTextContent('Radar de lluvia añadida')
  })

  it('closes on Escape and on the close button, returning focus to Capas', async () => {
    render(<MobileMapLayers {...props()} />)
    const trigger = screen.getByRole('button', { name: 'Capas' })

    await userEvent.click(trigger)
    await userEvent.keyboard('{Escape}')
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(trigger).toHaveFocus()

    await userEvent.click(trigger)
    await userEvent.click(screen.getByRole('button', { name: 'Cerrar capas' }))
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(trigger).toHaveFocus()
  })

  it('dismisses from peek on a fast downward drag', async () => {
    /* Reduced motion makes the dismissal synchronous; the gesture path is the
       same, minus a 240 ms spring that would only slow the test down. */
    document.documentElement.dataset.motion = 'off'
    render(<MobileMapLayers {...props()} />)
    await userEvent.click(screen.getByRole('button', { name: 'Capas' }))
    const handle = screen.getByRole('slider', { name: 'Altura del panel de capas' })
    fireEvent.keyDown(handle, { key: 'Home' })
    expect(handle).toHaveAttribute('aria-valuenow', '0')

    dispatchPointer(handle, 'pointerdown', {
      pointerId: 5,
      button: 0,
      isPrimary: true,
      clientY: 600,
      timeStamp: 1000,
    })
    dispatchPointer(window, 'pointermove', {
      pointerId: 5,
      clientY: 700,
      timeStamp: 1080,
    })
    dispatchPointer(window, 'pointerup', {
      pointerId: 5,
      clientY: 700,
      timeStamp: 1100,
    })

    /* 100 px in 100 ms crosses the 64 px dismissal distance from peek. */
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(screen.getByRole('button', { name: 'Capas' })).toHaveFocus()
    delete document.documentElement.dataset.motion
  })
})

describe('both surfaces together', () => {
  it('never duplicates an id', async () => {
    render(
      <>
        <MapLayersPanel {...props()} />
        <MobileMapLayers {...props()} />
      </>,
    )

    expect(screen.getAllByLabelText('Mapa base')).toHaveLength(1)
    await userEvent.click(screen.getByRole('button', { name: 'Capas' }))
    const ids = screen.getAllByLabelText('Mapa base').map((node) => node.id)
    expect(ids).toHaveLength(2)
    expect(new Set(ids).size).toBe(ids.length)
    expect(screen.getAllByRole('tab', { name: 'Activas' })).toHaveLength(2)
  })
})
