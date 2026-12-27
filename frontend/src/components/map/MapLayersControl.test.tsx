import { act, fireEvent, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi, type MockInstance } from 'vitest'

import {
  LAYER_CATALOG,
  defaultLayerPrefs,
  type LayerPref,
  type MapLayerSpec,
} from '@/components/map/layer-catalog'
import {
  LayerStudioContent,
  type MapLayersControlProps,
} from '@/components/map/MapLayersControl'
import { MapStudioDock, STUDIO_UI_KEY } from '@/components/map/MapStudioDock'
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
    const height = entry?.height ?? 60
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
  shortLabel: 'Aerosoles',
  category: 'atmosphere',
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
  description: 'Una frase para el estudio.',
}

beforeEach(() => localStorage.clear())
afterEach(() => {
  localStorage.clear()
  rectSpy?.mockRestore()
  rectSpy = null
  vi.unstubAllGlobals()
})

describe('LayerStudioContent — 3-tab Explorar / Activas / Escena & zero Leyenda', () => {
  it('renders Explorar 2-col visual layer cards, implements APG tab arrows, and completely omits Leyenda', async () => {
    const onVisibleChange = vi.fn()
    render(<LayerStudioContent idPrefix="test" {...props({ onVisibleChange })} />)

    const explore = screen.getByRole('tab', { name: 'Explorar' })
    const active = screen.getByRole('tab', { name: 'Activas (2)' })
    const scene = screen.getByRole('tab', { name: 'Escena' })
    expect(explore).toHaveAttribute('aria-selected', 'true')
    expect(screen.queryByRole('button', { name: /leyenda/i })).toBeNull()

    /* 1-click visual card toggles immediately (no two-step Add -> View Active dance). */
    const cloudsBtn = screen.getByRole('button', { name: 'Nubes' })
    expect(cloudsBtn).toHaveAttribute('aria-pressed', 'false')
    await userEvent.click(cloudsBtn)
    expect(onVisibleChange).toHaveBeenCalledWith('clouds', true)
    expect(screen.getByRole('status')).toHaveTextContent('Nubes volumétricas activada')

    /* APG keyboard navigation across all 3 tabs. */
    explore.focus()
    await userEvent.keyboard('{ArrowRight}')
    expect(active).toHaveFocus()
    expect(active).toHaveAttribute('aria-selected', 'true')
    await userEvent.keyboard('{End}')
    expect(scene).toHaveFocus()
    expect(scene).toHaveAttribute('aria-selected', 'true')
    await userEvent.keyboard('{Home}')
    expect(explore).toHaveFocus()
  })

  it('shows inline opacity sliders, 1-click hide, aircraft status and per-layer errors in Activas without Leyenda', async () => {
    const onOpacityChange = vi.fn()
    const onVisibleChange = vi.fn()
    const onZoomToAircraft = vi.fn()
    const layers = defaultLayerPrefs().map((pref) =>
      pref.id === 'aircraft' || pref.id === 'topo-relief'
        ? { ...pref, visible: true }
        : pref,
    )
    render(
      <LayerStudioContent
        idPrefix="test"
        defaultTab="active"
        {...props({
          layers,
          onOpacityChange,
          onVisibleChange,
          onZoomToAircraft,
          aircraftStatus: 'skipped',
          errors: { 'topo-relief': 'No se pudo cargar esta capa.' },
        })}
      />,
    )

    /* Zero Leyenda buttons anywhere in Activas! */
    expect(screen.queryByRole('button', { name: /leyenda/i })).toBeNull()
    expect(screen.getByText('Estaciones')).toBeInTheDocument()
    expect(screen.getByText('Siempre visibles')).toBeInTheDocument()

    const windSlider = screen.getByLabelText('Opacidad de Viento vivo 3D') as HTMLInputElement
    expect(windSlider.value).toBe('65')
    fireEvent.change(windSlider, { target: { value: '35' } })
    expect(onOpacityChange).toHaveBeenCalledWith('wind', 0.35)

    expect(screen.getByText('No se pudo cargar esta capa.')).toBeInTheDocument()
    expect(screen.getByText('Acerca el mapa para ver vuelos')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'Acercar el mapa' }))
    expect(onZoomToAircraft).toHaveBeenCalledTimes(1)

    await userEvent.click(screen.getByRole('button', { name: 'Ocultar Tráfico aéreo' }))
    expect(onVisibleChange).toHaveBeenCalledWith('aircraft', false)
  })

  it('renders an injected catalogue layer automatically without new JSX', () => {
    const catalog = [...LAYER_CATALOG, EXTRA_LAYER]
    const layers = [...defaultLayerPrefs(catalog), { id: 'aerosol', visible: true, opacity: 0.5 }]
    render(<LayerStudioContent idPrefix="test" defaultTab="active" {...props({ catalog, layers })} />)
    expect(screen.getByText('Aerosoles')).toBeInTheDocument()
    expect(screen.getByLabelText('Opacidad de Aerosoles')).toBeInTheDocument()
  })
})

describe('LayerStudioContent — drag to reorder Z-stack', () => {
  const rects = {
    aircraft: { top: 0, height: 60 },
    'weather-fx': { top: 60, height: 60 },
    wind: { top: 120, height: 60 },
  }

  it('commits once on pointerup with destination row and supports Alt+ArrowUp/Down keyboard parity', () => {
    mockRowRects(rects)
    const onReorder = vi.fn()
    const onMove = vi.fn()
    render(
      <LayerStudioContent
        idPrefix="drag"
        defaultTab="active"
        {...props({ layers: withVisible('aircraft'), onReorder, onMove })}
      />,
    )

    const handle = screen.getByRole('button', { name: 'Reordenar Tráfico aéreo' })
    dispatchPointer(handle, 'pointerdown', {
      pointerId: 1,
      button: 0,
      isPrimary: true,
      clientY: 10,
    })
    dispatchPointer(window, 'pointermove', { pointerId: 1, clientY: 190 })
    dispatchPointer(window, 'pointerup', { pointerId: 1, clientY: 190 })

    expect(onReorder).toHaveBeenCalledTimes(1)
    expect(onReorder).toHaveBeenCalledWith('aircraft', null)

    handle.focus()
    fireEvent.keyDown(handle, { key: 'ArrowDown', altKey: true })
    expect(onMove).toHaveBeenCalledWith('aircraft', 'down')
    expect(screen.getByRole('status')).toHaveTextContent('Tráfico aéreo, posición 3 de 3')
  })

  it('Escape aborts active row drag cleanly without mutating order', () => {
    mockRowRects(rects)
    const onReorder = vi.fn()
    render(
      <LayerStudioContent
        idPrefix="drag"
        defaultTab="active"
        {...props({ layers: withVisible('aircraft'), onReorder })}
      />,
    )

    const handle = screen.getByRole('button', { name: 'Reordenar Tráfico aéreo' })
    dispatchPointer(handle, 'pointerdown', {
      pointerId: 3,
      button: 0,
      isPrimary: true,
      clientY: 10,
    })
    dispatchPointer(window, 'pointermove', { pointerId: 3, clientY: 150 })
    dispatchPointer(window, 'keydown', { key: 'Escape' })
    dispatchPointer(window, 'pointerup', { pointerId: 3, clientY: 150 })

    expect(onReorder).not.toHaveBeenCalled()
  })
})

describe('MobileMapLayers — non-modal spring bottom sheet', () => {
  it('starts closed behind a 44 px trigger, opens at half with 3 detents, and projects flick momentum', async () => {
    document.documentElement.dataset.motion = 'off'
    const onVisibleChange = vi.fn()
    render(<MobileMapLayers {...props({ onVisibleChange })} />)

    const trigger = screen.getByRole('button', { name: 'Capas' })
    expect(trigger).toHaveAttribute('aria-expanded', 'false')
    expect(trigger.className).toContain('h-11')
    expect(trigger.className).toContain('w-11')
    expect(trigger.className).toContain('md:hidden')

    await userEvent.click(trigger)
    const sheet = screen.getByRole('dialog', { name: 'Capas del mapa' })
    expect(sheet).not.toHaveAttribute('aria-modal')
    expect(screen.getByRole('button', { name: 'Cerrar capas' })).toHaveFocus()

    await userEvent.click(screen.getByRole('button', { name: 'Radar precipitaciones' }))
    expect(onVisibleChange).toHaveBeenCalledWith('radar', true)
    expect(screen.getByRole('dialog', { name: 'Capas del mapa' })).toBeInTheDocument()

    const handle = screen.getByRole('slider', { name: 'Altura del panel de capas' })
    fireEvent.keyDown(handle, { key: 'End' })
    expect(handle).toHaveAttribute('aria-valuenow', '2')

    dispatchPointer(handle, 'pointerdown', {
      pointerId: 7,
      button: 0,
      isPrimary: true,
      clientY: 200,
      timeStamp: 1000,
    })
    dispatchPointer(window, 'pointermove', {
      pointerId: 7,
      clientY: 360,
      timeStamp: 1080,
    })
    dispatchPointer(window, 'pointerup', {
      pointerId: 7,
      clientY: 360,
      timeStamp: 1080,
    })
    expect(screen.queryByRole('dialog')).toBeNull()
    delete document.documentElement.dataset.motion
  })

  it('keeps distinct element ids across desktop MapStudioDock and MobileMapLayers', async () => {
    localStorage.setItem(
      STUDIO_UI_KEY,
      JSON.stringify({ version: 2, open: true, minimized: false, x: 0, y: 0 }),
    )
    render(
      <>
        <MapStudioDock {...props()} defaultTab="scene" />
        <MobileMapLayers {...props()} />
      </>,
    )

    await userEvent.click(screen.getByRole('button', { name: 'Capas' }))
    const sceneTabs = screen.getAllByRole('tab', { name: 'Escena' })
    await userEvent.click(sceneTabs[1])

    const basemapGroups = screen.getAllByRole('radiogroup', { name: 'Mapa base' })
    expect(basemapGroups).toHaveLength(2)
    expect(new Set(basemapGroups.map((node) => node.id)).size).toBe(2)
  })
})
