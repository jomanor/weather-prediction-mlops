import { fireEvent, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'

import {
  LAYER_CATALOG,
  defaultLayerPrefs,
  type MapLayerSpec,
} from '@/components/map/layer-catalog'
import { MapLayersPanel, MobileMapLayers } from '@/components/map/MapLayersControl'

function props(overrides: Partial<Parameters<typeof MapLayersPanel>[0]> = {}) {
  const catalog = overrides.catalog ?? LAYER_CATALOG
  return {
    layers: defaultLayerPrefs(catalog),
    catalog,
    onVisibleChange: vi.fn(),
    onOpacityChange: vi.fn(),
    onMove: vi.fn(),
    basemap: 'positron' as const,
    onBasemapChange: vi.fn(),
    unavailable: {},
    ...overrides,
  }
}

const EXTRA_LAYER: MapLayerSpec = {
  id: 'aerosol',
  label: 'Aerosoles',
  kind: 'raster',
  renderer: 'raster',
  source: { type: 'raster', tiles: ['https://example.invalid/{z}/{x}/{y}.png'], attribution: 'Test' },
  minzoom: 0,
  maxzoom: 8,
  defaultVisible: false,
  defaultOpacity: 0.5,
  userToggle: true,
}

describe('MapLayersPanel (>= sm)', () => {
  it('renders the catalogue, not a hardcoded pair', () => {
    render(<MapLayersPanel {...props()} />)

    const panel = screen.getByText('Capas').parentElement as HTMLElement
    expect(panel.className).toContain('hidden')
    expect(panel.className).toContain('sm:block')
    expect(panel.className).toContain('w-44')

    for (const label of [
      'Relieve',
      'Relieve topográfico',
      'Radar de lluvia',
      'Tráfico aéreo',
      'Edificios 3D',
    ]) {
      expect(screen.getByLabelText(label)).toBeInTheDocument()
    }
    /* The legend reuses the layer's name, so the row is queried by its role. */
    expect(screen.getByRole('checkbox', { name: 'Viento interpolado' })).toBeChecked()
    expect(screen.getByLabelText('Base')).toBeInTheDocument()
    expect(screen.queryByLabelText('Estaciones')).toBeNull()
    expect(screen.getByText('Temperatura')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Viento interpolado' })).toHaveAttribute(
      'aria-pressed',
      'true',
    )
    expect(screen.getByText('20+ km/h')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /^leyenda$/i })).toHaveAttribute(
      'aria-expanded',
      'true',
    )
  })

  it('puts the topmost layer first and reports order changes', async () => {
    const onMove = vi.fn()
    render(<MapLayersPanel {...props({ onMove })} />)

    const checks = screen.getAllByRole('checkbox').map((node) => node.id)
    expect(checks).toEqual([
      'layers-panel-layer-aircraft',
      'layers-panel-layer-wind',
      'layers-panel-layer-buildings',
      'layers-panel-layer-radar',
      'layers-panel-layer-topo-relief',
      'layers-panel-layer-hillshade',
    ])
    /* Aircraft is topmost (it was added last), so it can only move down. */
    expect(screen.getByRole('button', { name: 'Subir Tráfico aéreo' })).toBeDisabled()
    await userEvent.click(screen.getByRole('button', { name: 'Bajar Radar de lluvia' }))
    expect(onMove).toHaveBeenCalledWith('radar', 'down')
    await userEvent.click(screen.getByRole('button', { name: 'Subir Relieve topográfico' }))
    expect(onMove).toHaveBeenCalledWith('topo-relief', 'up')
  })

  it('toggles the matching layer from its legend, with aria-pressed', async () => {
    const onVisibleChange = vi.fn()
    const layers = defaultLayerPrefs().map((pref) =>
      pref.id === 'wind' ? { ...pref, visible: false } : pref,
    )
    render(<MapLayersPanel {...props({ layers, onVisibleChange })} />)

    const legendToggle = screen.getByRole('button', { name: 'Viento interpolado' })
    expect(legendToggle).toHaveAttribute('aria-pressed', 'false')
    legendToggle.focus()
    await userEvent.keyboard('{Enter}')
    expect(onVisibleChange).toHaveBeenCalledWith('wind', true)
  })

  it('disables 3D buildings on the raster topo basemap and explains why', () => {
    render(<MapLayersPanel {...props({ basemap: 'topo' })} />)

    const buildings = screen.getByLabelText('Edificios 3D')
    expect(buildings).toBeDisabled()
    expect(screen.getByText('Disponible con Positron u Oscuro')).toBeInTheDocument()
    /* Every other layer keeps working: one unavailable toggle is not a modal. */
    expect(screen.getByLabelText('Radar de lluvia')).toBeEnabled()
  })

  it('surfaces the aircraft out-of-range state with a zoom action', async () => {
    const onZoomToAircraft = vi.fn()
    const layers = defaultLayerPrefs().map((pref) =>
      pref.id === 'aircraft' ? { ...pref, visible: true } : pref,
    )
    render(
      <MapLayersPanel
        {...props({ layers, aircraftStatus: 'skipped', onZoomToAircraft })}
      />,
    )

    expect(screen.getByText('Acerca el mapa para ver vuelos')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'Acercar el mapa' }))
    expect(onZoomToAircraft).toHaveBeenCalledTimes(1)
  })

  it('reports empty, loading and unavailable aircraft states explicitly', () => {
    const layers = defaultLayerPrefs().map((pref) =>
      pref.id === 'aircraft' ? { ...pref, visible: true } : pref,
    )
    const { rerender } = render(
      <MapLayersPanel {...props({ layers, aircraftStatus: 'loading' })} />,
    )
    expect(screen.getByText('Cargando vuelos…')).toBeInTheDocument()

    rerender(<MapLayersPanel {...props({ layers, aircraftStatus: 'ready', aircraftCount: 0 })} />)
    expect(screen.getByText('Sin vuelos en esta vista')).toBeInTheDocument()

    rerender(<MapLayersPanel {...props({ layers, aircraftStatus: 'unavailable' })} />)
    expect(screen.getByText('Tráfico aéreo no disponible')).toBeInTheDocument()
  })

  it('reports opacity as a 0–1 fraction', () => {
    const onOpacityChange = vi.fn()
    render(<MapLayersPanel {...props({ onOpacityChange })} />)

    const slider = screen.getByLabelText('Opacidad de Radar de lluvia') as HTMLInputElement
    expect(slider.value).toBe('70')
    fireEvent.change(slider, { target: { value: '40' } })
    expect(onOpacityChange).toHaveBeenCalledWith('radar', 0.4)
  })

  it('explains the radar overzoom inline, without a modal', () => {
    const catalog = LAYER_CATALOG
    const layers = defaultLayerPrefs(catalog).map((pref) =>
      pref.id === 'radar' ? { ...pref, visible: true } : pref,
    )
    render(<MapLayersPanel {...props({ layers })} />)

    expect(
      screen.getByText('El radar llega al zoom 7 y se amplía por encima.'),
    ).toBeInTheDocument()
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('collapses and expands the legend from a keyboard-reachable header', async () => {
    render(<MapLayersPanel {...props()} />)

    const legend = screen.getByRole('button', { name: /^leyenda$/i })
    legend.focus()
    await userEvent.keyboard('{Enter}')
    expect(legend).toHaveAttribute('aria-expanded', 'false')
    expect(screen.getByText('Temperatura').closest('[hidden]')).not.toBeNull()

    await userEvent.keyboard('{Enter}')
    expect(legend).toHaveAttribute('aria-expanded', 'true')
  })

  it('renders a layer that only exists in the injected catalogue', () => {
    const catalog = [...LAYER_CATALOG, EXTRA_LAYER]
    render(<MapLayersPanel {...props({ catalog })} />)

    expect(screen.getByLabelText('Aerosoles')).toBeInTheDocument()
    expect(screen.getByLabelText('Opacidad de Aerosoles')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Subir Aerosoles' })).toBeInTheDocument()
  })

  it('reports a visibility toggle with its catalogue id', async () => {
    const onVisibleChange = vi.fn()
    render(<MapLayersPanel {...props({ onVisibleChange })} />)

    await userEvent.click(screen.getByLabelText('Radar de lluvia'))

    expect(onVisibleChange).toHaveBeenCalledWith('radar', true)
  })

  it('shows a per-layer load error next to that layer only', () => {
    render(
      <MapLayersPanel
        {...props({ errors: { 'topo-relief': 'No se pudo cargar esta capa.' } })}
      />,
    )

    expect(screen.getByRole('status')).toHaveTextContent('No se pudo cargar esta capa.')
    expect(screen.getByLabelText('Relieve')).toBeEnabled()
    expect(screen.getByLabelText('Radar de lluvia')).toBeEnabled()
  })
})

describe('MobileMapLayers (< sm)', () => {
  it('starts closed with a 44 px "Capas" trigger', () => {
    render(<MobileMapLayers {...props()} />)

    const trigger = screen.getByRole('button', { name: /^capas$/i })
    expect(trigger).toHaveAttribute('aria-expanded', 'false')
    expect(trigger).toHaveAttribute('aria-haspopup', 'dialog')
    expect(trigger.className).toContain('min-h-11')
    expect(trigger.className).toContain('sm:hidden')
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('opens the sheet with catalogue rows, 44 px targets and a collapsed legend', async () => {
    render(<MobileMapLayers {...props()} />)
    await userEvent.click(screen.getByRole('button', { name: /^capas$/i }))

    const sheet = screen.getByRole('dialog', { name: 'Capas del mapa' })
    expect(screen.getByRole('button', { name: 'Cerrar capas' })).toHaveFocus()
    for (const label of ['Relieve', 'Relieve topográfico', 'Radar de lluvia']) {
      expect(within(sheet).getByLabelText(label)).toBeInTheDocument()
    }

    const select = within(sheet).getByLabelText('Base')
    expect(select).toHaveValue('positron')
    expect(select.className).toContain('pr-7')
    expect(select.className).toContain('text-[16px]')

    const checkbox = within(sheet).getByLabelText('Radar de lluvia').parentElement as HTMLElement
    expect(checkbox.className).toContain('min-h-11')
    expect(within(sheet).getByRole('button', { name: 'Subir Relieve' }).className).toContain('h-11')

    const legend = within(sheet).getByRole('button', { name: /^leyenda$/i })
    expect(legend).toHaveAttribute('aria-expanded', 'false')
    expect(legend.className).toContain('min-h-11')
    await userEvent.click(legend)
    expect(within(sheet).getByText('Temperatura')).toBeInTheDocument()
  })

  it('clears the bottom nav and the iOS safe area', async () => {
    render(<MobileMapLayers {...props()} />)
    await userEvent.click(screen.getByRole('button', { name: /^capas$/i }))

    const sheet = screen.getByRole('dialog', { name: 'Capas del mapa' })
    expect(sheet.style.marginBottom).toContain('var(--nav-h)')
    expect(sheet.style.marginBottom).toContain('var(--safe-bottom)')
    expect(sheet.className).toContain('overflow-y-auto')
    expect(sheet.style.maxHeight).toContain('100svh')
    const backdrop = sheet.parentElement as HTMLElement
    expect(backdrop.className).toContain('fixed')
    expect(backdrop.className).toContain('inset-0')
    expect(backdrop.className).toContain('sm:hidden')
  })

  it('stays open on a layer toggle and reports it', async () => {
    const onVisibleChange = vi.fn()
    render(<MobileMapLayers {...props({ onVisibleChange })} />)
    await userEvent.click(screen.getByRole('button', { name: /^capas$/i }))

    await userEvent.click(screen.getByLabelText('Radar de lluvia'))

    expect(onVisibleChange).toHaveBeenCalledWith('radar', true)
    expect(screen.getByRole('dialog', { name: 'Capas del mapa' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /^capas$/i })).toHaveAttribute('aria-expanded', 'true')
  })

  it('stays open on a basemap selection and reports it', async () => {
    const onBasemapChange = vi.fn()
    render(<MobileMapLayers {...props({ onBasemapChange })} />)
    await userEvent.click(screen.getByRole('button', { name: /^capas$/i }))

    await userEvent.selectOptions(screen.getByLabelText('Base'), 'topo')

    expect(onBasemapChange).toHaveBeenCalledWith('topo')
    expect(screen.getByRole('dialog', { name: 'Capas del mapa' })).toBeInTheDocument()
  })

  it('closes on the close button, Escape and a backdrop tap, not inside the sheet', async () => {
    render(<MobileMapLayers {...props()} />)
    const trigger = screen.getByRole('button', { name: /^capas$/i })

    await userEvent.click(trigger)
    await userEvent.click(screen.getByRole('button', { name: 'Cerrar capas' }))
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(trigger).toHaveFocus()

    await userEvent.click(trigger)
    await userEvent.keyboard('{Escape}')
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(trigger).toHaveFocus()

    await userEvent.click(trigger)
    await userEvent.click(screen.getByLabelText('Relieve'))
    expect(screen.getByRole('dialog')).toBeInTheDocument()
    const backdrop = screen.getByRole('dialog').parentElement as HTMLElement
    await userEvent.pointer({ keys: '[MouseLeft]', target: backdrop })
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('renders a per-layer unavailable notice only while that layer is on', async () => {
    const layers = defaultLayerPrefs().map((pref) =>
      pref.id === 'radar' ? { ...pref, visible: true } : pref,
    )
    render(
      <MobileMapLayers
        {...props({ layers, unavailable: { radar: 'Radar no disponible ahora.' } })}
      />,
    )
    await userEvent.click(screen.getByRole('button', { name: /^capas$/i }))

    expect(screen.getByText('Radar no disponible ahora.')).toBeInTheDocument()
  })
})

describe('both surfaces together', () => {
  it('never duplicates an id', () => {
    render(
      <>
        <MapLayersPanel {...props()} />
        <MobileMapLayers {...props()} />
      </>,
    )

    const ids = screen.getAllByLabelText('Base').map((node) => node.id)
    expect(new Set(ids).size).toBe(ids.length)
    const checkboxes = screen.getAllByRole('checkbox').map((node) => node.id)
    expect(new Set(checkboxes).size).toBe(checkboxes.length)
  })
})
