import { act, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { StationCollection } from '@/api/schemas'
import { PreferencesProvider } from '@/app/preferences'
import { StationMap } from '@/components/map/StationMap'

/* The interactive map is mocked at the module boundary: the assertions are the
   source spec and layer filters handed to MapLibre, not MapLibre itself. */
const mocks = vi.hoisted(() => ({
  addSource: vi.fn(),
  addLayer: vi.fn(),
  maps: [] as unknown[],
  queryResult: [] as unknown[],
}))

vi.mock('@/components/map/weather-icons', () => ({
  WEATHER_IMAGE_PREFIX: 'meteoml-wc-',
  WIND_ARROW_IMAGE: 'meteoml-wind-arrow',
  ensureMapIcons: vi.fn().mockResolvedValue(undefined),
}))

vi.mock('maplibre-gl', () => {
  class FakeMap {
    layers = new Set<string>()
    sources = new Map<string, unknown>()
    handlers = new Map<string, Array<(event: unknown) => void>>()
    constructor(_options: unknown) {
      mocks.maps.push(this)
    }
    addControl() {}
    on(event: string, callback: (event: unknown) => void) {
      const list = this.handlers.get(event) ?? []
      list.push(callback)
      this.handlers.set(event, list)
    }
    off(event: string, callback: (event: unknown) => void) {
      const list = this.handlers.get(event)
      if (list) this.handlers.set(event, list.filter((entry) => entry !== callback))
    }
    emit(event: string, payload: unknown) {
      for (const callback of this.handlers.get(event) ?? []) callback(payload)
    }
    once(event: string, callback: () => void) {
      if (event === 'style.load') queueMicrotask(callback)
    }
    isStyleLoaded() {
      return false
    }
    getLayer(id: string) {
      return this.layers.has(id) ? {} : undefined
    }
    getSource(id: string) {
      return this.sources.get(id)
    }
    addSource(id: string, spec: unknown) {
      mocks.addSource(id, spec)
      this.sources.set(id, {})
    }
    addLayer(layer: { id: string }, beforeId?: string) {
      mocks.addLayer(layer, beforeId)
      this.layers.add(layer.id)
    }
    getStyle() {
      return { layers: [{ id: 'watername', type: 'symbol' }] }
    }
    setLayoutProperty() {}
    setTerrain() {}
    easeTo() {}
    getPitch() {
      return 0
    }
    getZoom() {
      return 5
    }
    queryRenderedFeatures() {
      return mocks.queryResult
    }
    project() {
      return { x: 120, y: 90 }
    }
    getCanvas() {
      return { style: {}, setAttribute: () => {} }
    }
    resize() {}
    remove() {}
    setStyle() {}
    setFilter() {}
    hasImage() {
      return false
    }
    addImage() {}
  }
  class FakeNavigationControl {
    constructor(_options?: unknown) {}
  }
  return {
    default: { Map: FakeMap, NavigationControl: FakeNavigationControl },
    Map: FakeMap,
    NavigationControl: FakeNavigationControl,
  }
})

const COLLECTION: StationCollection = {
  type: 'FeatureCollection',
  features: [
    {
      type: 'Feature',
      geometry: { type: 'Point', coordinates: [-3.7, 40.4] },
      properties: {
        city: 'Madrid',
        temperature: 24.3,
        apparent_temperature: null,
        relative_humidity: null,
        wind_speed: 12,
        wind_direction: 210,
        precipitation: 0,
        weather_code: 0,
        is_day: 1,
        observed_at: '2026-09-25T11:00:00Z',
      },
    },
  ],
}

class ResizeObserverStub {
  observe() {}
  unobserve() {}
  disconnect() {}
}

beforeEach(() => {
  mocks.addSource.mockClear()
  mocks.addLayer.mockClear()
  mocks.maps.length = 0
  mocks.queryResult = []
  vi.stubGlobal('ResizeObserver', ResizeObserverStub)
})

afterEach(() => {
  vi.unstubAllGlobals()
})

function renderMap() {
  return render(
    <PreferencesProvider>
      <StationMap collection={COLLECTION} selectedCity={null} onSelect={vi.fn()} />
    </PreferencesProvider>,
  )
}

/* Finding 16: one elevation setting. The 3D terrain mesh and the building
   extrusions are gone, so there is one DEM source and nothing for the hillshade
   to cancel against. */
describe('StationMap elevation', () => {
  it('adds exactly one DEM source and no 3D layer', async () => {
    renderMap()
    await waitFor(() => expect(mocks.addLayer).toHaveBeenCalled())

    const demSources = mocks.addSource.mock.calls
      .map(([id, spec]) => ({ id, type: (spec as { type?: string }).type }))
      .filter((source) => source.type === 'raster-dem')
    expect(demSources.map((source) => source.id)).toEqual(['meteoml-dem-hillshade'])

    const layerIds = mocks.addLayer.mock.calls.map(([layer]) => (layer as { id: string }).id)
    expect(layerIds).toContain('meteoml-hillshade')
    expect(layerIds.filter((id) => /buildings|terrain/.test(id))).toEqual([])
  })
})

describe('StationMap cluster source (U5)', () => {
  it('adds the stations as a clustered GeoJSON source', async () => {
    renderMap()
    await waitFor(() => expect(mocks.addSource).toHaveBeenCalled())

    const call = mocks.addSource.mock.calls.find(([id]) => id === 'meteoml-stations')
    expect(call).toBeTruthy()
    const spec = call?.[1] as Record<string, unknown>
    expect(spec.type).toBe('geojson')
    expect(spec.cluster).toBe(true)
    expect(spec.clusterRadius).toBe(44)
    expect(spec.clusterMaxZoom).toBe(9)
  })

  it('excludes present-but-null wind from the arrow layer filter', async () => {
    renderMap()
    await waitFor(() => expect(mocks.addLayer).toHaveBeenCalled())

    const wind = mocks.addLayer.mock.calls
      .map(([layer]) => layer as { id: string; filter?: unknown })
      .find((layer) => layer.id === 'meteoml-stations-wind')
    expect(wind).toBeTruthy()
    const serialised = JSON.stringify(wind?.filter)
    // `['has', …]` is true for a null property; the filter must compare values.
    expect(serialised).toContain('["!=",["get","wind_speed"],null]')
    expect(serialised).toContain('["!=",["get","wind_direction"],null]')
    expect(serialised).not.toContain('"has","wind_speed"')
  })

  it('draws the wind arrow off the weather glyph and on its own 20 km/h ramp', async () => {
    renderMap()
    await waitFor(() => expect(mocks.addLayer).toHaveBeenCalled())

    const wind = mocks.addLayer.mock.calls
      .map(([layer]) => layer as { id: string; layout?: Record<string, unknown>; paint?: Record<string, unknown> })
      .find((layer) => layer.id === 'meteoml-stations-wind')
    /* The old layer was centred under the weather glyph, where nobody could
       see it. The offset is the user-visible fix. */
    expect(wind?.layout?.['icon-offset']).toEqual([14, -14])
    expect(JSON.stringify(wind?.layout?.['icon-size'])).toContain('"wind_speed"')
    /* Ramp steps at 0–20 km/h (5/10/15), not the shared 0–60 token domain. */
    expect(wind?.paint?.['icon-color']).toEqual([
      'step',
      ['get', 'wind_speed'],
      expect.any(String),
      5,
      expect.any(String),
      10,
      expect.any(String),
      15,
      expect.any(String),
    ])
  })
})

/* UI-05a: RainViewer only serves zoom <= 7; the source used to ask for 10, so
   MapLibre tiled the map with the server's "Zoom Level Not Supported" image. */
describe('StationMap radar layer', () => {
  beforeEach(() => localStorage.clear())
  afterEach(() => {
    localStorage.clear()
    vi.unstubAllGlobals()
  })

  it('clamps the radar source to zoom 7 and fades it instead of tiling an error image', async () => {
    localStorage.setItem('meteoml.map', JSON.stringify({ hillshade: false, radar: true }))
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => ({
        ok: true,
        json: async () => ({
          host: 'https://tilecache.rainviewer.com',
          radar: { past: [{ time: 1000, path: '/v2/radar/frame' }] },
        }),
      })),
    )

    renderMap()

    await waitFor(() =>
      expect(mocks.addSource.mock.calls.some(([id]) => id === 'meteoml-radar')).toBe(true),
    )
    const spec = mocks.addSource.mock.calls.find(([id]) => id === 'meteoml-radar')?.[1] as {
      maxzoom?: number
      tiles?: string[]
    }
    expect(spec.maxzoom).toBe(7)
    expect(String(spec.tiles?.[0])).toContain('/256/{z}/{x}/{y}/')

    const layer = mocks.addLayer.mock.calls
      .map(([candidate]) => candidate as { id: string; paint?: Record<string, unknown> })
      .find((candidate) => candidate.id === 'meteoml-radar')
    const opacity = JSON.stringify(layer?.paint?.['raster-opacity'])
    expect(opacity).toContain('"zoom"')
    /* Zero at 10.5: the layer is out of range, not an opaque error tile. */
    expect(opacity).toContain('10.5,0')
  })
})

describe('StationMap layer controls on a phone', () => {
  /* The sheet and the desktop panel are the same controls; the phone reaches
     them through "Capas" and a toggle leaves the sheet open (finding 16). */
  beforeEach(() => localStorage.clear())
  afterEach(() => localStorage.clear())

  it('keeps the sheet open while a layer is toggled, and persists the toggle', async () => {
    const user = userEvent.setup()
    renderMap()

    /* Every query is scoped to the sheet: the desktop panel is still mounted
       (CSS hides it, jsdom does not resolve the media query). */
    const trigger = () => screen.getByRole('button', { name: /^capas$/i })
    const sheet = () => within(screen.getByRole('dialog', { name: 'Capas del mapa' }))

    await user.click(trigger())
    await user.click(sheet().getByLabelText('Relieve'))

    /* Both toggles stay reachable: the sheet does not close on a change. */
    expect(sheet().getByLabelText('Relieve')).toBeChecked()
    expect(sheet().getByLabelText('Radar de lluvia')).toBeInTheDocument()
    expect(screen.getByRole('dialog', { name: 'Capas del mapa' })).toBeInTheDocument()

    await user.click(sheet().getByLabelText('Radar de lluvia'))
    expect(sheet().getByLabelText('Radar de lluvia')).toBeChecked()
    /* One elevation setting: turning radar on cannot uncheck relief. */
    expect(sheet().getByLabelText('Relieve')).toBeChecked()
    expect(JSON.parse(localStorage.getItem('meteoml.map') ?? '{}')).toEqual({
      hillshade: true,
      radar: true,
    })
  })

  it('renders the desktop panel and the phone trigger from one set of controls', () => {
    renderMap()

    expect(screen.getByRole('button', { name: /^capas$/i })).toBeInTheDocument()
    /* Closed sheet: only the desktop panel's content is mounted. */
    expect(screen.getAllByLabelText('Radar de lluvia')).toHaveLength(1)
    expect(screen.getAllByLabelText('Base')).toHaveLength(1)
  })
})

/* UI-01: a pin opens that station's popover instead of navigating away. The
   map instance is untouched, so zoom/overlays/filters survive. */
describe('StationMap station popover', () => {
  it('opens on a pin tap, keeps the zoom and only navigates from "Abrir estación"', async () => {
    mocks.queryResult = [
      {
        type: 'Feature',
        geometry: { type: 'Point', coordinates: [-3.7, 40.4] },
        properties: { city: 'Madrid' },
      },
    ]
    const onSelect = vi.fn()
    render(
      <PreferencesProvider>
        <StationMap collection={COLLECTION} selectedCity={null} onSelect={onSelect} />
      </PreferencesProvider>,
    )

    const map = mocks.maps[0] as {
      emit: (event: string, payload: unknown) => void
      handlers: Map<string, unknown[]>
      getZoom: () => number
    }
    await waitFor(() => expect(map.handlers.get('click')?.length).toBe(1))
    const zoomBefore = map.getZoom()

    act(() => map.emit('click', { point: { x: 120, y: 90 } }))

    expect(await screen.findByRole('dialog', { name: 'Madrid' })).toBeInTheDocument()
    expect(screen.getByText('24,3°')).toBeInTheDocument()
    expect(screen.getByText('12,0 km/h SSO')).toBeInTheDocument()
    expect(onSelect).not.toHaveBeenCalled()
    expect(map.getZoom()).toBe(zoomBefore)

    await userEvent.click(screen.getByRole('button', { name: 'Abrir estación' }))
    expect(onSelect).toHaveBeenCalledWith('Madrid')
  })

  it('closes the popover when the map is clicked away from every station', async () => {
    mocks.queryResult = [
      {
        type: 'Feature',
        geometry: { type: 'Point', coordinates: [-3.7, 40.4] },
        properties: { city: 'Madrid' },
      },
    ]
    renderMap()
    const map = mocks.maps[0] as { emit: (event: string, payload: unknown) => void; handlers: Map<string, unknown[]> }
    await waitFor(() => expect(map.handlers.get('click')?.length).toBe(1))

    act(() => map.emit('click', { point: { x: 120, y: 90 } }))
    expect(await screen.findByRole('dialog', { name: 'Madrid' })).toBeInTheDocument()

    mocks.queryResult = []
    act(() => map.emit('click', { point: { x: 10, y: 10 } }))

    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
  })
})

describe('StationMap accessible name', () => {
  it('names the map as a region instead of an inert aria-label on a div', () => {
    renderMap()
    /* A plain <div aria-label> is exposed to nobody; the region role makes the
       name reachable in the landmark list. */
    const map = screen.getByRole('region', { name: 'Mapa de estaciones meteorológicas' })
    expect(map).toBeInTheDocument()
  })
})
