import { act, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi, type MockInstance } from 'vitest'

import type { StationCollection } from '@/api/schemas'
import { PreferencesProvider } from '@/app/preferences'
import { StationMap } from '@/components/map/StationMap'
import { defaultLayerPrefs } from '@/components/map/layer-catalog'

/* The interactive map is mocked at the module boundary: the assertions are the
   source spec and layer filters handed to MapLibre, not MapLibre itself. */
const mocks = vi.hoisted(() => ({
  addSource: vi.fn(),
  addLayer: vi.fn(),
  moveLayer: vi.fn(),
  setPaintProperty: vi.fn(),
  setTiles: vi.fn(),
  setData: vi.fn(),
  easeTo: vi.fn(),
  maps: [] as unknown[],
  queryResult: [] as unknown[],
  bounds: [-9, 36, 4, 44] as [number, number, number, number],
}))

vi.mock('@/components/map/weather-icons', () => ({
  WEATHER_IMAGE_PREFIX: 'meteoml-wc-',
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
      this.sources.set(id, { setTiles: mocks.setTiles, setData: mocks.setData })
    }
    addLayer(layer: { id: string }, beforeId?: string) {
      mocks.addLayer(layer, beforeId)
      this.layers.add(layer.id)
    }
    moveLayer(id: string, beforeId?: string) {
      mocks.moveLayer(id, beforeId)
    }
    setPaintProperty(id: string, name: string, value: unknown) {
      mocks.setPaintProperty(id, name, value)
    }
    setLayerZoomRange() {}
    getStyle() {
      return { layers: [{ id: 'watername', type: 'symbol' }] }
    }
    setLayoutProperty() {}
    setTerrain() {}
    easeTo(options: unknown) {
      mocks.easeTo(options)
    }
    getContainer() {
      return {
        clientWidth: 810,
        clientHeight: 640,
        getBoundingClientRect: () => ({ top: 320, left: 224, width: 810, height: 640 }),
      }
    }
    getBounds() {
      return {
        getWest: () => mocks.bounds[0],
        getSouth: () => mocks.bounds[1],
        getEast: () => mocks.bounds[2],
        getNorth: () => mocks.bounds[3],
      }
    }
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

let contextSpy: MockInstance | null = null

function sourceType(spec: unknown): string | undefined {
  if (!spec || typeof spec !== 'object' || !('type' in spec)) return undefined
  const type = spec.type
  return typeof type === 'string' ? type : undefined
}

beforeEach(() => {
  mocks.addSource.mockClear()
  mocks.addLayer.mockClear()
  mocks.moveLayer.mockClear()
  mocks.setPaintProperty.mockClear()
  mocks.setTiles.mockClear()
  mocks.setData.mockClear()
  mocks.maps.length = 0
  mocks.queryResult = []
  mocks.bounds = [-9, 36, 4, 44]
  mocks.easeTo.mockClear()
  vi.stubGlobal('ResizeObserver', ResizeObserverStub)
  /* jsdom has no 2D context; the wind canvas draws nothing and stays inert. */
  contextSpy = vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null)
})

afterEach(() => {
  /* Only this spy: `restoreAllMocks` would wipe the shared matchMedia mock. */
  contextSpy?.mockRestore()
  contextSpy = null
  vi.unstubAllGlobals()
})

function renderMap() {
  return render(
    <PreferencesProvider>
      <StationMap collection={COLLECTION} selectedCity={null} onSelect={vi.fn()} />
    </PreferencesProvider>,
  )
}

/* Finding 16: one elevation setting. The 3D terrain mesh is gone, so there is
   one DEM source and nothing for the hillshade to cancel against. Buildings
   are now an optional catalogue layer (off by default), never terrain. */
describe('StationMap elevation', () => {
  it('adds exactly one DEM source and no 3D terrain', async () => {
    renderMap()
    await waitFor(() => expect(mocks.addLayer).toHaveBeenCalled())

    const demSources = mocks.addSource.mock.calls
      .map(([id, spec]) => ({ id, type: sourceType(spec) }))
      .filter((source) => source.type === 'raster-dem')
    expect(demSources.map((source) => source.id)).toEqual(['meteoml-source-hillshade'])

    const layerIds = mocks.addLayer.mock.calls.map(([layer]) => (layer as { id: string }).id)
    expect(layerIds).toContain('meteoml-layer-hillshade')
    expect(layerIds.filter((id) => /terrain/.test(id))).toEqual([])
    /* Buildings exist as a catalogue layer but start hidden. */
    const buildings = mocks.addLayer.mock.calls
      .map(([layer]) => layer as { id: string; layout?: { visibility?: string } })
      .find((layer) => layer.id === 'meteoml-layer-buildings')
    expect(buildings?.layout?.visibility).toBe('none')
  })
})

/* UI-11: a real extra overlay is declared in the catalogue and appears in the
   map engine with no bespoke code in StationMap. */
describe('StationMap catalogue overlays', () => {
  it('adds the catalogue relief overlay with its source, attribution and zoom range', async () => {
    renderMap()
    await waitFor(() => expect(mocks.addLayer).toHaveBeenCalled())

    const source = mocks.addSource.mock.calls.find(
      ([id]) => id === 'meteoml-source-topo-relief',
    )?.[1] as { tiles?: string[]; attribution?: string; maxzoom?: number }
    expect(source.tiles?.[0]).toContain('opentopomap.org')
    expect(source.attribution).toContain('OpenTopoMap')
    expect(source.maxzoom).toBe(17)

    const layer = mocks.addLayer.mock.calls
      .map(([candidate]) => candidate as { id: string; maxzoom?: number; layout?: { visibility?: string } })
      .find((candidate) => candidate.id === 'meteoml-layer-topo-relief')
    /* The layer outlives its source ceiling so z17 tiles still draw. */
    expect(layer?.maxzoom).toBe(19)
    expect(layer?.layout?.visibility).toBe('none')
    /* Overlays sit below the station layers, so markers stay legible. */
    const call = mocks.addLayer.mock.calls.find(
      ([candidate]) => (candidate as { id: string }).id === 'meteoml-layer-topo-relief',
    )
    expect(call?.[1]).toBe('meteoml-stations-halo')
  })

  it('surfaces one broken layer inline and keeps the rest of the map alive', async () => {
    const layers = defaultLayerPrefs().map((pref) =>
      pref.id === 'topo-relief' ? { ...pref, visible: true } : pref,
    )
    localStorage.setItem('meteoml.layers.v1', JSON.stringify({ version: 1, layers }))
    renderMap()
    await waitFor(() => expect(mocks.addLayer).toHaveBeenCalled())
    const map = mocks.maps[0] as { emit: (event: string, payload: unknown) => void }

    act(() =>
      map.emit('error', {
        sourceId: 'meteoml-source-topo-relief',
        error: new Error('tile 404'),
      }),
    )

    await userEvent.click(
      screen.getByRole('button', { name: 'Ajustes de Relieve topográfico' }),
    )
    expect(await screen.findByText('No se pudo cargar esta capa.')).toBeInTheDocument()
    expect(mocks.addSource.mock.calls.some(([id]) => id === 'meteoml-stations')).toBe(true)
    expect(mocks.addLayer.mock.calls.some(([layer]) => (layer as { id: string }).id === 'meteoml-stations-points')).toBe(true)
    localStorage.clear()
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

  it('replaces the per-station arrows with one canvas field', async () => {
    renderMap()
    await waitFor(() => expect(mocks.addLayer).toHaveBeenCalled())

    /* UI-10: arrows are gone from MapLibre… */
    const layerIds = mocks.addLayer.mock.calls.map(([layer]) => (layer as { id: string }).id)
    expect(layerIds).not.toContain('meteoml-stations-wind')
    /* …and the interpolated field is one non-interactive canvas over the map. */
    const field = document.querySelector<HTMLElement>('[data-wind-field]')
    expect(field).toBeTruthy()
    expect(field?.className).toContain('pointer-events-none')
    expect(field?.querySelector('canvas')).toBeTruthy()
  })
})

/* UI-11: optional 3D building masses from the CARTO vector tiles. */
describe('StationMap 3D buildings', () => {
  afterEach(() => localStorage.clear())

  function enableBuildings() {
    const layers = defaultLayerPrefs().map((pref) =>
      pref.id === 'buildings' ? { ...pref, visible: true } : pref,
    )
    localStorage.setItem('meteoml.layers.v1', JSON.stringify({ version: 1, layers }))
  }

  it('extrudes buildings from the vector basemap only from zoom 14', async () => {
    enableBuildings()
    renderMap()
    await waitFor(() => expect(mocks.addLayer).toHaveBeenCalled())

    const buildings = mocks.addLayer.mock.calls
      .map(([layer]) => layer as Record<string, unknown>)
      .find((layer) => layer.id === 'meteoml-layer-buildings')
    expect(buildings).toMatchObject({
      type: 'fill-extrusion',
      source: 'protomaps',
      'source-layer': 'buildings',
      minzoom: 14,
    })
    /* It reads the basemap's own tiles; no second source is declared. */
    expect(
      mocks.addSource.mock.calls.some(([id]) => String(id).includes('buildings')),
    ).toBe(false)
  })

  it('never adds the layer on the raster topo basemap', async () => {
    localStorage.setItem('meteoml.basemap', 'topo')
    enableBuildings()
    renderMap()
    await waitFor(() => expect(mocks.addLayer).toHaveBeenCalled())

    const layerIds = mocks.addLayer.mock.calls.map(([layer]) => (layer as { id: string }).id)
    expect(layerIds).not.toContain('meteoml-layer-buildings')
  })
})

/* PLAT-07: an out-of-range viewport offers the action that fixes it. */
describe('StationMap aircraft out of range', () => {
  afterEach(() => localStorage.clear())

  it('shows the zoom hint and eases to a view that fits the traffic budget', async () => {
    const layers = defaultLayerPrefs().map((pref) =>
      pref.id === 'aircraft' ? { ...pref, visible: true } : pref,
    )
    localStorage.setItem('meteoml.layers.v1', JSON.stringify({ version: 1, layers }))
    /* 25° wide: outside OpenSky's 10° budget, so no request is made. */
    mocks.bounds = [-20, 30, 5, 45]

    renderMap()

    await userEvent.click(
      await screen.findByRole('button', { name: 'Ajustes de Tráfico aéreo' }),
    )
    expect(await screen.findByText('Acerca el mapa para ver vuelos')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'Acercar el mapa' }))
    /* Fitted to ~6 degrees across the container, never above the 10 deg budget.
       Zoom 10 was a 0.6 deg box that routinely held no aircraft at all. */
    const call = mocks.easeTo.mock.calls.at(-1)?.[0] as { zoom: number; duration: number }
    expect(call.duration).toBe(480)
    expect(call.zoom).toBeGreaterThan(4)
    expect(call.zoom).toBeLessThanOrEqual(10)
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
    const layers = defaultLayerPrefs().map((pref) =>
      pref.id === 'radar' ? { ...pref, visible: true } : pref,
    )
    localStorage.setItem('meteoml.layers.v1', JSON.stringify({ version: 1, layers }))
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
      expect(mocks.addSource.mock.calls.some(([id]) => id === 'meteoml-source-radar')).toBe(true),
    )
    const spec = mocks.addSource.mock.calls.find(([id]) => id === 'meteoml-source-radar')?.[1] as {
      maxzoom?: number
      tiles?: string[]
    }
    expect(spec.maxzoom).toBe(7)
    /* Exactly one template: concatenating the frame URL twice was a real bug. */
    expect(spec.tiles).toEqual([
      'https://tilecache.rainviewer.com/v2/radar/frame/256/{z}/{x}/{y}/2/1_1.png',
    ])

    const layer = mocks.addLayer.mock.calls
      .map(([candidate]) => candidate as { id: string; paint?: Record<string, unknown> })
      .find((candidate) => candidate.id === 'meteoml-layer-radar')
    const opacity = layer?.paint?.['raster-opacity'] as unknown[]
    expect(opacity[0]).toBe('interpolate')
    /* Zero at 10.5: the layer is out of range, not an opaque error tile. */
    expect(opacity.at(-1)).toBe(0)
  })
})

describe('StationMap layer controls on a phone', () => {
  /* The sheet and the desktop panel are the same controls; the phone reaches
     them through "Capas" and a toggle leaves the sheet open (finding 16). */
  beforeEach(() => localStorage.clear())
  afterEach(() => localStorage.clear())

  it('keeps the sheet open while a layer is added, and persists it', async () => {
    const user = userEvent.setup()
    renderMap()

    /* Every query is scoped to the sheet: the desktop panel is still mounted
       (CSS hides it, jsdom does not resolve the media query). */
    const trigger = () => screen.getByRole('button', { name: /^capas$/i })
    const sheet = () => within(screen.getByRole('dialog', { name: 'Capas del mapa' }))

    await user.click(trigger())
    await user.click(sheet().getByRole('button', { name: 'Añadir capa' }))
    await user.click(sheet().getByRole('button', { name: 'Añadir Relieve' }))

    /* Adding leaves the sheet open and removes the row from the available
       catalogue; the row is now in Activas. */
    expect(
      screen.getByRole('dialog', { name: 'Capas del mapa' }),
    ).toBeInTheDocument()
    expect(sheet().queryByRole('button', { name: 'Añadir Relieve' })).toBeNull()

    await user.click(sheet().getByRole('button', { name: 'Añadir Radar de lluvia' }))
    expect(sheet().queryByRole('button', { name: 'Añadir Radar de lluvia' })).toBeNull()
    await user.click(sheet().getByRole('tab', { name: 'Activas' }))
    expect(sheet().getByText('Relieve')).toBeInTheDocument()
    expect(sheet().getByText('Radar de lluvia')).toBeInTheDocument()
    const stored = JSON.parse(localStorage.getItem('meteoml.layers.v1') ?? '{}') as {
      version: number
      layers: Array<{ id: string; visible: boolean }>
    }
    expect(stored.version).toBe(1)
    expect(stored.layers.map((layer) => [layer.id, layer.visible])).toEqual([
      ['hillshade', true],
      ['topo-relief', false],
      ['radar', true],
      ['buildings', false],
      ['wind', true],
      ['aircraft', false],
    ])
  })

  it('renders the desktop panel and the phone trigger from one set of controls', () => {
    renderMap()

    expect(screen.getByRole('button', { name: /^capas$/i })).toBeInTheDocument()
    /* Closed sheet: only the desktop panel's content is mounted. */
    expect(screen.getAllByLabelText('Mapa base')).toHaveLength(1)
    expect(screen.getAllByRole('button', { name: 'Añadir capa' })).toHaveLength(1)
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
