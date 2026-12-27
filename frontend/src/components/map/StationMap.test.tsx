import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi, type MockInstance } from 'vitest'

import type { StationCollection } from '@/api/schemas'
import { PreferencesProvider } from '@/app/preferences'
import { StationMap } from '@/components/map/StationMap'
import { defaultLayerPrefs } from '@/components/map/layer-catalog'
import {
  OFM_BUILDINGS_SOURCE,
  SPAIN_LIVE_CIRCLES_LAYER,
  SPAIN_LIVE_LABELS_LAYER,
  SPAIN_LIVE_SOURCE,
  SURFACE_GL_LAYER_ID,
} from '@/components/map/layer-engine'
import { STUDIO_UI_KEY } from '@/components/map/MapStudioDock'
import { resetMapMlCaches } from '@/components/map/ml-data'
import { resetRadarIndexCache } from '@/components/map/radar'
import { resetSpainLiveCache } from '@/components/map/spain-live'

const mocks = vi.hoisted(() => ({
  addControl: vi.fn(),
  addSource: vi.fn(),
  addLayer: vi.fn(),
  removeLayer: vi.fn(),
  moveLayer: vi.fn(),
  setPaintProperty: vi.fn(),
  setLayoutProperty: vi.fn(),
  setFeatureState: vi.fn(),
  setLight: vi.fn(),
  setSky: vi.fn(),
  setTiles: vi.fn(),
  setData: vi.fn(),
  setStyle: vi.fn(),
  easeTo: vi.fn(),
  scaleSetUnit: vi.fn(),
  mapOptions: null as Record<string, unknown> | null,
  maps: [] as unknown[],
  queryResult: [] as unknown[],
  bounds: [-9, 36, 4, 44] as [number, number, number, number],
  projected: { x: 120, y: 90 },
  tilesLoading: false,
  deferSetStyleLoad: false,
}))

vi.mock('@/components/map/weather-icons', () => ({
  WEATHER_IMAGE_PREFIX: 'meteoml-wc-',
  ensureMapIcons: vi.fn().mockResolvedValue(undefined),
}))

vi.mock('maplibre-gl', () => {
  class FakeMap {
    layers = new Map<string, Record<string, unknown>>()
    sources = new Map<string, unknown>()
    handlers = new Map<string, Array<(event: unknown) => void>>()
    styleLoaded = false
    constructor(options: unknown) {
      mocks.mapOptions = (options ?? null) as Record<string, unknown> | null
      mocks.maps.push(this)
      queueMicrotask(() => {
        this.styleLoaded = true
        this.emit('style.load', {})
      })
    }
    addControl(control: unknown, position?: string) {
      mocks.addControl(control, position)
    }
    removeControl() {}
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
      if (event === 'style.load') this.styleLoaded = true
      const listeners = this.handlers.get(event)
      if (!listeners) return
      for (const callback of listeners.slice()) callback(payload)
    }
    once(event: string, callback: () => void) {
      if (event === 'style.load') {
        const wrapper = () => {
          this.off(event, wrapper)
          callback()
        }
        this.on(event, wrapper)
      }
    }
    isStyleLoaded() {
      return this.styleLoaded && !mocks.tilesLoading
    }
    getLayer(id: string) {
      return this.layers.get(id)
    }
    getSource(id: string) {
      return this.sources.get(id)
    }
    addSource(id: string, spec: unknown) {
      mocks.addSource(id, spec)
      this.sources.set(id, { setTiles: mocks.setTiles, setData: mocks.setData })
    }
    addLayer(layer: { id: string } & Record<string, unknown>, beforeId?: string) {
      mocks.addLayer(layer, beforeId)
      this.layers.set(layer.id, layer)
    }
    removeLayer(id: string) {
      mocks.removeLayer(id)
      this.layers.delete(id)
    }
    removeSource(id: string) {
      this.sources.delete(id)
    }
    moveLayer(id: string, beforeId?: string) {
      mocks.moveLayer(id, beforeId)
    }
    setPaintProperty(id: string, name: string, value: unknown) {
      mocks.setPaintProperty(id, name, value)
    }
    setLayoutProperty(id: string, name: string, value: unknown) {
      mocks.setLayoutProperty(id, name, value)
    }
    setFeatureState(target: unknown, state: unknown) {
      mocks.setFeatureState(target, state)
    }
    setLight(light: unknown) {
      mocks.setLight(light)
    }
    setSky(sky: unknown) {
      mocks.setSky(sky)
    }
    setLayerZoomRange() {}
    getStyle() {
      return { layers: [{ id: 'waterway_label', type: 'symbol' }] }
    }
    setTerrain() {}
    easeTo(options: unknown) {
      mocks.easeTo(options)
    }
    getContainer() {
      return {
        clientWidth: 960,
        clientHeight: 640,
        getBoundingClientRect: () => ({ top: 64, left: 0, width: 960, height: 640 }),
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
    getCenter() {
      return { lng: -3.9, lat: 39.9 }
    }
    getBearing() {
      return 0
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
      return { ...mocks.projected }
    }
    getCanvas() {
      return { style: {}, setAttribute: () => {} }
    }
    triggerRepaint() {}
    resize() {}
    remove() {}
    setStyle(url: unknown, options?: unknown) {
      mocks.setStyle(url, options)
      this.layers.clear()
      this.sources.clear()
      this.styleLoaded = false
      if (!mocks.deferSetStyleLoad) {
        queueMicrotask(() => {
          this.styleLoaded = true
          this.emit('style.load', {})
        })
      }
    }
    setFilter() {}
    hasImage() {
      return false
    }
    addImage() {}
  }
  class FakeNavigationControl {
    constructor(_options?: unknown) {}
  }
  class FakeScaleControl {
    options: unknown
    constructor(options?: unknown) {
      this.options = options
    }
    setUnit(unit: string) {
      mocks.scaleSetUnit(unit)
    }
  }
  return {
    default: {
      Map: FakeMap,
      NavigationControl: FakeNavigationControl,
      ScaleControl: FakeScaleControl,
    },
    Map: FakeMap,
    NavigationControl: FakeNavigationControl,
    ScaleControl: FakeScaleControl,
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
        apparent_temperature: 23.8,
        relative_humidity: 48,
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
  localStorage.clear()
  resetMapMlCaches()
  resetRadarIndexCache()
  resetSpainLiveCache()
  mocks.addControl.mockClear()
  mocks.addSource.mockClear()
  mocks.addLayer.mockClear()
  mocks.removeLayer.mockClear()
  mocks.moveLayer.mockClear()
  mocks.setPaintProperty.mockClear()
  mocks.setLayoutProperty.mockClear()
  mocks.setFeatureState.mockClear()
  mocks.setLight.mockClear()
  mocks.setSky.mockClear()
  mocks.setTiles.mockClear()
  mocks.setData.mockClear()
  mocks.setStyle.mockClear()
  mocks.scaleSetUnit.mockClear()
  mocks.mapOptions = null
  mocks.maps.length = 0
  mocks.queryResult = []
  mocks.bounds = [-9, 36, 4, 44]
  mocks.projected = { x: 120, y: 90 }
  mocks.tilesLoading = false
  mocks.deferSetStyleLoad = false
  mocks.easeTo.mockClear()
  vi.stubGlobal('ResizeObserver', ResizeObserverStub)
  contextSpy = vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null)
})

afterEach(() => {
  contextSpy?.mockRestore()
  contextSpy = null
  vi.unstubAllGlobals()
  localStorage.clear()
})

function renderMap(selectedCity: string | null = null) {
  return render(
    <PreferencesProvider>
      <StationMap collection={COLLECTION} selectedCity={selectedCity} onSelect={vi.fn()} />
    </PreferencesProvider>,
  )
}

describe('StationMap 3D Atmosphere, WebGL2 Weather Layers & Micro-Scale Bar', () => {
  it('mounts active Wind + Spain Live layers, caps pixelRatio, lazy-skips hidden overlays until enabled, and renders Micro-Scale Bar with zero Leyenda', async () => {
    renderMap()
    await waitFor(() => expect(mocks.addLayer).toHaveBeenCalled())

    /* Backbuffer pixelRatio capped <= 1.5 for Retina fill-rate headroom. */
    expect(typeof mocks.mapOptions?.pixelRatio).toBe('number')
    expect(mocks.mapOptions?.pixelRatio as number).toBeLessThanOrEqual(1.5)
    expect(mocks.mapOptions?.locale).toMatchObject({
      'NavigationControl.ResetBearing': 'Restablecer orientación al norte',
    })

    /* MapLibre v5 atmosphere configured on style load. */
    expect(mocks.setLight).toHaveBeenCalled()
    expect(mocks.setSky).toHaveBeenCalled()

    const customLayer = (id: string) =>
      mocks.addLayer.mock.calls.find(([c]) => (c as { id: string }).id === id)?.[0] as
        | { id: string; type?: string; renderingMode?: string }
        | undefined

    /* Default active layers mount immediately. */
    expect(customLayer('meteoml-layer-wind')).toMatchObject({
      type: 'custom',
      renderingMode: '3d',
    })
    expect(mocks.addSource.mock.calls.some(([id]) => id === SPAIN_LIVE_SOURCE)).toBe(true)
    expect(customLayer(SPAIN_LIVE_CIRCLES_LAYER)?.type).toBe('circle')
    expect(customLayer(SPAIN_LIVE_LABELS_LAYER)?.type).toBe('symbol')

    /* Hidden overlays (clouds, weather-fx, surface, hillshade DEM) are LAZY-SKIPPED on initial load! */
    expect(customLayer('meteoml-layer-clouds')).toBeUndefined()
    expect(customLayer('meteoml-layer-weather-fx')).toBeUndefined()
    expect(customLayer(SURFACE_GL_LAYER_ID)).toBeUndefined()
    expect(
      mocks.addSource.mock.calls.some(([, spec]) => sourceType(spec) === 'raster-dem'),
    ).toBe(false)

    /* 1-click Quick-Icon Rail lazily mounts Clouds, WeatherFx, and Thermal Surface on demand. */
    await userEvent.click(screen.getByRole('button', { name: 'Alternar Nubes volumétricas' }))
    await userEvent.click(screen.getByRole('button', { name: 'Alternar Clima en vivo' }))
    await userEvent.click(screen.getByRole('button', { name: 'Alternar Campo térmico' }))
    await waitFor(() => {
      expect(customLayer('meteoml-layer-clouds')?.type).toBe('custom')
      expect(customLayer('meteoml-layer-weather-fx')?.type).toBe('custom')
      expect(customLayer(SURFACE_GL_LAYER_ID)?.type).toBe('custom')
    })

    /* 1-click 120 ciudades HUD pill uses opaque bg-panel/95 backing (readable on Oscuro!) and toggles cleanly. */
    const spainLiveBtn = screen.getByRole('button', {
      name: 'Alternar red en tiempo real de 120 ciudades de España',
    })
    expect(spainLiveBtn).toHaveAttribute('aria-pressed', 'true')
    expect(spainLiveBtn.className).toContain('bg-panel/95')
    expect(spainLiveBtn.className).toContain('text-accent')
    expect(spainLiveBtn.className).not.toContain('bg-accent-soft')
    await userEvent.click(spainLiveBtn)
    expect(spainLiveBtn).toHaveAttribute('aria-pressed', 'false')

    /* No legacy DOM wind canvas and zero Leyenda buttons! */
    expect(document.querySelector('[data-wind-field]')).toBeNull()
    expect(screen.queryByRole('button', { name: /leyenda/i })).toBeNull()

    /* Micro-Scale Bar & native ScaleControl are both present. */
    expect(screen.getByRole('region', { name: /Escala de color/ })).toBeInTheDocument()
    expect(mocks.addControl.mock.calls.some(([, pos]) => pos === 'bottom-left')).toBe(true)
  })

  it('uses lazy OpenFreeMap 3D buildings anchored below first symbol layer and falls back to CARTO on source error', async () => {
    const layers = defaultLayerPrefs().map((pref) =>
      pref.id === 'buildings' ? { ...pref, visible: true } : pref,
    )
    localStorage.setItem('meteoml.layers.v1', JSON.stringify({ version: 1, layers }))

    renderMap()
    await waitFor(() =>
      expect(mocks.addSource.mock.calls.some(([id]) => id === OFM_BUILDINGS_SOURCE)).toBe(true),
    )

    const ofmCall = mocks.addLayer.mock.calls.find(
      ([layer]) => (layer as { id: string }).id === 'meteoml-layer-buildings',
    )
    expect(ofmCall?.[0]).toMatchObject({
      type: 'fill-extrusion',
      source: OFM_BUILDINGS_SOURCE,
      'source-layer': 'building',
      minzoom: 13,
    })
    /* Anchored immediately below first basemap symbol layer so labels stay crisp above rooftops. */
    expect(ofmCall?.[1]).toBe('waterway_label')

    /* Simulate OpenFreeMap network outage -> seamless CARTO fallback! */
    const map = mocks.maps[0] as { emit: (event: string, payload: unknown) => void }
    act(() => map.emit('error', { sourceId: OFM_BUILDINGS_SOURCE, error: new Error('offline') }))

    await waitFor(() =>
      expect(
        mocks.addLayer.mock.calls.some(
          ([layer]) =>
            (layer as { id: string; source?: string }).id === 'meteoml-layer-buildings' &&
            (layer as { source?: string }).source === 'protomaps',
        ),
      ).toBe(true),
    )
  })

  it('switches basemap with { diff: false } and restores all active WebGL2, station, and Spain Live layers on style.load', async () => {
    const layers = defaultLayerPrefs().map((pref) =>
      pref.id === 'clouds' || pref.id === 'weather-fx' || pref.id === 'thermal'
        ? { ...pref, visible: true }
        : pref,
    )
    localStorage.setItem('meteoml.layers.v1', JSON.stringify({ version: 1, layers }))
    localStorage.setItem(
      STUDIO_UI_KEY,
      JSON.stringify({ version: 2, open: true, minimized: false, x: 0, y: 0 }),
    )
    mocks.deferSetStyleLoad = true

    renderMap()
    await waitFor(() => expect(mocks.addLayer).toHaveBeenCalled())

    const map = mocks.maps[0] as {
      layers: Map<string, unknown>
      sources: Map<string, unknown>
      emit: (event: string, payload: unknown) => void
    }
    expect(map.layers.has('meteoml-layer-wind')).toBe(true)
    expect(map.layers.has('meteoml-layer-clouds')).toBe(true)
    expect(map.layers.has('meteoml-layer-weather-fx')).toBe(true)
    expect(map.layers.has(SURFACE_GL_LAYER_ID)).toBe(true)
    expect(map.sources.has('meteoml-stations')).toBe(true)
    expect(map.sources.has(SPAIN_LIVE_SOURCE)).toBe(true)

    mocks.addLayer.mockClear()
    mocks.addSource.mockClear()

    /* Switch basemap in Escena tab -> setStyle called with { diff: false } and style cleared until style.load. */
    await userEvent.click(screen.getByRole('tab', { name: 'Escena' }))
    await userEvent.click(screen.getByRole('radio', { name: 'Voyager' }))

    expect(mocks.setStyle).toHaveBeenCalledWith(expect.any(String), { diff: false })
    /* Before style.load completes, apply() must NOT re-add layers onto the dying style. */
    expect(map.layers.size).toBe(0)
    expect(mocks.addLayer).not.toHaveBeenCalled()

    /* When the new basemap emits style.load, every WebGL2 custom layer + station + Spain Live restores cleanly. */
    act(() => map.emit('style.load', {}))
    await waitFor(() => expect(map.layers.has('meteoml-layer-wind')).toBe(true))
    expect(map.layers.has('meteoml-layer-clouds')).toBe(true)
    expect(map.layers.has('meteoml-layer-weather-fx')).toBe(true)
    expect(map.layers.has(SURFACE_GL_LAYER_ID)).toBe(true)
    expect(map.sources.has('meteoml-stations')).toBe(true)
    expect(map.sources.has(SPAIN_LIVE_SOURCE)).toBe(true)
    expect(map.layers.has(SPAIN_LIVE_CIRCLES_LAYER)).toBe(true)
  })

  it('applies layer toggles immediately even when map.isStyleLoaded() is false mid-tile-load', async () => {
    renderMap()
    await waitFor(() => expect(mocks.addLayer).toHaveBeenCalled())

    /* Simulate MapLibre downloading tiles mid-pan: isStyleLoaded() returns false, yet styleReadyRef is true. */
    mocks.tilesLoading = true
    mocks.setLayoutProperty.mockClear()

    const spainLiveBtn = screen.getByRole('button', {
      name: 'Alternar red en tiempo real de 120 ciudades de España',
    })
    await userEvent.click(spainLiveBtn)

    await waitFor(() =>
      expect(mocks.setLayoutProperty).toHaveBeenCalledWith(
        SPAIN_LIVE_CIRCLES_LAYER,
        'visibility',
        'none',
      ),
    )
  })

  it('does not dismiss activeLiveCity mini-card on Escape while a modal or Command Palette is open', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => ({
        ok: true,
        json: async () => ({
          type: 'FeatureCollection',
          count: 1,
          fetched_at: '2026-12-17T12:00:00Z',
          degraded: false,
          source: 'open-meteo',
          features: [
            {
              type: 'Feature',
              geometry: { type: 'Point', coordinates: [-6.97, 38.88] },
              properties: {
                name: 'Badajoz',
                province: 'Badajoz',
                community: 'Extremadura',
                elevation: 185,
                temperature: 14.2,
                apparent_temperature: 13.7,
                humidity: 54,
                rain: 0,
                precipitation: 0,
                weather_code: 1,
                cloud_cover: 20,
                pressure: 1019,
                wind_speed: 11,
                wind_direction: 250,
                wind_gusts: 19,
                observed_at: '2026-12-17T12:00:00Z',
              },
            },
          ],
        }),
      })),
    )

    renderMap()
    await waitFor(() => expect(mocks.addLayer).toHaveBeenCalled())
    const map = mocks.maps[0] as { emit: (event: string, payload: unknown) => void }
    await waitFor(() =>
      expect(
        mocks.setData.mock.calls.some(
          ([payload]) =>
            (payload as { features?: Array<{ properties?: { name?: string } }> })?.features?.some(
              (f) => f.properties?.name === 'Badajoz',
            ),
        ),
      ).toBe(true),
    )

    mocks.queryResult = [
      {
        type: 'Feature',
        layer: { id: SPAIN_LIVE_CIRCLES_LAYER },
        geometry: { type: 'Point', coordinates: [-6.97, 38.88] },
        properties: { name: 'Badajoz' },
      },
    ]
    act(() => map.emit('click', { point: { x: 120, y: 90 } }))
    expect(await screen.findByRole('dialog', { name: 'Badajoz' })).toBeInTheDocument()

    /* Modal open on top -> Escape must NOT close the live city card underneath. */
    const modal = document.createElement('div')
    modal.setAttribute('role', 'dialog')
    modal.setAttribute('aria-modal', 'true')
    document.body.appendChild(modal)
    await userEvent.keyboard('{Escape}')
    expect(screen.getByRole('dialog', { name: 'Badajoz' })).toBeInTheDocument()
    modal.remove()

    /* Once modal is gone, Escape cleanly closes the live city card. */
    await userEvent.keyboard('{Escape}')
    expect(screen.queryByRole('dialog', { name: 'Badajoz' })).toBeNull()
  })
})

describe('StationMap camera presets, 1-click 2D/3D pill & Campo ML HUD', () => {
  it('offers 1-click 2D/3D tilt toggle, Iberia/Canarias presets and Campo ML HUD', async () => {
    renderMap()
    await userEvent.click(screen.getByRole('button', { name: 'Centrar en Islas Canarias' }))
    expect(mocks.easeTo).toHaveBeenCalledWith(
      expect.objectContaining({ center: [-15.7, 28.3], zoom: 6.9, bearing: 0, pitch: 0 }),
    )

    const tiltBtn = screen.getByRole('button', { name: 'Cambiar cámara a vista 3D' })
    expect(tiltBtn).toHaveAttribute('aria-pressed', 'false')
    await userEvent.click(tiltBtn)
    expect(mocks.easeTo).toHaveBeenLastCalledWith(
      expect.objectContaining({ pitch: 52, bearing: -18, zoom: 14.8 }),
    )

    const mlToggle = screen.getByRole('button', { name: 'Campo ML' })
    await userEvent.click(mlToggle)
    expect(mlToggle).toHaveAttribute('aria-pressed', 'true')
    expect(screen.getByRole('group', { name: 'Diagnóstico espacial ML' })).toBeInTheDocument()

    const bottomDock = document.querySelector('[data-map-bottom-dock]') as HTMLElement
    expect(bottomDock.className).toContain('md:bottom-12')
    expect(bottomDock.className).toContain('md:left-[18.5rem]')
  })

  it('auto-enables weather-fx when picking a Vista previa mood and mounts cleanly with collection=null', async () => {
    localStorage.setItem(
      STUDIO_UI_KEY,
      JSON.stringify({ version: 2, open: true, minimized: false, x: 0, y: 0 }),
    )
    render(
      <PreferencesProvider>
        <StationMap collection={null} selectedCity={null} onSelect={vi.fn()} />
      </PreferencesProvider>,
    )
    await waitFor(() => expect(mocks.addLayer).toHaveBeenCalled())
    const map = mocks.maps[0] as { layers: Map<string, unknown> }
    expect(map.layers.has('meteoml-layer-weather-fx')).toBe(false)

    await userEvent.click(screen.getByRole('tab', { name: 'Escena' }))
    await userEvent.click(screen.getByRole('radio', { name: 'Tormenta' }))

    await waitFor(() => expect(map.layers.has('meteoml-layer-weather-fx')).toBe(true))
  })

  it('flies to deep-linked selectedCity once style.load completes and survives unmount/remount', async () => {
    const { unmount } = render(
      <PreferencesProvider>
        <StationMap collection={COLLECTION} selectedCity="Madrid" onSelect={vi.fn()} />
      </PreferencesProvider>,
    )
    await waitFor(() => expect(mocks.easeTo).toHaveBeenCalledTimes(1))
    expect(mocks.easeTo).toHaveBeenCalledWith(
      expect.objectContaining({ center: [-3.7, 40.4], zoom: 7 }),
    )

    /* Simulates React StrictMode unmount + fresh remount: lastFlownCityRef resets cleanly. */
    unmount()
    mocks.easeTo.mockClear()
    render(
      <PreferencesProvider>
        <StationMap collection={COLLECTION} selectedCity="Madrid" onSelect={vi.fn()} />
      </PreferencesProvider>,
    )
    await waitFor(() => expect(mocks.easeTo).toHaveBeenCalledTimes(1))
  })

  it('does NOT hijack the camera on 5-minute collection refetches for the same selectedCity', async () => {
    const { rerender } = render(
      <PreferencesProvider>
        <StationMap collection={COLLECTION} selectedCity="Madrid" onSelect={vi.fn()} />
      </PreferencesProvider>,
    )
    await waitFor(() => expect(mocks.easeTo).toHaveBeenCalledTimes(1))

    const refreshed: StationCollection = {
      type: 'FeatureCollection',
      features: COLLECTION.features.map((f) => ({
        ...f,
        properties: { ...f.properties, temperature: 25.1 },
      })),
    }
    rerender(
      <PreferencesProvider>
        <StationMap collection={refreshed} selectedCity="Madrid" onSelect={vi.fn()} />
      </PreferencesProvider>,
    )
    expect(mocks.easeTo).toHaveBeenCalledTimes(1)
  })
})

describe('StationMap inline error resilience & radar crossfade', () => {
  it('surfaces one broken layer inline in Activas and keeps the rest of the map alive', async () => {
    const layers = defaultLayerPrefs().map((pref) =>
      pref.id === 'topo-relief' ? { ...pref, visible: true } : pref,
    )
    localStorage.setItem('meteoml.layers.v1', JSON.stringify({ version: 1, layers }))
    localStorage.setItem(
      STUDIO_UI_KEY,
      JSON.stringify({ version: 2, open: true, minimized: false, x: 0, y: 0 }),
    )
    renderMap()
    await waitFor(() => expect(mocks.addLayer).toHaveBeenCalled())
    const map = mocks.maps[0] as { emit: (event: string, payload: unknown) => void }

    act(() =>
      map.emit('error', {
        sourceId: 'meteoml-source-topo-relief',
        error: new Error('tile 404'),
      }),
    )

    await userEvent.click(screen.getByRole('tab', { name: /Activas/ }))
    expect(await screen.findByText('No se pudo cargar esta capa.')).toBeInTheDocument()
    expect(mocks.addSource.mock.calls.some(([id]) => id === 'meteoml-stations')).toBe(true)
  })

  it('creates pooled per-frame radar sources clamped to zoom 7 without calling setTiles()', async () => {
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
      expect(
        mocks.addSource.mock.calls.some(([id]) => id === 'meteoml-source-radar-1000'),
      ).toBe(true),
    )
    expect(mocks.setTiles).not.toHaveBeenCalled()
  })
})

describe('StationMap mobile studio & zero-reflow detachable popup', () => {
  it('toggles layers cleanly inside the phone sheet without HUD overlap and persists to meteoml.layers.v1', async () => {
    const origMatchMedia = window.matchMedia
    window.matchMedia = vi.fn().mockImplementation((query: string) => ({
      matches: /max-width/.test(query),
      media: query,
      onchange: null,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      addListener: vi.fn(),
      removeListener: vi.fn(),
      dispatchEvent: vi.fn(),
    }))
    try {
      const user = userEvent.setup()
      renderMap()

      const capasBtn = screen.getByRole('button', { name: /^capas$/i })
      const hudGroup = screen.getByRole('button', {
        name: 'Alternar red en tiempo real de 120 ciudades de España',
      }).parentElement!
      /* Top-right HUD reserves left-16 clearance so Capas (left-3, w-11) has 0px overlap. */
      expect(hudGroup.className).toContain('left-16')

      const sheet = () => within(screen.getByRole('dialog', { name: 'Capas del mapa' }))
      await user.click(capasBtn)
      await user.click(sheet().getByRole('button', { name: 'Relieve' }))
      await user.click(sheet().getByRole('button', { name: 'Radar precipitaciones' }))

      const stored = JSON.parse(localStorage.getItem('meteoml.layers.v1') ?? '{}') as {
        version: number
        layers: Array<{ id: string; visible: boolean }>
      }
      expect(stored.version).toBe(1)
      expect(stored.layers.find((l) => l.id === 'hillshade')?.visible).toBe(true)
      expect(stored.layers.find((l) => l.id === 'radar')?.visible).toBe(true)
    } finally {
      window.matchMedia = origMatchMedia
    }
  })

  it('opens station popover on tap, tracks pan via translate3d, and navigates on Abrir estación', async () => {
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
    }
    await waitFor(() => expect(map.handlers.get('click')?.length).toBe(1))

    act(() => map.emit('click', { point: { x: 120, y: 90 } }))
    const dialog = await screen.findByRole('dialog', { name: 'Madrid' })
    expect(dialog.style.transform).toContain('translate3d(')
    const initialTransform = dialog.style.transform

    mocks.projected = { x: 340, y: 260 }
    act(() => map.emit('move', {}))
    expect(dialog.style.transform).not.toBe(initialTransform)

    await userEvent.click(screen.getByRole('button', { name: 'Abrir estación' }))
    expect(onSelect).toHaveBeenCalledWith('Madrid')
  })

  it('skips redundant moveLayer calls when only a layer opacity changes', async () => {
    renderMap()
    await waitFor(() => expect(mocks.addLayer).toHaveBeenCalled())

    await userEvent.click(screen.getByRole('button', { name: 'Abrir estudio de capas' }))
    await userEvent.click(screen.getByRole('tab', { name: /^Activas/ }))
    const windSlider = await screen.findByRole('slider', { name: 'Opacidad de Viento vivo 3D' })

    mocks.moveLayer.mockClear()
    fireEvent.change(windSlider, { target: { value: '80' } })

    await waitFor(() => expect((windSlider as HTMLInputElement).value).toBe('80'))
    expect(mocks.moveLayer).not.toHaveBeenCalled()
  })

  it('exposes the map as an accessible region', async () => {
    renderMap()
    await waitFor(() => expect(mocks.addLayer).toHaveBeenCalled())
    expect(
      screen.getByRole('region', { name: 'Mapa de estaciones meteorológicas' }),
    ).toBeInTheDocument()
  })
})
