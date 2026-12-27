import type maplibregl from 'maplibre-gl'
import { describe, expect, it, vi } from 'vitest'

import { layerById } from '@/components/map/layer-catalog'
import {
  MAX_CACHED_RADAR_FRAMES,
  RADAR_CROSSFADE_MS,
  RadarCrossfadeEngine,
  radarFrameLayerId,
  radarFrameSourceId,
} from '@/components/map/radar-engine'
import type { RadarFrame } from '@/components/map/radar'

function createFakeMap() {
  const sources = new Map<string, unknown>()
  const layers = new Map<string, Record<string, unknown>>()
  const setPaintProperty = vi.fn()
  const setLayoutProperty = vi.fn()
  const moveLayer = vi.fn()
  const removeLayer = vi.fn((id: string) => layers.delete(id))
  const removeSource = vi.fn((id: string) => sources.delete(id))
  const setTiles = vi.fn()

  const map = {
    getSource: (id: string) => sources.get(id),
    getLayer: (id: string) => layers.get(id),
    addSource: vi.fn((id: string, spec: unknown) => {
      sources.set(id, { spec, setTiles })
    }),
    addLayer: vi.fn((spec: { id: string }) => {
      layers.set(spec.id, spec)
    }),
    setPaintProperty,
    setLayoutProperty,
    setLayerZoomRange: vi.fn(),
    moveLayer,
    removeLayer,
    removeSource,
  } as unknown as maplibregl.Map

  return {
    map,
    sources,
    layers,
    setPaintProperty,
    setLayoutProperty,
    moveLayer,
    removeLayer,
    removeSource,
    setTiles,
  }
}

const FRAMES: RadarFrame[] = Array.from({ length: 10 }, (_, idx) => ({
  time: 1000 + idx * 600,
  path: `/v2/radar/f${idx}`,
  kind: idx < 8 ? 'past' : 'nowcast',
}))

describe('RadarCrossfadeEngine', () => {
  it('pre-warms the next frame at opacity 0 and crossfades without calling setTiles', () => {
    const fake = createFakeMap()
    const engine = new RadarCrossfadeEngine()
    const spec = layerById('radar')!
    const pref = { id: 'radar', visible: true, opacity: 0.7 }

    engine.sync(fake.map, {
      spec,
      pref,
      host: 'https://tilecache.rainviewer.com',
      current: FRAMES[0],
      next: FRAMES[1],
      beforeId: 'meteoml-stations-halo',
      animated: true,
    })

    expect(fake.sources.has(radarFrameSourceId(FRAMES[0].time))).toBe(true)
    expect(fake.sources.has(radarFrameSourceId(FRAMES[1].time))).toBe(true)
    expect(fake.setTiles).not.toHaveBeenCalled()

    expect(fake.setPaintProperty).toHaveBeenCalledWith(
      radarFrameLayerId(FRAMES[0].time),
      'raster-opacity-transition',
      { duration: RADAR_CROSSFADE_MS, delay: 0 },
    )
    expect(fake.setPaintProperty).toHaveBeenCalledWith(
      radarFrameLayerId(FRAMES[1].time),
      'raster-opacity',
      0,
    )

    /* Stepping to frame 1 reuses its pre-warmed source and sets transition 0 under reduced motion. */
    fake.setPaintProperty.mockClear()
    engine.sync(fake.map, {
      spec,
      pref,
      host: 'https://tilecache.rainviewer.com',
      current: FRAMES[1],
      next: FRAMES[2],
      beforeId: 'meteoml-stations-halo',
      animated: false,
    })
    expect(fake.setTiles).not.toHaveBeenCalled()
    expect(fake.setPaintProperty).toHaveBeenCalledWith(
      radarFrameLayerId(FRAMES[1].time),
      'raster-opacity-transition',
      { duration: 0, delay: 0 },
    )
  })

  it('evicts the oldest frames past MAX_CACHED_RADAR_FRAMES', () => {
    const fake = createFakeMap()
    const engine = new RadarCrossfadeEngine()
    const spec = layerById('radar')!
    const pref = { id: 'radar', visible: true, opacity: 0.7 }

    for (let i = 0; i < FRAMES.length; i += 1) {
      engine.sync(fake.map, {
        spec,
        pref,
        host: 'https://tilecache.rainviewer.com',
        current: FRAMES[i],
        next: FRAMES[(i + 1) % FRAMES.length],
        beforeId: 'meteoml-stations-halo',
        animated: true,
      })
    }

    expect(engine.cachedTimes.length).toBeLessThanOrEqual(MAX_CACHED_RADAR_FRAMES)
    expect(fake.removeLayer).toHaveBeenCalled()
    expect(fake.removeSource).toHaveBeenCalled()
  })
})
