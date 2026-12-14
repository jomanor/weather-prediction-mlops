import { describe, expect, it } from 'vitest'

import {
  LAYER_CATALOG,
  LAYER_STORAGE_KEY,
  MAP_WIND_DOMAIN,
  defaultLayerPrefs,
  layerById,
  moveLayerPref,
  parseStoredLayers,
  serializeLayers,
  togglableLayers,
} from '@/components/map/layer-catalog'

describe('layer catalogue', () => {
  it('declares every layer once, with a source, attribution and zoom range', () => {
    const ids = LAYER_CATALOG.map((layer) => layer.id)
    expect(new Set(ids).size).toBe(ids.length)
    for (const layer of LAYER_CATALOG) {
      expect(layer.label.length).toBeGreaterThan(0)
      expect(layer.source.attribution.length).toBeGreaterThan(0)
      expect(layer.minzoom).toBeLessThan(layer.maxzoom)
      expect(layer.defaultOpacity).toBeGreaterThanOrEqual(0)
      expect(layer.defaultOpacity).toBeLessThanOrEqual(1)
    }
  })

  it('is the single source for the user overlays and the station legends', () => {
    expect(togglableLayers().map((layer) => layer.id)).toEqual([
      'hillshade',
      'topo-relief',
      'radar',
      'buildings',
      'wind',
      'aircraft',
    ])
    expect(layerById('topo-relief')?.source.tiles?.[0]).toContain('opentopomap.org')
    expect(layerById('radar')?.fade).toEqual({ from: 7, to: 10.5 })
    expect(layerById('radar')?.source.tiles).toEqual(['{radar}'])
    /* PLAT-07: catalogue-declared, off by default, attribution on the source. */
    expect(layerById('aircraft')).toMatchObject({
      kind: 'vector',
      renderer: 'aircraft',
      defaultVisible: false,
      userToggle: true,
      source: { type: 'geojson', attribution: 'OpenSky Network' },
    })
    /* UI-11: 3D buildings are optional, off, and absent from the raster topo. */
    expect(layerById('buildings')).toMatchObject({
      renderer: 'buildings',
      defaultVisible: false,
      defaultOpacity: 0.65,
      vectorBasemapOnly: true,
      minzoom: 14,
      source: { type: 'basemap' },
    })
    /* UI-10: the interpolated wind is on by default and carries its legend. */
    expect(layerById('wind')).toMatchObject({
      renderer: 'wind',
      defaultVisible: true,
      defaultOpacity: 0.65,
      userToggle: true,
    })
    /* Honesty: the layer says what it is where it is switched on. */
    expect(layerById('wind')?.note).toMatch(/IDW/)
    expect(layerById('wind')?.legend?.[0]).toMatchObject({
      ramp: 'wind',
      title: 'Viento interpolado',
      domain: MAP_WIND_DOMAIN,
    })
    const station = layerById('stations')
    expect(station?.userToggle).toBe(false)
    expect(station?.legend?.map((legend) => legend.ramp)).toEqual(['temp'])
  })
})

describe('stored layer prefs', () => {
  it('uses a versioned key and a payload version', () => {
    expect(LAYER_STORAGE_KEY).toBe('meteoml.layers.v1')
    expect(JSON.parse(serializeLayers(defaultLayerPrefs()))).toMatchObject({ version: 1 })
  })

  it('falls back on unusable blobs', () => {
    expect(parseStoredLayers(null)).toBeNull()
    expect(parseStoredLayers('{not json')).toBeNull()
    expect(parseStoredLayers('[]')).toBeNull()
    expect(parseStoredLayers(JSON.stringify({ version: 99, layers: [] }))).toBeNull()
    expect(parseStoredLayers(JSON.stringify({ version: 1, layers: [] }))).toBeNull()
  })

  it('drops unknown ids, appends a newly catalogued layer and clamps opacity', () => {
    const raw = JSON.stringify({
      version: 1,
      layers: [
        { id: 'radar', visible: true, opacity: 4 },
        { id: 'removed-layer', visible: true, opacity: 0.5 },
      ],
    })
    const parsed = parseStoredLayers(raw)!
    expect(parsed.map((pref) => pref.id)).toEqual([
      'radar',
      'hillshade',
      'topo-relief',
      'buildings',
      'wind',
      'aircraft',
    ])
    expect(parsed[0]).toEqual({ id: 'radar', visible: true, opacity: 1 })
    /* The layer this build added keeps its catalogue default. */
    expect(parsed[2]).toEqual({
      id: 'topo-relief',
      visible: false,
      opacity: layerById('topo-relief')!.defaultOpacity,
    })
    expect(parsed[4]).toEqual({ id: 'wind', visible: true, opacity: 0.65 })
  })

  it('keeps the user order and round-trips through serialize', () => {
    const prefs = defaultLayerPrefs()
    const reordered = moveLayerPref(prefs, 'radar', 'down')
    const parsed = parseStoredLayers(serializeLayers(reordered))!
    expect(parsed.map((pref) => pref.id)).toEqual([
      'hillshade',
      'radar',
      'topo-relief',
      'buildings',
      'wind',
      'aircraft',
    ])
  })

  it('moves within the stack bounds and ignores unknown ids', () => {
    const prefs = defaultLayerPrefs()
    expect(moveLayerPref(prefs, 'hillshade', 'up').map((pref) => pref.id)).toEqual([
      'topo-relief',
      'hillshade',
      'radar',
      'buildings',
      'wind',
      'aircraft',
    ])
    expect(moveLayerPref(prefs, 'radar', 'down').map((pref) => pref.id)).toEqual([
      'hillshade',
      'radar',
      'topo-relief',
      'buildings',
      'wind',
      'aircraft',
    ])
    /* Already at the edge: no move, no error. */
    expect(moveLayerPref(prefs, 'hillshade', 'down')).toEqual(prefs)
    expect(moveLayerPref(prefs, 'nope', 'up')).toEqual(prefs)
  })
})
