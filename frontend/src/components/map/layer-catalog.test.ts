import { describe, expect, it } from 'vitest'

import {
  LAYER_CATALOG,
  LAYER_STORAGE_KEY,
  MAP_WIND_DOMAIN,
  applyExclusiveVisibility,
  defaultLayerPrefs,
  layerById,
  moveLayerPref,
  moveVisibleLayerPref,
  parseStoredLayers,
  resolveLayerId,
  serializeLayers,
  togglableLayers,
} from '@/components/map/layer-catalog'

describe('layer catalogue', () => {
  it('declares all 17 user-togglable real-data layers + fixed stations cleanly', () => {
    const ids = LAYER_CATALOG.map((layer) => layer.id)
    expect(new Set(ids).size).toBe(ids.length)
    expect(togglableLayers()).toHaveLength(17)
    for (const layer of LAYER_CATALOG) {
      expect(layer.label.length).toBeGreaterThan(0)
      expect(layer.source.attribution.length).toBeGreaterThan(0)
      expect(layer.minzoom).toBeLessThan(layer.maxzoom)
      expect(layer.defaultOpacity).toBeGreaterThanOrEqual(0)
      expect(layer.defaultOpacity).toBeLessThanOrEqual(1)
      /* Zero em-dashes in UI copy. */
      expect(layer.label).not.toContain('—')
      expect(layer.shortLabel ?? '').not.toContain('—')
      expect(layer.description ?? '').not.toContain('—')
      expect(layer.note ?? '').not.toContain('—')
      for (const legend of layer.legend ?? []) {
        expect(legend.title).not.toContain('—')
        expect(legend.hint).not.toContain('—')
      }
    }
  })

  it('is the single source for all 17 overlays and resolves Command Palette aliases', () => {
    expect(togglableLayers().map((layer) => layer.id)).toEqual([
      'hillshade',
      'topo-relief',
      'thermal',
      'apparent',
      'humidity',
      'barometric',
      'ml-skill',
      'ml-rain',
      'radar',
      'terminator',
      'isobars',
      'buildings',
      'wind',
      'clouds',
      'weather-fx',
      'aircraft',
      'spain-live',
    ])

    expect(resolveLayerId('buildings-3d')).toBe('buildings')
    expect(resolveLayerId('red-espana')).toBe('spain-live')
    expect(resolveLayerId('120-ciudades')).toBe('spain-live')
    expect(resolveLayerId('rain-prob')).toBe('ml-rain')
    expect(resolveLayerId('relief')).toBe('hillshade')
    expect(resolveLayerId('topo')).toBe('topo-relief')
    expect(layerById('buildings-3d')?.id).toBe('buildings')

    expect(layerById('topo-relief')?.source.tiles?.[0]).toContain('opentopomap.org')
    expect(layerById('radar')).toMatchObject({
      label: 'Radar precipitaciones',
      shortLabel: 'Radar precipitaciones',
      fade: { from: 7, to: 10.5 },
    })
    expect(layerById('radar')?.source.tiles).toEqual(['{radar}'])
    expect(layerById('buildings')).toMatchObject({
      renderer: 'buildings',
      defaultVisible: false,
      defaultOpacity: 0.78,
      minzoom: 13,
    })
    expect(layerById('wind')).toMatchObject({
      renderer: 'wind',
      defaultVisible: true,
      defaultOpacity: 0.65,
      userToggle: true,
    })
    expect(layerById('weather-fx')).toMatchObject({
      renderer: 'weather-fx',
      defaultVisible: false,
      defaultOpacity: 0.8,
      userToggle: true,
    })
    expect(layerById('wind')?.legend?.[0]).toMatchObject({
      ramp: 'wind',
      domain: MAP_WIND_DOMAIN,
    })
    const station = layerById('stations')
    expect(station?.userToggle).toBe(false)
    expect(station?.legend?.map((legend) => legend.ramp)).toEqual(['temp'])
  })

  it('enforces single-select exclusiveGroup for quantitative surface layers while stacking atmosphere', () => {
    let prefs = defaultLayerPrefs()
    prefs = applyExclusiveVisibility(prefs, 'weather-fx', true)
    prefs = applyExclusiveVisibility(prefs, 'thermal', true)
    expect(prefs.find((p) => p.id === 'thermal')?.visible).toBe(true)
    expect(prefs.find((p) => p.id === 'wind')?.visible).toBe(true)

    prefs = applyExclusiveVisibility(prefs, 'humidity', true)
    expect(prefs.find((p) => p.id === 'humidity')?.visible).toBe(true)
    expect(prefs.find((p) => p.id === 'thermal')?.visible).toBe(false)
    /* Atmosphere layers remain freely stacked! */
    expect(prefs.find((p) => p.id === 'wind')?.visible).toBe(true)
    expect(prefs.find((p) => p.id === 'weather-fx')?.visible).toBe(true)

    prefs = applyExclusiveVisibility(prefs, 'rain-prob', true)
    expect(prefs.find((p) => p.id === 'ml-rain')?.visible).toBe(true)
    expect(prefs.find((p) => p.id === 'humidity')?.visible).toBe(false)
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

  it('drops unknown ids, resolves aliases, appends newly catalogued layers and clamps opacity', () => {
    const raw = JSON.stringify({
      version: 1,
      layers: [
        { id: 'radar', visible: true, opacity: 4 },
        { id: 'buildings-3d', visible: true, opacity: 0.9 },
        { id: 'removed-layer', visible: true, opacity: 0.5 },
      ],
    })
    const parsed = parseStoredLayers(raw)!
    expect(parsed[0]).toEqual({ id: 'radar', visible: true, opacity: 1 })
    expect(parsed[1]).toEqual({ id: 'buildings', visible: true, opacity: 0.9 })
    expect(parsed).toHaveLength(17)
    expect(parsed.find((pref) => pref.id === 'topo-relief')).toEqual({
      id: 'topo-relief',
      visible: false,
      opacity: layerById('topo-relief')!.defaultOpacity,
    })
    expect(parsed.find((pref) => pref.id === 'wind')).toEqual({
      id: 'wind',
      visible: true,
      opacity: 0.65,
    })
  })

  it('keeps the user order and round-trips through serialize', () => {
    const prefs = defaultLayerPrefs()
    const reordered = moveLayerPref(prefs, 'radar', 'down')
    const parsed = parseStoredLayers(serializeLayers(reordered))!
    expect(parsed.map((pref) => pref.id).indexOf('radar')).toBe(
      prefs.map((pref) => pref.id).indexOf('radar') - 1,
    )
  })

  it('moves within the stack bounds and ignores unknown ids', () => {
    const prefs = defaultLayerPrefs()
    const movedUp = moveLayerPref(prefs, 'hillshade', 'up')
    expect(movedUp[0].id).toBe('topo-relief')
    expect(movedUp[1].id).toBe('hillshade')

    expect(moveLayerPref(prefs, 'hillshade', 'down')).toEqual(prefs)
    expect(moveLayerPref(prefs, 'nope', 'up')).toEqual(prefs)
  })

  it('skips intermediate hidden layers when moving a visible overlay with Alt+Arrow', () => {
    const prefs = defaultLayerPrefs().map((pref) =>
      pref.id === 'hillshade'
        ? { ...pref, visible: true }
        : pref.id === 'weather-fx' || pref.id === 'spain-live'
          ? { ...pref, visible: false }
          : pref,
    )
    const moved = moveVisibleLayerPref(prefs, 'hillshade', 'up')
    expect(moved.filter((pref) => pref.visible).map((pref) => pref.id)).toEqual([
      'wind',
      'hillshade',
    ])

    const movedBack = moveVisibleLayerPref(moved, 'hillshade', 'down')
    expect(movedBack.filter((pref) => pref.visible).map((pref) => pref.id)).toEqual([
      'hillshade',
      'wind',
    ])
  })
})
