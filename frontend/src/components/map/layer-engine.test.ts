import type maplibregl from 'maplibre-gl'
import { describe, expect, it, vi } from 'vitest'

import {
  LAYER_CATALOG,
  defaultLayerPrefs,
  layerById,
  type LayerPref,
  type MapLayerSpec,
} from '@/components/map/layer-catalog'
import {
  BUILDINGS_FADE,
  ISOBARS_LAYER,
  OFM_BUILDINGS_SOURCE,
  STATION_UNCERTAINTY_LAYER,
  TERMINATOR_NIGHT_LAYER,
  TERMINATOR_TWILIGHT_LAYER,
  aircraftOpacityExpression,
  applyAtmosphereTheme,
  cartoBuildingsFallbackSpec,
  failingLayerId,
  findFirstSymbolLayerId,
  isobarLineLayerSpec,
  layerSpecFor,
  loadedLayerId,
  ofmBuildingsLayerSpec,
  opacityExpression,
  orderedLayerPrefs,
  overlaySourceId,
  resolveTiles,
  sourceSpecFor,
  stationUncertaintyLayerSpec,
  terminatorNightLayerSpec,
  terminatorTwilightLayerSpec,
} from '@/components/map/layer-engine'

const RADAR_URL = 'https://tilecache.rainviewer.com/v2/radar/abc/256/{z}/{x}/{y}/2/1_1.png'

function pref(id: string, overrides: Partial<LayerPref> = {}): LayerPref {
  const spec = layerById(id)!
  return { id, visible: spec.defaultVisible, opacity: spec.defaultOpacity, ...overrides }
}

describe('layer engine sources', () => {
  it('resolves every raster template and defers radar until the frame exists', () => {
    expect(sourceSpecFor(layerById('topo-relief')!, null)?.tiles).toEqual([
      'https://tile.opentopomap.org/{z}/{x}/{y}.png',
    ])
    expect(resolveTiles(layerById('radar')!, null)).toBeNull()
    expect(resolveTiles(layerById('radar')!, RADAR_URL)).toEqual([RADAR_URL])
  })

  it('keeps the topo-relief layer visible past the source zoom ceiling', () => {
    const spec = layerById('topo-relief')!
    const layer = layerSpecFor(spec, pref('topo-relief'), '#000')
    if (!layer) throw new Error('expected a topo-relief layer')
    expect(layer.minzoom ?? 0).toBe(0)
    expect(layer.maxzoom ?? 0).toBe(19)
    expect(sourceSpecFor(spec, null)?.maxzoom).toBe(17)
  })

  it('maps pooled radar source ids cleanly for error & loaded events', () => {
    const broken: MapLayerSpec = {
      ...layerById('topo-relief')!,
      id: 'broken',
      source: {
        type: 'raster',
        tiles: ['https://broken.invalid/{z}/{x}/{y}.png'],
        attribution: 'Test',
      },
    }
    expect(failingLayerId({ sourceId: overlaySourceId('broken') }, [broken])).toBe('broken')
    expect(failingLayerId({ sourceId: 'meteoml-source-radar-1700000' }, LAYER_CATALOG)).toBe('radar')
    expect(failingLayerId({ sourceId: 'carto-basemap' }, [broken])).toBeNull()
    expect(
      loadedLayerId({ sourceId: 'meteoml-source-radar-1700000', isSourceLoaded: true }, LAYER_CATALOG),
    ).toBe('radar')
  })
})

describe('layer engine 3D buildings, atmosphere & terminator specs', () => {
  it('builds OpenFreeMap primary and CARTO non-zero height fallback 3D building specs', () => {
    const ofm = ofmBuildingsLayerSpec(true, 0.78, true)
    expect(ofm.source).toBe(OFM_BUILDINGS_SOURCE)
    expect(ofm['source-layer']).toBe('building')
    expect(ofm.minzoom).toBe(13)
    expect(ofm.paint?.['fill-extrusion-vertical-gradient']).toBe(true)
    expect(JSON.stringify(ofm.filter)).toContain('hide_3d')
    expect(ofm.paint?.['fill-extrusion-opacity']).toEqual([
      'interpolate',
      ['linear'],
      ['zoom'],
      BUILDINGS_FADE.from,
      0,
      BUILDINGS_FADE.to,
      0.78,
    ])

    const carto = cartoBuildingsFallbackSpec(false, 0.78, false)
    expect(carto.source).toBe('protomaps')
    expect(carto['source-layer']).toBe('buildings')
    expect(carto.layout?.visibility).toBe('none')
    expect(carto.paint?.['fill-extrusion-vertical-gradient']).toBe(true)
    /* Must never collapse missing heights to 0 m pancakes (uses 16 m / 10 m fallback). */
    const heightJson = JSON.stringify(carto.paint?.['fill-extrusion-height'])
    expect(heightJson).toContain('building_part')
    expect(heightJson).toContain('16')
    expect(heightJson).toContain('10')
  })

  it('applies MapLibre v5 setLight + setSky atmosphere and finds first basemap symbol layer', () => {
    const setLight = vi.fn()
    const setSky = vi.fn()
    const fakeMap = {
      setLight,
      setSky,
      getStyle: () => ({
        layers: [
          { id: 'landcover', type: 'fill' },
          { id: 'meteoml-stations-points', type: 'symbol' },
          { id: 'waterway_label', type: 'symbol' },
        ],
      }),
    } as unknown as maplibregl.Map

    expect(findFirstSymbolLayerId(fakeMap)).toBe('waterway_label')
    applyAtmosphereTheme(fakeMap, false, 195)
    expect(setLight).toHaveBeenCalledWith(expect.objectContaining({ anchor: 'map', intensity: 0.38 }))
    expect(setSky).toHaveBeenCalledTimes(1)
  })

  it('builds terminator night/twilight, isobar, uncertainty and aircraft specs', () => {
    expect(terminatorNightLayerSpec(true, 0.32, true).id).toBe(TERMINATOR_NIGHT_LAYER)
    expect(terminatorTwilightLayerSpec(true, 0.32, false).id).toBe(TERMINATOR_TWILIGHT_LAYER)
    expect(isobarLineLayerSpec(true, 0.8, '#333').id).toBe(ISOBARS_LAYER)
    expect(stationUncertaintyLayerSpec('meteoml-stations', true, 0.65, '#5b3fd6').id).toBe(
      STATION_UNCERTAINTY_LAYER,
    )

    for (const customId of [
      'stations',
      'wind',
      'clouds',
      'weather-fx',
      'thermal',
      'apparent',
      'humidity',
      'barometric',
      'isobars',
      'terminator',
      'ml-skill',
      'ml-rain',
    ]) {
      expect(layerSpecFor(layerById(customId)!, pref(customId), '#000')).toBeNull()
    }

    const fade = opacityExpression(layerById('radar')!, 0.7) as unknown[]
    expect(fade[0]).toBe('interpolate')
    expect(fade.at(-1)).toBe(0)

    const air = layerSpecFor(layerById('aircraft')!, pref('aircraft', { opacity: 0.8 }), '#000')
    expect(air?.type).toBe('symbol')
    if (air?.type === 'symbol') {
      expect(air.paint?.['icon-opacity']).toEqual(aircraftOpacityExpression(0.8))
    }

    expect(orderedLayerPrefs(defaultLayerPrefs(), LAYER_CATALOG)).toHaveLength(17)
  })
})
