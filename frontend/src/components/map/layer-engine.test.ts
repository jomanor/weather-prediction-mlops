import { describe, expect, it } from 'vitest'

import {
  LAYER_CATALOG,
  defaultLayerPrefs,
  layerById,
  type LayerPref,
  type MapLayerSpec,
} from '@/components/map/layer-catalog'
import {
  failingLayerId,
  layerSpecFor,
  loadedLayerId,
  opacityExpression,
  orderedLayerPrefs,
  overlayLayerId,
  overlaySourceId,
  resolveTiles,
  sourceSpecFor,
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
    const minzoom = layer.minzoom ?? 0
    const maxzoom = layer.maxzoom ?? 0
    /* MapLibre hides a layer when zoom >= maxzoom. OpenTopoMap serves z17
       tiles, so the overlay must still draw at z16.9, z17 and z18 while the
       source itself stops requesting new tiles at 17. */
    for (const zoom of [16.9, 17, 18]) {
      expect(zoom).toBeGreaterThanOrEqual(minzoom)
      expect(zoom).toBeLessThan(maxzoom)
    }
    expect(maxzoom).toBe(19)
    expect(sourceSpecFor(spec, null)?.maxzoom).toBe(17)
  })

  it('passes a bad URL through to MapLibre instead of hiding it', () => {
    const broken: MapLayerSpec = {
      ...layerById('topo-relief')!,
      id: 'broken',
      source: {
        type: 'raster',
        tiles: ['https://broken.invalid/{z}/{x}/{y}.png'],
        attribution: 'Test',
      },
    }
    expect(sourceSpecFor(broken, null)?.tiles).toEqual(['https://broken.invalid/{z}/{x}/{y}.png'])
    /* MapLibre reports the failed source by id; that maps back to one row. */
    expect(failingLayerId({ sourceId: overlaySourceId('broken') }, [broken])).toBe('broken')
    expect(failingLayerId({ sourceId: 'carto-basemap' }, [broken])).toBeNull()
    expect(failingLayerId({ error: new Error('tile 404') }, [broken])).toBeNull()
  })

  it('clears an inline error when the same source eventually loads', () => {
    const event = { sourceId: overlaySourceId('radar'), isSourceLoaded: true }
    expect(loadedLayerId(event, LAYER_CATALOG)).toBe('radar')
    expect(loadedLayerId({ ...event, isSourceLoaded: false }, LAYER_CATALOG)).toBeNull()
    expect(loadedLayerId({ sourceId: 'other', isSourceLoaded: true }, LAYER_CATALOG)).toBeNull()
  })
})

describe('layer engine paint and stack', () => {
  it('maps user opacity per renderer and fades radar out before its ceiling', () => {
    const raster = layerSpecFor(layerById('topo-relief')!, pref('topo-relief', { opacity: 0.4 }), '#000')
    if (raster?.type !== 'raster') throw new Error('expected a raster layer')
    expect(raster.paint?.['raster-opacity']).toBe(0.4)
    expect(raster.minzoom).toBe(0)
    expect(raster.maxzoom).toBe(19)

    const hillshade = layerSpecFor(layerById('hillshade')!, pref('hillshade', { opacity: 0.5 }), '#111')
    if (hillshade?.type !== 'hillshade') throw new Error('expected a hillshade layer')
    expect(hillshade.paint?.['hillshade-exaggeration']).toBe(0.5)
    expect(hillshade.paint?.['hillshade-shadow-color']).toBe('#111')

    const fade = opacityExpression(layerById('radar')!, 0.7) as unknown[]
    expect(fade[0]).toBe('interpolate')
    expect(fade[fade.length - 2]).toBe(10.5)
    expect(fade[fade.length - 1]).toBe(0)
    expect(opacityExpression(layerById('hillshade')!, 0.35)).toBe(0.35)
  })

  it('applies visibility and hides the station entry from the overlay stack', () => {
    const hidden = layerSpecFor(layerById('radar')!, pref('radar', { visible: false }), '#000')
    expect(hidden?.layout?.visibility).toBe('none')
    expect(layerSpecFor(layerById('stations')!, pref('stations'), '#000')).toBeNull()
    /* The wind canvas is not a MapLibre layer; the catalogue only owns its UI. */
    expect(layerSpecFor(layerById('wind')!, pref('wind'), '#000')).toBeNull()
    expect(overlayLayerId('radar')).toBe('meteoml-layer-radar')
    expect(overlaySourceId('radar')).toBe('meteoml-source-radar')
  })

  it('extrudes buildings from the basemap tiles, fading in from zoom 14 to 16', () => {
    const layer = layerSpecFor(layerById('buildings')!, pref('buildings'), '#000', {
      color: '#111',
      halo: '#fff',
      building: '#ccd',
    })
    if (layer?.type !== 'fill-extrusion') throw new Error('expected a fill-extrusion layer')
    expect(layer.source).toBe('protomaps')
    expect(layer['source-layer']).toBe('buildings')
    expect(layer.minzoom).toBe(14)
    expect(layer.layout?.visibility).toBe('none')
    expect(layer.paint?.['fill-extrusion-color']).toBe('#ccd')
    expect(layer.paint?.['fill-extrusion-height']).toEqual(['coalesce', ['get', 'height'], 0])
    expect(layer.paint?.['fill-extrusion-base']).toEqual(['coalesce', ['get', 'min_height'], 0])
    const opacity = layer.paint?.['fill-extrusion-opacity'] as unknown[]
    expect(opacity[0]).toBe('interpolate')
    expect(opacity).toEqual(['interpolate', ['linear'], ['zoom'], 14, 0, 16, 0.65])
    /* No source of ours: the tiles belong to the CARTO vector basemap. */
    expect(sourceSpecFor(layerById('buildings')!, null)).toBeNull()
  })

  it('returns the stored bottom → top order without the station layer', () => {
    const prefs = defaultLayerPrefs()
    expect(orderedLayerPrefs(prefs, LAYER_CATALOG).map(({ spec }) => spec.id)).toEqual([
      'hillshade',
      'topo-relief',
      'radar',
      'buildings',
      'aircraft',
    ])
    const moved = [prefs[0], prefs[2], prefs[1]]
    expect(orderedLayerPrefs(moved, LAYER_CATALOG).map(({ spec }) => spec.id)).toEqual([
      'hillshade',
      'radar',
      'topo-relief',
    ])
  })
})

describe('aircraft markers', () => {
  it('scales and fades the triangle with zoom so a 10° viewport is not a pile of arrows', () => {
    const spec = layerById('aircraft')!
    const layer = layerSpecFor(spec, pref('aircraft', { opacity: 0.8 }), '#000')
    if (!layer || layer.type !== 'symbol') throw new Error('expected an aircraft symbol layer')

    /* Zoom-interpolated, never a constant: a 10° bbox can return ~200 aircraft
       and at z7 a fixed 0.5 triangle saturates the map. */
    expect(Array.isArray(layer.layout?.['icon-size'])).toBe(true)
    expect(layer.layout?.['icon-size']).toEqual([
      'interpolate',
      ['linear'],
      ['zoom'],
      7,
      0.3,
      10,
      0.5,
    ])
    expect(Array.isArray(layer.paint?.['icon-opacity'])).toBe(true)
    expect(layer.paint?.['icon-opacity']).toEqual([
      'interpolate',
      ['linear'],
      ['zoom'],
      7,
      0.8 * 0.45,
      9.5,
      0.8,
    ])
  })
})
