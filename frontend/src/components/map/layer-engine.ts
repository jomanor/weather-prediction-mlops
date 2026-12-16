import type {
  ExpressionSpecification,
  FillExtrusionLayerSpecification,
  GeoJSONSourceSpecification,
  HillshadeLayerSpecification,
  RasterDEMSourceSpecification,
  RasterLayerSpecification,
  RasterSourceSpecification,
  SymbolLayerSpecification,
} from 'maplibre-gl'

import { AIRCRAFT_TRIANGLE_IMAGE } from './aircraft'
import type { LayerPref, MapLayerSpec } from './layer-catalog'

/**
 * CARTO's vector styles tile their `protomaps` source; the buildings live in
 * the `buildings` source-layer. Neither id is ours, so neither is namespaced.
 */
export const BASEMAP_VECTOR_SOURCE = 'protomaps'
export const BASEMAP_BUILDINGS_LAYER = 'buildings'

/** Ids are derived once so the control, engine and error handler cannot drift. */
export function overlaySourceId(layerId: string): string {
  return `meteoml-source-${layerId}`
}

export function overlayLayerId(layerId: string): string {
  return `meteoml-layer-${layerId}`
}

/**
 * Fill `{radar}` with the current frame. Returns `null` while the frame is not
 * known yet, so the layer is deferred instead of added with a broken URL.
 */
export function resolveTiles(spec: MapLayerSpec, radarUrl: string | null): string[] | null {
  const tiles = spec.source.tiles
  if (!tiles || tiles.length === 0) return null
  if (!tiles.some((template) => template.includes('{radar}'))) return [...tiles]
  if (!radarUrl) return null
  return tiles.map((template) => template.replaceAll('{radar}', radarUrl))
}

export function sourceSpecFor(
  spec: MapLayerSpec,
  radarUrl: string | null,
): RasterSourceSpecification | RasterDEMSourceSpecification | null {
  /* GeoJSON and basemap-backed layers have no source of our own to declare. */
  if (spec.source.type === 'geojson' || spec.source.type === 'basemap') return null
  const tiles = resolveTiles(spec, radarUrl)
  if (!tiles) return null
  if (spec.source.type === 'raster-dem') {
    return {
      type: 'raster-dem',
      tiles,
      tileSize: spec.source.tileSize ?? 256,
      maxzoom: spec.source.maxzoom,
      encoding: spec.source.encoding,
      attribution: spec.source.attribution,
    }
  }
  return {
    type: 'raster',
    tiles,
    tileSize: spec.source.tileSize ?? 256,
    maxzoom: spec.source.maxzoom,
    attribution: spec.source.attribution,
  }
}

/**
 * User opacity, with the declared fade for sources whose real zoom ceiling is
 * below the layer's (RainViewer stops at 7). Kept as a data expression so the
 * layer fades continuously as the user zooms instead of ending on an error
 * tile or a hard edge.
 */
export function opacityExpression(
  spec: MapLayerSpec,
  opacity: number,
): number | ExpressionSpecification {
  if (!spec.fade) return opacity
  const { from, to } = spec.fade
  return [
    'interpolate',
    ['linear'],
    ['zoom'],
    from,
    opacity,
    to,
    0,
  ] as unknown as ExpressionSpecification
}

/** GeoJSON source for a catalogue layer (currently the aircraft overlay). */
export function geojsonSourceSpec(
  spec: MapLayerSpec,
  data: GeoJSONSourceSpecification['data'],
): GeoJSONSourceSpecification {
  return { type: 'geojson', data, attribution: spec.source.attribution }
}

export interface SymbolLayerColors {
  color: string
  halo: string
  /** Fill for the basemap's 3D buildings; defaults to a mid neutral. */
  building?: string
}

/** Buildings fade in from zoom 14 and are fully faded by 16. */
export const BUILDINGS_FADE = { from: 14, to: 16 } as const

export function layerSpecFor(
  spec: MapLayerSpec,
  pref: LayerPref,
  hillshadeShadow: string,
  symbolColors: SymbolLayerColors = { color: '#111', halo: '#fff' },
):
  | RasterLayerSpecification
  | HillshadeLayerSpecification
  | SymbolLayerSpecification
  | FillExtrusionLayerSpecification
  | null {
  /* Drawn by `WindFieldCanvas`; the catalogue only carries its controls. */
  if (spec.renderer === 'stations' || spec.renderer === 'wind') return null
  const visibility = pref.visible ? 'visible' : 'none'
  const source = overlaySourceId(spec.id)
  const id = overlayLayerId(spec.id)
  if (spec.renderer === 'buildings') {
    return {
      id,
      type: 'fill-extrusion',
      source: BASEMAP_VECTOR_SOURCE,
      'source-layer': BASEMAP_BUILDINGS_LAYER,
      minzoom: spec.minzoom,
      maxzoom: spec.maxzoom,
      layout: { visibility },
      paint: {
        'fill-extrusion-color': symbolColors.building ?? '#9aa4b2',
        /* Heights come from the tile's own attributes, never a guess. */
        'fill-extrusion-height': ['coalesce', ['get', 'height'], 0],
        'fill-extrusion-base': ['coalesce', ['get', 'min_height'], 0],
        'fill-extrusion-opacity': [
          'interpolate',
          ['linear'],
          ['zoom'],
          BUILDINGS_FADE.from,
          0,
          BUILDINGS_FADE.to,
          pref.opacity,
        ],
      },
    }
  }
  if (spec.renderer === 'aircraft') {
    return {
      id,
      type: 'symbol',
      source,
      minzoom: spec.minzoom,
      maxzoom: spec.maxzoom,
      layout: {
        visibility,
        'icon-image': AIRCRAFT_TRIANGLE_IMAGE,
        /* A 10° viewport can return ~200 aircraft; at z7 a 0.5 triangle is a
           solid pile of arrows. Shrink them on wide views and grow to the
           readable size by the time the map is close enough to label. */
        'icon-size': ['interpolate', ['linear'], ['zoom'], 7, 0.3, 10, 0.5],
        /* OpenSky's true track is clockwise from north and the triangle points
           north, so the rotation is the heading itself. */
        'icon-rotate': ['coalesce', ['get', 'heading'], 0],
        'icon-rotation-alignment': 'map',
        'icon-allow-overlap': true,
        'icon-ignore-placement': true,
      },
      paint: {
        'icon-color': symbolColors.color,
        'icon-halo-color': symbolColors.halo,
        'icon-halo-width': 1.2,
        /* Same reason: dense traffic at z7 reads as a faint swarm, not noise. */
        'icon-opacity': ['interpolate', ['linear'], ['zoom'], 7, pref.opacity * 0.45, 9.5, pref.opacity],
      },
    }
  }
  if (spec.renderer === 'hillshade') {
    return {
      id,
      type: 'hillshade',
      source,
      minzoom: spec.minzoom,
      maxzoom: spec.maxzoom,
      layout: { visibility },
      paint: {
        /* Hillshade has no opacity property; exaggeration is the same visual
           knob (0 flattens the relief, 1 is the full shading). */
        'hillshade-exaggeration': pref.opacity,
        'hillshade-shadow-color': hillshadeShadow,
      },
    }
  }
  return {
    id,
    type: 'raster',
    source,
    minzoom: spec.minzoom,
    maxzoom: spec.maxzoom,
    layout: { visibility },
    paint: { 'raster-opacity': opacityExpression(spec, pref.opacity) },
  }
}

/** Bottom → top: the order MapLibre's stack and the stored array share. */
export function orderedLayerPrefs(
  prefs: readonly LayerPref[],
  catalog: readonly MapLayerSpec[],
): Array<{ spec: MapLayerSpec; pref: LayerPref }> {
  const byId = new Map(catalog.filter((layer) => layer.userToggle).map((layer) => [layer.id, layer]))
  const ordered: Array<{ spec: MapLayerSpec; pref: LayerPref }> = []
  for (const pref of prefs) {
    const spec = byId.get(pref.id)
    /* `wind` has no MapLibre layer: the canvas reads its pref directly. */
    if (spec && spec.renderer !== 'wind') ordered.push({ spec, pref })
  }
  return ordered
}

function sourceIdOf(event: unknown): string | null {
  if (!event || typeof event !== 'object' || !('sourceId' in event)) return null
  const sourceId = event.sourceId
  return typeof sourceId === 'string' ? sourceId : null
}

/**
 * MapLibre reports a failed tile/source with `sourceId`. Only errors that map
 * to a catalogue source become an inline layer error; basemap/glyph noise is
 * ignored so it can never take the interface down.
 */
export function failingLayerId(
  event: unknown,
  catalog: readonly MapLayerSpec[],
): string | null {
  const sourceId = sourceIdOf(event)
  if (!sourceId) return null
  return catalog.find((layer) => overlaySourceId(layer.id) === sourceId)?.id ?? null
}

/** A source that later loads clears its previous inline error. */
export function loadedLayerId(
  event: unknown,
  catalog: readonly MapLayerSpec[],
): string | null {
  if (!event || typeof event !== 'object' || !('isSourceLoaded' in event)) return null
  if (event.isSourceLoaded !== true) return null
  const sourceId = sourceIdOf(event)
  if (!sourceId) return null
  return catalog.find((layer) => overlaySourceId(layer.id) === sourceId)?.id ?? null
}
