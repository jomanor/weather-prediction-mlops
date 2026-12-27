import type maplibregl from 'maplibre-gl'
import type {
  CircleLayerSpecification,
  ExpressionSpecification,
  FillExtrusionLayerSpecification,
  FillLayerSpecification,
  GeoJSONSourceSpecification,
  HillshadeLayerSpecification,
  LineLayerSpecification,
  RasterDEMSourceSpecification,
  RasterLayerSpecification,
  RasterSourceSpecification,
  SymbolLayerSpecification,
} from 'maplibre-gl'

import { AIRCRAFT_TRIANGLE_IMAGE } from './aircraft'
import type { LayerPref, MapLayerSpec } from './layer-catalog'

/**
 * CARTO's vector styles tile their `protomaps` source; buildings live in
 * `buildings`. OpenFreeMap's keyless `planet` TileJSON supplies 100 %
 * `render_height` + `hide_3d` deduplication starting at z13 across all basemaps.
 */
export const BASEMAP_VECTOR_SOURCE = 'protomaps'
export const BASEMAP_BUILDINGS_LAYER = 'buildings'
export const CARTO_FAKE_BUILDINGS_LAYER = 'building-top'

export const OFM_BUILDINGS_SOURCE = 'meteoml-source-buildings-ofm'
export const OFM_PLANET_TILEJSON = 'https://tiles.openfreemap.org/planet'
export const OFM_BUILDINGS_SOURCE_LAYER = 'building'

export const SURFACE_GL_LAYER_ID = 'meteoml-layer-surface'

export const ISOBARS_SOURCE = 'meteoml-source-isobars'
export const ISOBARS_LAYER = 'meteoml-layer-isobars'
export const ISOBARS_LABELS_LAYER = 'meteoml-layer-isobars-labels'
export const ISOBARS_CENTERS_SOURCE = 'meteoml-source-isobars-centers'
export const ISOBARS_CENTERS_LAYER = 'meteoml-layer-isobars-centers'

export const ISOTHERMS_SOURCE = 'meteoml-source-thermal-contours'
export const ISOTHERMS_LAYER = 'meteoml-layer-thermal-contours'

export const TERMINATOR_NIGHT_SOURCE = 'meteoml-source-terminator-night'
export const TERMINATOR_NIGHT_LAYER = 'meteoml-layer-terminator-night'
export const TERMINATOR_TWILIGHT_SOURCE = 'meteoml-source-terminator-twilight'
export const TERMINATOR_TWILIGHT_LAYER = 'meteoml-layer-terminator-twilight'

export const AIRCRAFT_TRAILS_SOURCE = 'meteoml-source-aircraft-trails'
export const AIRCRAFT_TRAILS_LAYER = 'meteoml-layer-aircraft-trails'

export const SPAIN_LIVE_SOURCE = 'meteoml-spain-live'
export const SPAIN_LIVE_CIRCLES_LAYER = 'meteoml-layer-spain-live-circles'
export const SPAIN_LIVE_LABELS_LAYER = 'meteoml-layer-spain-live-labels'

export const STATION_UNCERTAINTY_LAYER = 'meteoml-stations-uncertainty'

/** Smooth rising entrance between z13 and z14.4 so buildings grow from the plan. */
export const BUILDINGS_FADE = { from: 13, to: 14.4 } as const

export function overlaySourceId(layerId: string): string {
  return `meteoml-source-${layerId}`
}

export function overlayLayerId(layerId: string): string {
  return `meteoml-layer-${layerId}`
}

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

export function aircraftOpacityExpression(opacity: number): ExpressionSpecification {
  return [
    'interpolate',
    ['linear'],
    ['zoom'],
    7,
    opacity * 0.45,
    9.5,
    opacity,
  ] as unknown as ExpressionSpecification
}

export function geojsonSourceSpec(
  spec: MapLayerSpec,
  data: GeoJSONSourceSpecification['data'],
): GeoJSONSourceSpecification {
  return { type: 'geojson', data, attribution: spec.source.attribution }
}

/** Editorial height-banded architectural extrusion palette (light & dark themes). */
export function buildingPalette(isDark: boolean) {
  return isDark
    ? { base: '#1b2029', mid: '#252d3b', tall: '#323e52', spire: '#43536d' }
    : { base: '#dce2ea', mid: '#cbd4e1', tall: '#b5c3d6', spire: '#98abc4' }
}

/**
 * Primary OpenFreeMap 3D building layer (`render_height` 100 % populated +
 * `hide_3d` deduplication + smooth z13 -> z14.2 rising entrance).
 */
export function ofmBuildingsLayerSpec(
  visible: boolean,
  opacity: number,
  isDark: boolean,
): FillExtrusionLayerSpecification {
  const pal = buildingPalette(isDark)
  const heightExpr: ExpressionSpecification = [
    'max',
    ['coalesce', ['get', 'render_height'], 10],
    3,
  ]
  return {
    id: overlayLayerId('buildings'),
    type: 'fill-extrusion',
    source: OFM_BUILDINGS_SOURCE,
    'source-layer': OFM_BUILDINGS_SOURCE_LAYER,
    minzoom: 13,
    maxzoom: 22,
    filter: [
      'all',
      ['!=', ['get', 'hide_3d'], true],
      ['>=', ['coalesce', ['get', 'render_height'], 10], 5],
    ],
    layout: { visibility: visible ? 'visible' : 'none' },
    paint: {
      'fill-extrusion-color': [
        'interpolate',
        ['linear'],
        heightExpr,
        0,
        pal.base,
        22,
        pal.mid,
        60,
        pal.tall,
        140,
        pal.spire,
      ],
      'fill-extrusion-height': [
        'interpolate',
        ['linear'],
        ['zoom'],
        13,
        0,
        14.2,
        heightExpr,
      ],
      'fill-extrusion-base': [
        'interpolate',
        ['linear'],
        ['zoom'],
        13,
        0,
        14.2,
        ['max', ['coalesce', ['get', 'render_min_height'], 0], 0],
      ],
      'fill-extrusion-vertical-gradient': true,
      'fill-extrusion-opacity': [
        'interpolate',
        ['linear'],
        ['zoom'],
        BUILDINGS_FADE.from,
        0,
        BUILDINGS_FADE.to,
        opacity,
      ],
    },
  }
}

/**
 * Zero-cost CARTO fallback when OpenFreeMap is unreachable: replaces the old
 * `coalesce(..., 0)` 0 m pancake bug with smart 16 m (`building_part`) / 10 m
 * (`building`) architectural heights.
 */
export function cartoBuildingsFallbackSpec(
  visible: boolean,
  opacity: number,
  isDark: boolean,
): FillExtrusionLayerSpecification {
  const pal = buildingPalette(isDark)
  const heightExpr: ExpressionSpecification = [
    'max',
    [
      'coalesce',
      ['get', 'height'],
      ['case', ['==', ['get', 'kind'], 'building_part'], 16, 10],
    ],
    3,
  ]
  return {
    id: overlayLayerId('buildings'),
    type: 'fill-extrusion',
    source: BASEMAP_VECTOR_SOURCE,
    'source-layer': BASEMAP_BUILDINGS_LAYER,
    minzoom: 13,
    maxzoom: 22,
    layout: { visibility: visible ? 'visible' : 'none' },
    paint: {
      'fill-extrusion-color': [
        'interpolate',
        ['linear'],
        heightExpr,
        0,
        pal.base,
        22,
        pal.mid,
        60,
        pal.tall,
        140,
        pal.spire,
      ],
      'fill-extrusion-height': [
        'interpolate',
        ['linear'],
        ['zoom'],
        13,
        0,
        14.2,
        heightExpr,
      ],
      'fill-extrusion-base': [
        'interpolate',
        ['linear'],
        ['zoom'],
        13,
        0,
        14.2,
        ['max', ['coalesce', ['get', 'min_height'], 0], 0],
      ],
      'fill-extrusion-vertical-gradient': true,
      'fill-extrusion-opacity': [
        'interpolate',
        ['linear'],
        ['zoom'],
        BUILDINGS_FADE.from,
        0,
        BUILDINGS_FADE.to,
        opacity,
      ],
    },
  }
}

/** Finds the first basemap `symbol` layer so 3D buildings render under street names. */
export function findFirstSymbolLayerId(map: maplibregl.Map): string | undefined {
  const layers = map.getStyle?.()?.layers
  if (!Array.isArray(layers)) return undefined
  for (const layer of layers) {
    if (layer.type === 'symbol' && !layer.id.startsWith('meteoml-')) {
      return layer.id
    }
  }
  return undefined
}

/** Hides CARTO's fake 2.5D translated `building-top` layer while real 3D is active. */
export function setCartoFakeBuildingsVisible(map: maplibregl.Map, visible: boolean): void {
  if (!map.getLayer?.(CARTO_FAKE_BUILDINGS_LAYER)) return
  try {
    map.setLayoutProperty(
      CARTO_FAKE_BUILDINGS_LAYER,
      'visibility',
      visible ? 'visible' : 'none',
    )
  } catch {
    /* Style may be mid-swap. */
  }
}

/** Applies MapLibre v5 directional architectural light and subtle horizon sky fog. */
export function applyAtmosphereTheme(
  map: maplibregl.Map,
  isDark: boolean,
  solarAzimuthDeg = 210,
): void {
  try {
    if (typeof map.setLight === 'function') {
      map.setLight(
        isDark
          ? { anchor: 'map', color: '#9ab7d9', intensity: 0.48, position: [1.35, 225, 36] }
          : {
              anchor: 'map',
              color: '#fff8ef',
              intensity: 0.38,
              position: [1.35, solarAzimuthDeg, 42],
            },
      )
    }
    if (typeof map.setSky === 'function') {
      map.setSky(
        isDark
          ? {
              'sky-color': '#0b0d11',
              'sky-horizon-blend': 0.5,
              'horizon-color': '#151a24',
              'horizon-fog-blend': 0.65,
              'fog-color': '#13161c',
              'fog-ground-blend': 0.45,
            }
          : {
              'sky-color': '#dfe7f0',
              'sky-horizon-blend': 0.55,
              'horizon-color': '#f3f5f7',
              'horizon-fog-blend': 0.7,
              'fog-color': '#e8ecf1',
              'fog-ground-blend': 0.45,
            },
      )
    }
  } catch {
    /* Non-critical visual enhancement; ignore on stripped test stubs. */
  }
}

export interface SymbolLayerColors {
  color: string
  halo: string
  building?: string
  isDark?: boolean
}

const CUSTOM_OR_MULTI_RENDERERS = new Set<MapLayerSpec['renderer']>([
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
])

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
  if (CUSTOM_OR_MULTI_RENDERERS.has(spec.renderer)) return null
  const visibility = pref.visible ? 'visible' : 'none'
  const source = overlaySourceId(spec.id)
  const id = overlayLayerId(spec.id)

  if (spec.renderer === 'buildings') {
    return cartoBuildingsFallbackSpec(pref.visible, pref.opacity, symbolColors.isDark ?? false)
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
        'icon-size': ['interpolate', ['linear'], ['zoom'], 7, 0.3, 10, 0.5],
        'icon-rotate': ['coalesce', ['get', 'heading'], 0],
        'icon-rotation-alignment': 'map',
        'icon-allow-overlap': true,
        'icon-ignore-placement': true,
      },
      paint: {
        'icon-color': symbolColors.color,
        'icon-halo-color': symbolColors.halo,
        'icon-halo-width': 1.2,
        'icon-opacity': aircraftOpacityExpression(pref.opacity),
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

/** Astronomical solar night hemisphere fill veil. */
export function terminatorNightLayerSpec(
  visible: boolean,
  opacity: number,
  isDark: boolean,
): FillLayerSpecification {
  return {
    id: TERMINATOR_NIGHT_LAYER,
    type: 'fill',
    source: TERMINATOR_NIGHT_SOURCE,
    layout: { visibility: visible ? 'visible' : 'none' },
    paint: {
      'fill-color': isDark ? '#050814' : '#0f1d36',
      'fill-opacity': opacity,
    },
  }
}

/** Subtle golden twilight hairline tracing the solar terminator boundary. */
export function terminatorTwilightLayerSpec(
  visible: boolean,
  opacity: number,
  isDark: boolean,
): LineLayerSpecification {
  return {
    id: TERMINATOR_TWILIGHT_LAYER,
    type: 'line',
    source: TERMINATOR_TWILIGHT_SOURCE,
    layout: {
      visibility: visible ? 'visible' : 'none',
      'line-cap': 'round',
      'line-join': 'round',
    },
    paint: {
      'line-color': isDark ? '#f0a92b' : '#b87414',
      'line-width': 1.5,
      'line-opacity': Math.min(1, opacity * 1.4),
      'line-dasharray': [4, 2],
    },
  }
}

export function isobarLineLayerSpec(
  visible: boolean,
  opacity: number,
  color: string,
): LineLayerSpecification {
  return {
    id: ISOBARS_LAYER,
    type: 'line',
    source: ISOBARS_SOURCE,
    layout: {
      visibility: visible ? 'visible' : 'none',
      'line-cap': 'round',
      'line-join': 'round',
    },
    paint: {
      'line-color': color,
      'line-width': ['case', ['boolean', ['get', 'major'], false], 1.45, 0.85],
      'line-opacity': [
        'case',
        ['boolean', ['get', 'major'], false],
        opacity,
        opacity * 0.65,
      ],
    },
  }
}

export function isobarLabelLayerSpec(
  visible: boolean,
  opacity: number,
  color: string,
  halo: string,
): SymbolLayerSpecification {
  return {
    id: ISOBARS_LABELS_LAYER,
    type: 'symbol',
    source: ISOBARS_SOURCE,
    filter: ['==', ['get', 'major'], true],
    layout: {
      visibility: visible ? 'visible' : 'none',
      'symbol-placement': 'line',
      'symbol-spacing': 260,
      'text-field': ['get', 'label'],
      'text-font': ['Open Sans Regular'],
      'text-size': 11,
      'text-max-angle': 30,
    },
    paint: {
      'text-color': color,
      'text-halo-color': halo,
      'text-halo-width': 1.5,
      'text-opacity': opacity,
    },
  }
}

export function isobarCentersLayerSpec(
  visible: boolean,
  opacity: number,
  color: string,
  halo: string,
): SymbolLayerSpecification {
  return {
    id: ISOBARS_CENTERS_LAYER,
    type: 'symbol',
    source: ISOBARS_CENTERS_SOURCE,
    layout: {
      visibility: visible ? 'visible' : 'none',
      'text-field': ['get', 'label'],
      'text-font': ['Open Sans Regular'],
      'text-size': 13,
      'text-line-height': 1.1,
      'text-allow-overlap': false,
    },
    paint: {
      'text-color': color,
      'text-halo-color': halo,
      'text-halo-width': 2,
      'text-opacity': opacity,
    },
  }
}

export function isothermLineLayerSpec(
  visible: boolean,
  opacity: number,
  color: string,
): LineLayerSpecification {
  return {
    id: ISOTHERMS_LAYER,
    type: 'line',
    source: ISOTHERMS_SOURCE,
    layout: {
      visibility: visible ? 'visible' : 'none',
      'line-cap': 'round',
      'line-join': 'round',
    },
    paint: {
      'line-color': color,
      'line-width': ['case', ['boolean', ['get', 'major'], false], 1.1, 0.65],
      'line-opacity': Math.min(1, opacity * 0.9),
      'line-dasharray': [3, 2],
    },
  }
}

export function aircraftTrailsLayerSpec(
  visible: boolean,
  opacity: number,
  color: string,
): LineLayerSpecification {
  return {
    id: AIRCRAFT_TRAILS_LAYER,
    type: 'line',
    source: AIRCRAFT_TRAILS_SOURCE,
    layout: {
      visibility: visible ? 'visible' : 'none',
      'line-cap': 'round',
    },
    paint: {
      'line-color': color,
      'line-width': 1.1,
      'line-opacity': [
        'interpolate',
        ['linear'],
        ['zoom'],
        7,
        opacity * 0.25,
        9.5,
        opacity * 0.55,
      ],
    },
  }
}

export function stationUncertaintyLayerSpec(
  stationsSourceId: string,
  visible: boolean,
  opacity: number,
  modelColor: string,
): CircleLayerSpecification {
  return {
    id: STATION_UNCERTAINTY_LAYER,
    type: 'circle',
    source: stationsSourceId,
    filter: [
      'all',
      ['!', ['has', 'point_count']],
      ['>', ['coalesce', ['get', 'interval_width'], 0], 0],
    ],
    layout: { visibility: visible ? 'visible' : 'none' },
    paint: {
      'circle-color': modelColor,
      'circle-opacity': opacity * 0.14,
      'circle-stroke-color': modelColor,
      'circle-stroke-width': 1.5,
      'circle-stroke-opacity': Math.min(1, opacity * 0.92),
      'circle-radius': [
        'interpolate',
        ['linear'],
        ['coalesce', ['get', 'interval_width'], 2],
        1,
        17,
        3,
        22,
        6,
        29,
        10,
        36,
      ],
      'circle-translate': [0, -18],
      'circle-opacity-transition': { duration: 180, delay: 0 },
      'circle-stroke-opacity-transition': { duration: 180, delay: 0 },
    },
  }
}

export function spainLiveCirclesLayerSpec(
  visible: boolean,
  opacity: number,
  tempColorExpr: unknown,
  borderColor: string,
): CircleLayerSpecification {
  return {
    id: SPAIN_LIVE_CIRCLES_LAYER,
    type: 'circle',
    source: SPAIN_LIVE_SOURCE,
    filter: ['!=', ['get', 'is_primary'], true],
    layout: { visibility: visible ? 'visible' : 'none' },
    paint: {
      'circle-color': tempColorExpr as never,
      'circle-opacity': opacity,
      'circle-stroke-color': borderColor,
      'circle-stroke-width': 1.25,
      'circle-stroke-opacity': Math.min(1, opacity),
      'circle-radius': [
        'interpolate',
        ['linear'],
        ['zoom'],
        4,
        3.5,
        6,
        5,
        8.5,
        6.5,
        12,
        8,
      ],
    },
  }
}

export function spainLiveLabelsLayerSpec(
  visible: boolean,
  opacity: number,
  textColor: string,
  haloColor: string,
): SymbolLayerSpecification {
  return {
    id: SPAIN_LIVE_LABELS_LAYER,
    type: 'symbol',
    source: SPAIN_LIVE_SOURCE,
    minzoom: 5.2,
    filter: [
      'all',
      ['!=', ['get', 'is_primary'], true],
      ['!=', ['get', 'temp_label'], ''],
    ],
    layout: {
      visibility: visible ? 'visible' : 'none',
      'text-field': [
        'step',
        ['zoom'],
        ['get', 'temp_label'],
        7.6,
        ['concat', ['get', 'name'], ' · ', ['get', 'temp_label']],
      ],
      'text-font': ['Open Sans Regular'],
      'text-size': ['interpolate', ['linear'], ['zoom'], 5.2, 10, 8, 11, 11, 12],
      'text-offset': [0, 1.15],
      'text-anchor': 'top',
      'text-allow-overlap': false,
      'text-padding': 4,
    },
    paint: {
      'text-color': textColor,
      'text-halo-color': haloColor,
      'text-halo-width': 1.4,
      'text-opacity': opacity,
    },
  }
}

export function orderedLayerPrefs(
  prefs: readonly LayerPref[],
  catalog: readonly MapLayerSpec[],
): Array<{ spec: MapLayerSpec; pref: LayerPref }> {
  const byId = new Map(
    catalog.filter((layer) => layer.userToggle).map((layer) => [layer.id, layer]),
  )
  const ordered: Array<{ spec: MapLayerSpec; pref: LayerPref }> = []
  for (const pref of prefs) {
    const spec = byId.get(pref.id)
    if (spec) ordered.push({ spec, pref })
  }
  return ordered
}

function sourceIdOf(event: unknown): string | null {
  if (!event || typeof event !== 'object' || !('sourceId' in event)) return null
  const sourceId = event.sourceId
  return typeof sourceId === 'string' ? sourceId : null
}

function matchCatalogueSource(
  sourceId: string,
  catalog: readonly MapLayerSpec[],
): string | null {
  const exact = catalog.find((layer) => overlaySourceId(layer.id) === sourceId)?.id
  if (exact) return exact
  if (sourceId === SPAIN_LIVE_SOURCE) {
    return catalog.find((layer) => layer.id === 'spain-live')?.id ?? null
  }
  if (sourceId.startsWith(`${overlaySourceId('radar')}-`)) {
    return catalog.find((layer) => layer.id === 'radar')?.id ?? null
  }
  return null
}

export function failingLayerId(
  event: unknown,
  catalog: readonly MapLayerSpec[],
): string | null {
  const sourceId = sourceIdOf(event)
  if (!sourceId) return null
  return matchCatalogueSource(sourceId, catalog)
}

export function loadedLayerId(
  event: unknown,
  catalog: readonly MapLayerSpec[],
): string | null {
  if (!event || typeof event !== 'object' || !('isSourceLoaded' in event)) return null
  if (event.isSourceLoaded !== true) return null
  const sourceId = sourceIdOf(event)
  if (!sourceId) return null
  return matchCatalogueSource(sourceId, catalog)
}
