import type { RampName } from '@/lib/ramps'

/**
 * UI-11: the map's layers, declared once.
 *
 * The control renders whatever is in this catalogue (`userToggle`), and the map
 * engine builds sources/layers from the same entries, so adding an overlay is
 * one object here — no new JSX, no second source spec. Each entry carries its
 * own kind, source tiles, attribution, zoom range, default visibility/opacity
 * and optional legend/notice, which is also what the inline error handler keys
 * off (source id → layer id).
 *
 * The array is ordered bottom → top in MapLibre's stack; the control reverses
 * it so the user sees the topmost layer first.
 */

export type LayerKind = 'raster' | 'vector'
export type LayerRenderer =
  | 'raster'
  | 'hillshade'
  | 'stations'
  | 'aircraft'
  | 'wind'
  | 'buildings'

export interface LayerSourceSpec {
  /* `basemap` is a layer drawn from the active vector basemap's own source
     (`protomaps`); there is no source of our own to add or attribute. */
  type: 'raster' | 'raster-dem' | 'geojson' | 'basemap'
  /**
   * Tile templates. `{radar}` is filled with the live RainViewer frame; a
   * layer whose template is unresolved is not added yet (the index may still
   * be loading), rather than added with a broken URL.
   */
  tiles?: readonly string[]
  tileSize?: number
  maxzoom?: number
  encoding?: 'terrarium'
  attribution: string
}

export interface LayerLegendSpec {
  ramp: RampName
  title: string
  hint: string
  domain?: readonly [number, number]
  format: 'temperature' | 'wind'
}

export interface MapLayerSpec {
  id: string
  label: string
  kind: LayerKind
  renderer: LayerRenderer
  source: LayerSourceSpec
  /** Layer visibility range; `maxzoom` is also where a `fade` ends. */
  minzoom: number
  maxzoom: number
  defaultVisible: boolean
  /** 0–1. Hillshade maps it onto `hillshade-exaggeration`. */
  defaultOpacity: number
  /** Raster opacity ramp: full at `from`, zero at `to`. */
  fade?: { from: number; to: number }
  /** Gets visibility/opacity/order controls. The station layer never does. */
  userToggle: boolean
  legend?: readonly LayerLegendSpec[]
  /** One plain sentence, shown in the catalogue while the layer is available. */
  description?: string
  /** Non-blocking sentence shown under the row while the layer is on. */
  note?: string
  /** Buildings only exist in the CARTO vector basemaps, not the raster topo one. */
  vectorBasemapOnly?: boolean
}

/**
 * The interpolated wind field encodes the range the network actually reports.
 * The shared 0–60 km/h token domain put every observation (1.8–12.2 km/h on
 * the live API) in its first step, so all streamlets came out the same flat
 * grey. The field colour and its legend share this domain, so they cannot drift.
 */
export const MAP_WIND_DOMAIN: readonly [number, number] = [0, 20]

export const LAYER_CATALOG: readonly MapLayerSpec[] = [
  {
    id: 'hillshade',
    label: 'Relieve',
    kind: 'raster',
    renderer: 'hillshade',
    source: {
      type: 'raster-dem',
      tiles: ['https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png'],
      tileSize: 256,
      maxzoom: 15,
      encoding: 'terrarium',
      attribution: 'Relieve: AWS Terrain Tiles',
    },
    minzoom: 0,
    maxzoom: 18,
    defaultVisible: false,
    defaultOpacity: 0.35,
    userToggle: true,
    description: 'Sombreado del terreno para leer el relieve.',
  },
  {
    /* The extra layer UI-11 asked for: a real, keyless raster added through the
       catalogue alone. It is independent of the basemap choice. */
    id: 'topo-relief',
    label: 'Relieve topográfico',
    kind: 'raster',
    renderer: 'raster',
    source: {
      type: 'raster',
      tiles: ['https://tile.opentopomap.org/{z}/{x}/{y}.png'],
      tileSize: 256,
      maxzoom: 17,
      attribution: '© OpenStreetMap · SRTM · © OpenTopoMap',
    },
    minzoom: 0,
    /* MapLibre hides a layer at zoom >= its maxzoom, so the layer outlives the
       source ceiling: OpenTopoMap serves z17 tiles, which must still show at
       z17 instead of the overlay disappearing exactly there. */
    maxzoom: 19,
    defaultVisible: false,
    defaultOpacity: 0.75,
    userToggle: true,
    description: 'Mapa topográfico raster, independiente del basemap.',
  },
  {
    id: 'radar',
    label: 'Radar de lluvia',
    kind: 'raster',
    renderer: 'raster',
    source: {
      type: 'raster',
      tiles: ['{radar}'],
      tileSize: 256,
      maxzoom: 7,
      attribution: 'Radar: RainViewer',
    },
    minzoom: 0,
    maxzoom: 10.5,
    defaultVisible: false,
    defaultOpacity: 0.7,
    fade: { from: 7, to: 10.5 },
    userToggle: true,
    description: 'Precipitación observada en el último intervalo del radar.',
    note: 'El radar llega al zoom 7 y se amplía por encima.',
  },
  {
    /* Optional urban scale from the basemap's own vector tiles. Off by default,
       only from zoom 14 and only on a vector basemap (see `vectorBasemapOnly`). */
    id: 'buildings',
    label: 'Edificios 3D',
    kind: 'vector',
    renderer: 'buildings',
    source: { type: 'basemap', attribution: 'Edificios: CARTO' },
    minzoom: 14,
    maxzoom: 22,
    defaultVisible: false,
    defaultOpacity: 0.65,
    userToggle: true,
    vectorBasemapOnly: true,
    description: 'Volúmenes de edificios a partir del zoom 14.',
    note: 'Aparecen a partir del zoom 14.',
  },
  {
    /* The wind is an interpolation of the visible observations, drawn by
       `WindFieldCanvas` as a Canvas2D overlay (not a MapLibre layer). It lives
       in the catalogue so visibility/opacity/order and the legend are the
       same contract as every other layer. */
    id: 'wind',
    label: 'Viento interpolado',
    kind: 'vector',
    renderer: 'wind',
    source: { type: 'geojson', attribution: 'Estaciones: API MeteoML' },
    minzoom: 0,
    maxzoom: 22,
    defaultVisible: true,
    /* 35 % washed out to nothing on the light basemap; 60 % is the value the
       v3 ramp was tuned against. */
    defaultOpacity: 0.6,
    userToggle: true,
    description: 'Campo estimado a partir de las observaciones visibles.',
    /* The field is drawn from 14 observations, not from a model: say so where
       the layer is switched on, not only in a tooltip. */
    note: 'Interpolación IDW de observaciones; no es un campo de modelo ni un pronóstico.',
    legend: [
      {
        ramp: 'wind',
        title: 'Viento interpolado',
        hint: 'Estimación a partir de observaciones de estaciones; no mide el viento en cada punto.',
        domain: MAP_WIND_DOMAIN,
        format: 'wind',
      },
    ],
  },
  {
    /* PLAT-07: the aircraft overlay is a catalogue layer like any other — its
       tick, opacity and z-order are the catalogue's, and its inline failure
       state is the one every layer already has. Off by default so OpenSky's
       anonymous credits are only spent when a user asks for it. */
    id: 'aircraft',
    label: 'Tráfico aéreo',
    kind: 'vector',
    renderer: 'aircraft',
    source: { type: 'geojson', attribution: 'OpenSky Network' },
    minzoom: 0,
    maxzoom: 22,
    defaultVisible: false,
    defaultOpacity: 1,
    userToggle: true,
    description: 'Posiciones ADS-B cerca del mapa, con datos de OpenSky.',
    note: 'Solo con el mapa a menos de 10° de ancho; se actualiza cada 60 s.',
  },
  {
    id: 'stations',
    label: 'Estaciones',
    kind: 'vector',
    renderer: 'stations',
    source: { type: 'geojson', attribution: 'Estaciones: API MeteoML' },
    minzoom: 0,
    maxzoom: 22,
    defaultVisible: true,
    defaultOpacity: 1,
    userToggle: false,
    legend: [
      {
        ramp: 'temp',
        title: 'Temperatura',
        hint: 'El color y el icono codifican la temperatura observada.',
        format: 'temperature',
      },
    ],
  },
]

/** Version in the key *and* the payload: a future format change starts fresh. */
export const LAYER_PREFS_VERSION = 1
export const LAYER_STORAGE_KEY = `meteoml.layers.v${LAYER_PREFS_VERSION}`

export interface LayerPref {
  id: string
  visible: boolean
  opacity: number
}

export const togglableLayers = (catalog: readonly MapLayerSpec[] = LAYER_CATALOG) =>
  catalog.filter((layer) => layer.userToggle)

export function layerById(
  id: string,
  catalog: readonly MapLayerSpec[] = LAYER_CATALOG,
): MapLayerSpec | undefined {
  return catalog.find((layer) => layer.id === id)
}

export function defaultLayerPrefs(
  catalog: readonly MapLayerSpec[] = LAYER_CATALOG,
): LayerPref[] {
  return togglableLayers(catalog).map((layer) => ({
    id: layer.id,
    visible: layer.defaultVisible,
    opacity: layer.defaultOpacity,
  }))
}

function clampOpacity(value: number): number {
  return Math.min(1, Math.max(0, value))
}

/**
 * Parse the stored layer set. Anything unusable (bad JSON, another version,
 * unknown ids) is dropped; layers this build added keep their catalogue
 * defaults and are appended, so a new catalogue entry can never leave a user
 * with a control row that has no z-index.
 */
export function parseStoredLayers(
  raw: string | null,
  catalog: readonly MapLayerSpec[] = LAYER_CATALOG,
): LayerPref[] | null {
  if (!raw) return null
  let parsed: unknown
  try {
    parsed = JSON.parse(raw)
  } catch {
    return null
  }
  if (!parsed || typeof parsed !== 'object') return null
  const record = parsed as Record<string, unknown>
  if (record.version !== LAYER_PREFS_VERSION || !Array.isArray(record.layers)) return null

  const byId = new Map(togglableLayers(catalog).map((layer) => [layer.id, layer]))
  const known = new Map<string, LayerPref>()
  for (const entry of record.layers) {
    if (!entry || typeof entry !== 'object') continue
    const candidate = entry as Record<string, unknown>
    const id = candidate.id
    if (typeof id !== 'string' || !byId.has(id) || known.has(id)) continue
    const spec = byId.get(id)!
    const opacity =
      typeof candidate.opacity === 'number' && Number.isFinite(candidate.opacity)
        ? clampOpacity(candidate.opacity)
        : spec.defaultOpacity
    known.set(id, {
      id,
      visible: typeof candidate.visible === 'boolean' ? candidate.visible : spec.defaultVisible,
      opacity,
    })
  }
  if (!known.size) return null

  const ordered = [...known.values()]
  for (const spec of byId.values()) {
    if (!known.has(spec.id)) {
      ordered.push({ id: spec.id, visible: spec.defaultVisible, opacity: spec.defaultOpacity })
    }
  }
  return ordered
}

export function serializeLayers(prefs: readonly LayerPref[]): string {
  return JSON.stringify({
    version: LAYER_PREFS_VERSION,
    layers: prefs.map(({ id, visible, opacity }) => ({
      id,
      visible,
      opacity: clampOpacity(opacity),
    })),
  })
}

/**
 * Move one overlay so it sits immediately above `beforeId` in the control's
 * top→bottom view. `beforeId === null` puts it below every visible overlay.
 *
 * The array stays bottom→top, so "above the target row" is the target's index
 * plus one. Hidden entries are never reordered among themselves; only the
 * dragged entry changes slots, which is invisible until the layer is shown
 * again.
 */
export function reorderLayerPref(
  prefs: readonly LayerPref[],
  id: string,
  beforeId: string | null,
): LayerPref[] {
  const moving = prefs.find((pref) => pref.id === id)
  if (!moving) return [...prefs]
  const rest = prefs.filter((pref) => pref.id !== id)
  let index: number
  if (beforeId === null) {
    const lowestVisible = rest.find((pref) => pref.visible)
    index = lowestVisible ? rest.indexOf(lowestVisible) : 0
  } else {
    const target = rest.findIndex((pref) => pref.id === beforeId)
    if (target < 0) return [...prefs]
    index = target + 1
  }
  const next = [...rest]
  next.splice(index, 0, moving)
  return next
}

/** Move one step in MapLibre's stack: `up` is higher z (later in the array). */
export function moveLayerPref(prefs: readonly LayerPref[], id: string, direction: 'up' | 'down'): LayerPref[] {
  const index = prefs.findIndex((pref) => pref.id === id)
  if (index < 0) return [...prefs]
  const target = direction === 'up' ? index + 1 : index - 1
  if (target < 0 || target >= prefs.length) return [...prefs]
  const next = [...prefs]
  ;[next[index], next[target]] = [next[target], next[index]]
  return next
}
