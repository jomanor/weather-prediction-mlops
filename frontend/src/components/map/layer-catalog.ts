import {
  BAROMETRIC_DOMAIN,
  HUMIDITY_DOMAIN,
  ML_DELTA_DOMAIN,
  ML_RAIN_DOMAIN,
  barometricHexStops,
  humidityHexStops,
  mlDeltaHexStops,
  mlRainHexStops,
  type RampName,
} from '@/lib/ramps'

/**
 * Single source of truth for all 16 real-data map overlays plus the fixed
 * station layer.
 *
 * Every entry declares its category, icon key, optional `exclusiveGroup`
 * (`'surface'` guarantees at most one continuous scalar surface fill is active
 * at a time so the map stays legible, while atmosphere/synoptic/3D layers stack
 * freely), zoom range, default visibility/opacity, and attribution.
 *
 * Array order is bottom -> top in MapLibre's render stack; UI lists reverse it
 * so the topmost layer appears first.
 */

export type LayerKind = 'raster' | 'vector'

export type LayerCategory = 'atmosphere' | 'surface' | 'synoptic' | 'mlops' | 'context'

export type LayerIconKey =
  | 'wind'
  | 'cloud-rain'
  | 'cloud'
  | 'building'
  | 'thermometer'
  | 'flame'
  | 'droplets'
  | 'gauge'
  | 'activity'
  | 'umbrella'
  | 'radar'
  | 'sun-moon'
  | 'waves'
  | 'mountain'
  | 'map'
  | 'plane'
  | 'globe'
  | 'pin'

export type LayerRenderer =
  | 'raster'
  | 'hillshade'
  | 'stations'
  | 'spain-live'
  | 'aircraft'
  | 'wind'
  | 'clouds'
  | 'weather-fx'
  | 'buildings'
  | 'thermal'
  | 'apparent'
  | 'humidity'
  | 'barometric'
  | 'isobars'
  | 'terminator'
  | 'ml-skill'
  | 'ml-rain'

export interface LayerSourceSpec {
  type: 'raster' | 'raster-dem' | 'geojson' | 'basemap'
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
  format: 'temperature' | 'wind' | 'ml-delta' | 'percent' | 'barometric'
  colors?: readonly string[]
}

export interface MapLayerSpec {
  id: string
  label: string
  /** Concise label for compact scale chips and 2-col studio cards. */
  shortLabel?: string
  category?: LayerCategory
  icon?: LayerIconKey
  /** Layers sharing an exclusive group auto-swap when toggled ON. */
  exclusiveGroup?: 'surface'
  kind: LayerKind
  renderer: LayerRenderer
  source: LayerSourceSpec
  minzoom: number
  maxzoom: number
  defaultVisible: boolean
  defaultOpacity: number
  fade?: { from: number; to: number }
  userToggle: boolean
  legend?: readonly LayerLegendSpec[]
  description?: string
  note?: string
  vectorBasemapOnly?: boolean
}

/** Shared domain for the interpolated wind field and Micro-Scale Bar. */
export const MAP_WIND_DOMAIN: readonly [number, number] = [0, 20]

/**
 * Aliases accepted by global Command Palette `meteoml:layer-toggle` events and
 * legacy stored ids so cross-surface commands always resolve cleanly.
 */
const LAYER_ID_ALIASES: Readonly<Record<string, string>> = {
  'buildings-3d': 'buildings',
  relief: 'hillshade',
  topo: 'topo-relief',
  'rain-prob': 'ml-rain',
  gusts: 'apparent',
  'red-espana': 'spain-live',
  '120-ciudades': 'spain-live',
}

export function resolveLayerId(id: string): string {
  return LAYER_ID_ALIASES[id] ?? id
}

export const LAYER_CATALOG: readonly MapLayerSpec[] = [
  {
    id: 'hillshade',
    label: 'Relieve DEM',
    shortLabel: 'Relieve',
    category: 'context',
    icon: 'mountain',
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
    description: 'Sombreado DEM del terreno.',
  },
  {
    id: 'topo-relief',
    label: 'Topográfico',
    shortLabel: 'Topográfico',
    category: 'context',
    icon: 'map',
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
    maxzoom: 19,
    defaultVisible: false,
    defaultOpacity: 0.75,
    userToggle: true,
    description: 'Mapa topográfico con curvas de nivel.',
  },
  {
    id: 'thermal',
    label: 'Campo térmico',
    shortLabel: 'Térmico',
    category: 'surface',
    icon: 'thermometer',
    exclusiveGroup: 'surface',
    kind: 'raster',
    renderer: 'thermal',
    source: { type: 'geojson', attribution: 'Estaciones: API MeteoML' },
    minzoom: 0,
    maxzoom: 22,
    defaultVisible: false,
    defaultOpacity: 0.38,
    userToggle: true,
    description: 'Temperatura e isotermas cada 2 °C.',
    note: 'Interpolación Barnes sobre estaciones.',
    legend: [
      {
        ramp: 'temp',
        title: 'Campo térmico',
        hint: 'Isotermas cada 2 °C.',
        format: 'temperature',
      },
    ],
  },
  {
    id: 'apparent',
    label: 'Sensación térmica',
    shortLabel: 'Sensación',
    category: 'surface',
    icon: 'flame',
    exclusiveGroup: 'surface',
    kind: 'raster',
    renderer: 'apparent',
    source: { type: 'geojson', attribution: 'Estaciones: API MeteoML' },
    minzoom: 0,
    maxzoom: 22,
    defaultVisible: false,
    defaultOpacity: 0.4,
    userToggle: true,
    description: 'Temperatura aparente (viento y humedad).',
    note: 'Sensación térmica por estación.',
    legend: [
      {
        ramp: 'temp',
        title: 'Sensación térmica',
        hint: 'Temperatura aparente por estación.',
        format: 'temperature',
      },
    ],
  },
  {
    id: 'humidity',
    label: 'Humedad y rocío',
    shortLabel: 'Humedad',
    category: 'surface',
    icon: 'droplets',
    exclusiveGroup: 'surface',
    kind: 'raster',
    renderer: 'humidity',
    source: { type: 'geojson', attribution: 'Estaciones: API MeteoML' },
    minzoom: 0,
    maxzoom: 22,
    defaultVisible: false,
    defaultOpacity: 0.42,
    userToggle: true,
    description: 'Humedad relativa (0-100 %) y punto de rocío.',
    note: 'Punto de rocío Magnus-Tetens.',
    legend: [
      {
        ramp: 'rain',
        title: 'Humedad relativa',
        hint: 'Humedad relativa (0-100 %).',
        domain: HUMIDITY_DOMAIN,
        format: 'percent',
        colors: humidityHexStops(false),
      },
    ],
  },
  {
    id: 'barometric',
    label: 'Tendencia 3 h (ΔP)',
    shortLabel: 'Tendencia ΔP',
    category: 'surface',
    icon: 'gauge',
    exclusiveGroup: 'surface',
    kind: 'raster',
    renderer: 'barometric',
    source: { type: 'geojson', attribution: 'Estaciones: API MeteoML' },
    minzoom: 0,
    maxzoom: 22,
    defaultVisible: false,
    defaultOpacity: 0.48,
    userToggle: true,
    description: 'Variación de presión en 3 h.',
    note: 'Terracota: baja; azul: sube.',
    legend: [
      {
        ramp: 'temp',
        title: 'Tendencia barométrica (3 h)',
        hint: 'Cambio de presión en 3 h (hPa).',
        domain: BAROMETRIC_DOMAIN,
        format: 'barometric',
        colors: barometricHexStops(false),
      },
    ],
  },
  {
    id: 'ml-skill',
    label: 'Diagnóstico ML',
    shortLabel: 'Campo ML',
    category: 'mlops',
    icon: 'activity',
    exclusiveGroup: 'surface',
    kind: 'raster',
    renderer: 'ml-skill',
    source: { type: 'geojson', attribution: 'Predicciones: API MeteoML' },
    minzoom: 0,
    maxzoom: 22,
    defaultVisible: false,
    defaultOpacity: 0.65,
    userToggle: true,
    description: 'Residuo ML (ΔT) e IC 80 %.',
    note: 'Azul: frío; terracota: cálido; anillos: IC 80 %.',
    legend: [
      {
        ramp: 'temp',
        title: 'Residuo de predicción (ΔT)',
        hint: 'Centro 0 °C. Modo MAE: verde mejora AEMET.',
        domain: ML_DELTA_DOMAIN,
        format: 'ml-delta',
        colors: mlDeltaHexStops(false),
      },
    ],
  },
  {
    id: 'ml-rain',
    label: 'Prob. lluvia ML',
    shortLabel: 'Lluvia ML',
    category: 'mlops',
    icon: 'umbrella',
    exclusiveGroup: 'surface',
    kind: 'raster',
    renderer: 'ml-rain',
    source: { type: 'geojson', attribution: 'Predicciones: API MeteoML' },
    minzoom: 0,
    maxzoom: 22,
    defaultVisible: false,
    defaultOpacity: 0.55,
    userToggle: true,
    description: 'Probabilidad de lluvia ML (0-100 %).',
    note: 'Horizonte +1 h a +24 h.',
    legend: [
      {
        ramp: 'rain',
        title: 'Probabilidad de lluvia ML',
        hint: 'Probabilidad de precipitación por horizonte.',
        domain: ML_RAIN_DOMAIN,
        format: 'percent',
        colors: mlRainHexStops(false),
      },
    ],
  },
  {
    id: 'radar',
    label: 'Radar precipitaciones',
    shortLabel: 'Radar precipitaciones',
    category: 'atmosphere',
    icon: 'radar',
    kind: 'raster',
    renderer: 'raster',
    source: {
      type: 'raster',
      tiles: ['{radar}'],
      tileSize: 256,
      maxzoom: 7,
      attribution: 'Radar precipitaciones: RainViewer',
    },
    minzoom: 0,
    maxzoom: 10.5,
    defaultVisible: false,
    defaultOpacity: 0.7,
    fade: { from: 7, to: 10.5 },
    userToggle: true,
    description: 'Precipitación observada (RainViewer).',
    note: 'Zoom 0 a 7; se atenúa al acercar.',
  },
  {
    id: 'terminator',
    label: 'Día / Noche solar',
    shortLabel: 'Día / Noche',
    category: 'synoptic',
    icon: 'sun-moon',
    kind: 'vector',
    renderer: 'terminator',
    source: { type: 'geojson', attribution: 'Cálculo solar NOAA' },
    minzoom: 0,
    maxzoom: 22,
    defaultVisible: false,
    defaultOpacity: 0.32,
    userToggle: true,
    description: 'Zona nocturna y línea solar UTC.',
    note: 'Posición solar UTC.',
  },
  {
    id: 'isobars',
    label: 'Isobaras (hPa)',
    shortLabel: 'Isobaras',
    category: 'synoptic',
    icon: 'waves',
    kind: 'vector',
    renderer: 'isobars',
    source: { type: 'geojson', attribution: 'Estaciones: API MeteoML' },
    minzoom: 0,
    maxzoom: 22,
    defaultVisible: false,
    defaultOpacity: 0.78,
    userToggle: true,
    description: 'Isobaras cada 2 hPa y centros A/B.',
    note: 'Presión a nivel del mar interpolada.',
  },
  {
    id: 'buildings',
    label: 'Edificios 3D',
    shortLabel: 'Edificios 3D',
    category: 'context',
    icon: 'building',
    kind: 'vector',
    renderer: 'buildings',
    source: { type: 'basemap', attribution: 'Edificios: OpenFreeMap · CARTO' },
    minzoom: 13,
    maxzoom: 22,
    defaultVisible: false,
    defaultOpacity: 0.78,
    userToggle: true,
    description: 'Edificios 3D desde zoom 13.',
    note: 'Activos desde zoom 13.',
  },
  {
    id: 'wind',
    label: 'Viento vivo 3D',
    shortLabel: 'Viento 3D',
    category: 'atmosphere',
    icon: 'wind',
    kind: 'vector',
    renderer: 'wind',
    source: { type: 'geojson', attribution: 'Estaciones: API MeteoML' },
    minzoom: 0,
    maxzoom: 22,
    defaultVisible: true,
    defaultOpacity: 0.65,
    userToggle: true,
    description: 'Viento interpolado con desvío urbano.',
    note: 'Interpolación IDW con desvío en edificios.',
    legend: [
      {
        ramp: 'wind',
        title: 'Viento vivo',
        hint: 'Velocidad interpolada por estación.',
        domain: MAP_WIND_DOMAIN,
        format: 'wind',
      },
    ],
  },
  {
    id: 'clouds',
    label: 'Nubes volumétricas',
    shortLabel: 'Nubes',
    category: 'atmosphere',
    icon: 'cloud',
    kind: 'raster',
    renderer: 'clouds',
    source: { type: 'geojson', attribution: 'Estaciones: API MeteoML' },
    minzoom: 0,
    maxzoom: 22,
    defaultVisible: false,
    defaultOpacity: 0.72,
    userToggle: true,
    description: 'Cobertura nubosa en deriva con el viento.',
    note: 'Cobertura nubosa por estación.',
  },
  {
    id: 'weather-fx',
    label: 'Clima en vivo',
    shortLabel: 'Clima vivo',
    category: 'atmosphere',
    icon: 'cloud-rain',
    kind: 'raster',
    renderer: 'weather-fx',
    source: { type: 'geojson', attribution: 'Estaciones: API MeteoML' },
    minzoom: 0,
    maxzoom: 22,
    defaultVisible: false,
    defaultOpacity: 0.8,
    userToggle: true,
    description: 'Lluvia, niebla, nieve, sol y tormenta.',
    note: 'Modos de prueba en Escena.',
  },
  {
    id: 'aircraft',
    label: 'Tráfico aéreo',
    shortLabel: 'Vuelos',
    category: 'context',
    icon: 'plane',
    kind: 'vector',
    renderer: 'aircraft',
    source: { type: 'geojson', attribution: 'OpenSky Network' },
    minzoom: 0,
    maxzoom: 22,
    defaultVisible: false,
    defaultOpacity: 1,
    userToggle: true,
    description: 'Vuelos ADS-B con estelas de 30 s.',
    note: 'Vista menor de 10°; refresco cada 60 s.',
  },
  {
    id: 'spain-live',
    label: 'Red España (120 ciudades)',
    shortLabel: '120 ciudades',
    category: 'context',
    icon: 'globe',
    kind: 'vector',
    renderer: 'spain-live',
    source: { type: 'geojson', attribution: 'Red España: Open-Meteo' },
    minzoom: 0,
    maxzoom: 22,
    defaultVisible: true,
    defaultOpacity: 0.92,
    userToggle: true,
    description: '120 ciudades en vivo (provincias e islas).',
    note: 'Alimenta campos de viento, temperatura y clima.',
  },
  {
    id: 'stations',
    label: 'Estaciones',
    shortLabel: 'Estaciones',
    category: 'context',
    icon: 'pin',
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
        hint: 'Color según temperatura observada.',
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
  const canonical = resolveLayerId(id)
  return catalog.find((layer) => layer.id === canonical)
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
 * Sets visibility for `id` while enforcing `exclusiveGroup`: turning ON one
 * quantitative `surface` layer cleanly turns OFF any other active surface fill
 * without touching its stored opacity or stack order.
 */
export function applyExclusiveVisibility(
  prefs: readonly LayerPref[],
  rawId: string,
  visible: boolean,
  catalog: readonly MapLayerSpec[] = LAYER_CATALOG,
): LayerPref[] {
  const id = resolveLayerId(rawId)
  const spec = layerById(id, catalog)
  const group = visible && spec?.exclusiveGroup ? spec.exclusiveGroup : null
  const groupMembers = group
    ? new Set(catalog.filter((entry) => entry.exclusiveGroup === group).map((entry) => entry.id))
    : null

  return prefs.map((pref) => {
    if (pref.id === id) return { ...pref, visible }
    if (groupMembers && groupMembers.has(pref.id) && pref.visible) {
      return { ...pref, visible: false }
    }
    return pref
  })
}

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
    const rawId = candidate.id
    if (typeof rawId !== 'string') continue
    const id = resolveLayerId(rawId)
    if (!byId.has(id) || known.has(id)) continue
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

export function moveLayerPref(
  prefs: readonly LayerPref[],
  id: string,
  direction: 'up' | 'down',
): LayerPref[] {
  const index = prefs.findIndex((pref) => pref.id === id)
  if (index < 0) return [...prefs]
  const target = direction === 'up' ? index + 1 : index - 1
  if (target < 0 || target >= prefs.length) return [...prefs]
  const next = [...prefs]
  ;[next[index], next[target]] = [next[target], next[index]]
  return next
}

export function moveVisibleLayerPref(
  prefs: readonly LayerPref[],
  id: string,
  direction: 'up' | 'down',
): LayerPref[] {
  const index = prefs.findIndex((pref) => pref.id === id)
  if (index < 0) return [...prefs]
  const step = direction === 'up' ? 1 : -1
  let target = index + step
  while (target >= 0 && target < prefs.length && !prefs[target].visible) {
    target += step
  }
  if (target < 0 || target >= prefs.length) return [...prefs]
  const next = [...prefs]
  const [moving] = next.splice(index, 1)
  next.splice(target, 0, moving)
  return next
}
