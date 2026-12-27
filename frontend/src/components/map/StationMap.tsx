import { Box, Globe, X } from 'lucide-react'
import maplibregl from 'maplibre-gl'
import type {
  FilterSpecification,
  GeoJSONSource,
  MapMouseEvent,
  PropertyValueSpecification,
  StyleSpecification,
} from 'maplibre-gl'
import {
  memo,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from 'react'

import type { StationCollection } from '@/api/schemas'
import { usePreferences } from '@/app/preferences'
import { MAP_PAINT, readCssVar } from '@/lib/chart-theme'
import { cn } from '@/lib/cn'
import {
  clamp,
  compassPoint,
  formatError,
  formatInteger,
  formatPercent,
  formatPrecipitation,
  formatPressure,
  formatRelative,
  formatSigned,
  formatTemperature,
  formatWind,
  isNum,
  temperatureUnit,
} from '@/lib/format'
import {
  BAROMETRIC_DOMAIN,
  HUMIDITY_DOMAIN,
  ML_DELTA_DOMAIN,
  ML_RAIN_DOMAIN,
  ML_SKILL_DOMAIN,
  RAMP_DOMAINS,
  barometricHexStops,
  hexStopsToRgb,
  humidityHexStops,
  mlDeltaHexStops,
  mlRainHexStops,
  mlSkillHexStops,
  rampBreaks,
  rampHex,
  rampRgbStops,
  type RampName,
  type RgbTuple,
} from '@/lib/ramps'
import { SPRING_PRESETS, animateSpring, type SpringAnimation } from '@/lib/spring'
import { describeWeather } from '@/lib/weather'

import {
  useAircraft,
  viewportBbox,
  type AircraftProperties,
} from './aircraft'
import { extrapolateAircraftSnapshot } from './aircraft-extrapolator'
import { AtmosphericProbe, type AtmosphericProbeHandle } from './AtmosphericProbe'
import { CLOUDS_GL_LAYER_ID, CloudsGlLayer } from './clouds-gl-layer'
import { buildContours, findSynopticExtrema } from './contour-engine'
import { LAYER_CATALOG } from './layer-catalog'
import {
  AIRCRAFT_TRAILS_LAYER,
  AIRCRAFT_TRAILS_SOURCE,
  ISOBARS_CENTERS_LAYER,
  ISOBARS_CENTERS_SOURCE,
  ISOBARS_LABELS_LAYER,
  ISOBARS_LAYER,
  ISOBARS_SOURCE,
  ISOTHERMS_LAYER,
  ISOTHERMS_SOURCE,
  OFM_BUILDINGS_SOURCE,
  OFM_PLANET_TILEJSON,
  SPAIN_LIVE_CIRCLES_LAYER,
  SPAIN_LIVE_LABELS_LAYER,
  SPAIN_LIVE_SOURCE,
  STATION_UNCERTAINTY_LAYER,
  SURFACE_GL_LAYER_ID,
  TERMINATOR_NIGHT_LAYER,
  TERMINATOR_NIGHT_SOURCE,
  TERMINATOR_TWILIGHT_LAYER,
  TERMINATOR_TWILIGHT_SOURCE,
  aircraftOpacityExpression,
  aircraftTrailsLayerSpec,
  applyAtmosphereTheme,
  cartoBuildingsFallbackSpec,
  failingLayerId,
  findFirstSymbolLayerId,
  geojsonSourceSpec,
  isobarCentersLayerSpec,
  isobarLabelLayerSpec,
  isobarLineLayerSpec,
  isothermLineLayerSpec,
  layerSpecFor,
  loadedLayerId,
  ofmBuildingsLayerSpec,
  opacityExpression,
  orderedLayerPrefs,
  overlayLayerId,
  overlaySourceId,
  setCartoFakeBuildingsVisible,
  sourceSpecFor,
  spainLiveCirclesLayerSpec,
  spainLiveLabelsLayerSpec,
  stationUncertaintyLayerSpec,
  terminatorNightLayerSpec,
  terminatorTwilightLayerSpec,
} from './layer-engine'
import {
  motionEnabled,
  type City3DPreset,
  type SceneBasemapId,
} from './MapLayersControl'
import { MapAnimationPacer } from './map-animation-pacer'
import { MapScaleBar, type MapScaleBarHandle } from './MapScaleBar'
import { MapStudioDock } from './MapStudioDock'
import {
  useMapMlData,
  type MlHorizon,
  type MlMapMode,
} from './ml-data'
import { MlHorizonControls } from './MlHorizonControls'
import { MobileMapLayers } from './MobileMapLayers'
import { useRadar } from './radar'
import { RadarCrossfadeEngine } from './radar-engine'
import { RadarControls } from './RadarControls'
import { ScalarGlLayer } from './scalar-gl-layer'
import {
  buildScalarField,
  sampleDirectIdwInto,
  sampleScalarInto,
  type ScalarField,
  type ScalarStation,
} from './spatial-field'
import {
  mergeSpainLiveSamples,
  toSpainLiveDisplayGeoJSON,
  useSpainLive,
  type SpainLiveProperties,
} from './spain-live'
import { stationSourceSpec, toStationGeoJSON } from './station-geojson'
import { StationPopup } from './StationPopup'
import { buildTerminatorGeoJSON } from './terminator'
import {
  clearUrbanWindGrid,
  createUrbanWindGrid,
  populateUrbanWindGrid,
  type UrbanBuildingFeatureLike,
  type UrbanWindGrid,
} from './urban-wind-grid'
import { useLayerPrefs } from './use-layer-prefs'
import {
  WEATHER_PREVIEW_OPTIONS,
  buildWeatherField,
  dewPointC,
  type WeatherPreviewMode,
} from './weather-field'
import { WEATHER_FX_GL_LAYER_ID, WeatherFxGlLayer } from './weather-gl-layer'
import { WEATHER_IMAGE_PREFIX, ensureMapIcons } from './weather-icons'
import { buildWindField, sampleWindInto, type WindField } from './wind-field'
import { WIND_GL_LAYER_ID, WindGlLayer } from './wind-gl-layer'

import 'maplibre-gl/dist/maplibre-gl.css'

/* Keyless providers only: CARTO vector basemaps + OpenTopoMap raster relief. */
const CARTO_STYLES: Record<'positron' | 'dark' | 'voyager', string> = {
  positron: 'https://basemaps.cartocdn.com/gl/positron-gl-style/style.json',
  dark: 'https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json',
  voyager: 'https://basemaps.cartocdn.com/gl/voyager-gl-style/style.json',
}

const TOPO_STYLE: StyleSpecification = {
  version: 8,
  glyphs: 'https://fonts.openmaptiles.org/{fontstack}/{range}.pbf',
  sources: {
    opentopomap: {
      type: 'raster',
      tiles: ['https://tile.opentopomap.org/{z}/{x}/{y}.png'],
      tileSize: 256,
      maxzoom: 17,
      attribution: '© OpenStreetMap · SRTM · © OpenTopoMap',
    },
  },
  layers: [{ id: 'opentopomap', type: 'raster', source: 'opentopomap' }],
}

export function basemapStyle(basemap: SceneBasemapId): string | StyleSpecification {
  return basemap === 'topo' ? TOPO_STYLE : CARTO_STYLES[basemap]
}

const IBERIA_VIEW = { center: [-3.9, 39.9] as [number, number], zoom: 5.1 }
const CANARIAS_VIEW = { center: [-15.7, 28.3] as [number, number], zoom: 6.9 }

const TAP_TOLERANCE_PX = 22
const HOVER_TOLERANCE_PX = 14
const HOVER_PICK_THROTTLE_MS = 33
const AIRCRAFT_STEP_MS = 33
const URBAN_CAPTURE_DEBOUNCE_MS = 350
const HUD_SAFE_TOP_PX = 58
const REANCHOR_MAX_MS = 200

const DARK_WIND_RGB_STOPS: readonly RgbTuple[] = hexStopsToRgb([
  '#8b9bb4',
  '#a4b6ca',
  '#bfd0df',
  '#dce8f2',
])

const DARK_MAP_SURFACE = {
  panel: '#13161c',
  lineStrong: '#4d5869',
  text: '#e9ecf0',
  textMuted: '#9da7b4',
} as const

const MAP_LOCALE: Record<string, string> = {
  'CooperativeGesturesHandler.MobileHelpText': 'Usa dos dedos para mover el mapa',
  'NavigationControl.ZoomIn': 'Acercar',
  'NavigationControl.ZoomOut': 'Alejar',
  'NavigationControl.ResetBearing': 'Restablecer orientación al norte',
}

function usesPhoneChrome(): boolean {
  return (
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(max-width: 767px)').matches
  )
}

function usesDesktopViewport(): boolean {
  return (
    typeof window === 'undefined' ||
    typeof window.matchMedia !== 'function' ||
    window.matchMedia('(min-width: 768px)').matches
  )
}

function usesCooperativeGestures(): boolean {
  return (
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(pointer: coarse)').matches
  )
}

function isLowCoreDevice(): boolean {
  return typeof navigator !== 'undefined' && (navigator.hardwareConcurrency || 4) <= 4
}

const STATIONS_SOURCE = 'meteoml-stations'
const AIRCRAFT_SOURCE = overlaySourceId('aircraft')
const AIRCRAFT_LAYER = overlayLayerId('aircraft')
const BUILDINGS_LAYER_ID = overlayLayerId('buildings')
const STATION_HALO_LAYER = 'meteoml-stations-halo'
const STATION_SELECTED_LAYER = 'meteoml-stations-selected'
const STATION_POINTS_LAYER = 'meteoml-stations-points'
const CLUSTERS_LAYER = 'meteoml-stations-clusters'
const CLUSTER_COUNT_LAYER = 'meteoml-stations-cluster-count'
const UNCLUSTERED_FILTER: FilterSpecification = ['!', ['has', 'point_count']]

const SURFACE_IDS = new Set([
  'thermal',
  'apparent',
  'humidity',
  'barometric',
  'ml-skill',
  'ml-rain',
])

function motionDuration(ms: number, motion: string): number {
  return motion === 'full' ? ms : 0
}

function rampStepExpression(
  name: RampName,
  property: string,
  domain: readonly [number, number] = RAMP_DOMAINS[name],
): PropertyValueSpecification<string> {
  const values: Array<string | number> = [rampHex(name, 0)]
  rampBreaks(name, domain).forEach((threshold, index) => {
    values.push(threshold, rampHex(name, index + 1))
  })
  return [
    'step',
    ['get', property],
    ...values,
  ] as unknown as PropertyValueSpecification<string>
}

function readCurrentTranslate(el: HTMLElement): { x: number; y: number } {
  const match = el.style.transform.match(/translate3d\(\s*(-?[\d.]+)px,\s*(-?[\d.]+)px/)
  if (match) return { x: Number(match[1]) || 0, y: Number(match[2]) || 0 }
  return { x: 12, y: 12 }
}

interface StationMapProps {
  collection: StationCollection | null
  selectedCity: string | null
  onSelect: (city: string) => void
  className?: string
}

interface AircraftTipState {
  coords: [number, number]
  properties: AircraftProperties
}

interface SpainLiveCardState {
  coords: [number, number]
  properties: SpainLiveProperties
}

const EMPTY_LINES = { type: 'FeatureCollection' as const, features: [] }
const EMPTY_POINTS = { type: 'FeatureCollection' as const, features: [] }

export const StationMap = memo(function StationMap({
  collection,
  selectedCity,
  onSelect,
  className,
}: StationMapProps) {
  const containerRef = useRef<HTMLDivElement>(null)
  const workspaceRef = useRef<HTMLDivElement>(null)
  const mapRef = useRef<maplibregl.Map | null>(null)
  const styleReadyRef = useRef(false)
  const [styleReadyVersion, setStyleReadyVersion] = useState(0)
  const scaleControlRef = useRef<maplibregl.ScaleControl | null>(null)
  const resizeFrameRef = useRef<number | null>(null)
  const [mapInstance, setMapInstance] = useState<maplibregl.Map | null>(null)
  const [isDesktopViewport, setIsDesktopViewport] = useState(usesDesktopViewport)

  useEffect(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return
    const media = window.matchMedia('(min-width: 768px)')
    const onChange = (event: MediaQueryListEvent) => setIsDesktopViewport(event.matches)
    media.addEventListener?.('change', onChange)
    return () => media.removeEventListener?.('change', onChange)
  }, [])

  const { isDark, palette, basemap, setBasemap, units, effectiveMotion } = usePreferences()
  const effectiveMotionRef = useRef(effectiveMotion)
  const unitsRef = useRef(units)
  const layerPrefs = useLayerPrefs()

  /* Global basemap preference now includes Voyager, synced with /ajustes. */
  const activeSceneBasemap: SceneBasemapId = basemap
  /* Effective map dark mode combines app theme with explicit Oscuro basemap. */
  const effectiveDark = isDark || activeSceneBasemap === 'dark'
  const handleSceneBasemapChange = useCallback(
    (next: SceneBasemapId) => {
      setBasemap(next)
    },
    [setBasemap],
  )

  /* 3D scene, urban wind deflection & weather preview controls. */
  const [is3D, setIs3D] = useState(false)
  const [autoTilt, setAutoTilt] = useState(true)
  const [urbanDeflection, setUrbanDeflection] = useState(true)
  const [weatherPreview, setWeatherPreview] = useState<WeatherPreviewMode>('live')
  const [ofmBuildingsFailed, setOfmBuildingsFailed] = useState(false)
  const [studioDockedOpen, setStudioDockedOpen] = useState(false)
  const [terminatorTick, setTerminatorTick] = useState(0)

  const prefOf = (id: string) => layerPrefs.layers.find((pref) => pref.id === id)
  const radarPref = prefOf('radar')
  const windPref = prefOf('wind')
  const cloudsPref = prefOf('clouds')
  const weatherFxPref = prefOf('weather-fx')
  const buildingsPref = prefOf('buildings')
  const thermalPref = prefOf('thermal')
  const apparentPref = prefOf('apparent')
  const humidityPref = prefOf('humidity')
  const barometricPref = prefOf('barometric')
  const isobarsPref = prefOf('isobars')
  const terminatorPref = prefOf('terminator')
  const mlPref = prefOf('ml-skill')
  const mlRainPref = prefOf('ml-rain')
  const aircraftPref = prefOf('aircraft')
  const spainLivePref = prefOf('spain-live')

  const radarVisible = radarPref?.visible === true
  const radarOpacity = radarPref?.opacity ?? 0.7
  const windVisible = windPref?.visible ?? true
  const windOpacity = windPref?.opacity ?? 0.65
  const cloudsVisible = cloudsPref?.visible === true
  const cloudsOpacity = cloudsPref?.opacity ?? 0.72
  const weatherFxVisible = weatherFxPref?.visible === true
  const weatherFxOpacity = weatherFxPref?.opacity ?? 0.8
  const buildingsVisible = buildingsPref?.visible === true
  const thermalVisible = thermalPref?.visible === true
  const apparentVisible = apparentPref?.visible === true
  const humidityVisible = humidityPref?.visible === true
  const barometricVisible = barometricPref?.visible === true
  const isobarsVisible = isobarsPref?.visible === true
  const terminatorVisible = terminatorPref?.visible === true
  const mlSkillVisible = mlPref?.visible === true
  const mlRainVisible = mlRainPref?.visible === true
  const aircraftVisible = aircraftPref?.visible === true
  const spainLiveVisible = spainLivePref?.visible ?? true

  const activeSurfacePref = useMemo(
    () => layerPrefs.layers.find((pref) => pref.visible && SURFACE_IDS.has(pref.id)) ?? null,
    [layerPrefs.layers],
  )
  const activeSurfaceId = activeSurfacePref?.id ?? null
  const activeSurfaceOpacity = activeSurfacePref?.opacity ?? 0.45

  const radar = useRadar(radarVisible, undefined, effectiveMotion)
  const radarEngineRef = useRef<RadarCrossfadeEngine>(new RadarCrossfadeEngine())

  /* MLOps spatial diagnostic state (+1h..+24h horizon + Residual / MAE mode). */
  const [mlHorizon, setMlHorizon] = useState<MlHorizon>(1)
  const [mlMode, setMlMode] = useState<MlMapMode>('residual')
  const [activeCity, setActiveCity] = useState<string | null>(null)
  const [popupDetached, setPopupDetached] = useState(false)
  const [layerErrors, setLayerErrors] = useState<Record<string, string>>({})
  const layerErrorsRef = useRef(layerErrors)
  layerErrorsRef.current = layerErrors

  const mlData = useMapMlData({
    collection,
    horizon: mlHorizon,
    fetchPredictions: mlSkillVisible || mlRainVisible || activeCity !== null,
    fetchBenchmark: (mlSkillVisible && mlMode === 'mae') || activeCity !== null,
    fetchPressure: isobarsVisible,
    fetchCloudCover: cloudsVisible || weatherFxVisible,
    fetchBarometric: barometricVisible,
  })

  /* Enriched GeoJSON combining /map/stations with pressure, cloud cover, ΔP_3h, ML predictions & MAE. */
  const geoJson = useMemo(
    () => toStationGeoJSON(collection, mlData.enrichment),
    [collection, mlData.enrichment],
  )

  /* Zero-storage 120-city real-time Spain mesh (feeds both national pills and Barnes fields!). */
  const spainLive = useSpainLive(spainLiveVisible)
  const primaryCityNames = useMemo(
    () => new Set(geoJson.features.map((feature) => feature.properties.city)),
    [geoJson],
  )
  const spainLiveGeoJson = useMemo(
    () => toSpainLiveDisplayGeoJSON(spainLiveVisible ? spainLive.data : null, primaryCityNames, units),
    [spainLiveVisible, spainLive.data, primaryCityNames, units],
  )
  const mergedSamples = useMemo(
    () => mergeSpainLiveSamples(geoJson, spainLiveVisible ? spainLive.data : null),
    [geoJson, spainLiveVisible, spainLive.data],
  )

  /* Spatial meteorological & MLOps scalar fields (lazy-built ONLY when enabled!). */
  const windField = useMemo<WindField>(
    () => (windVisible ? buildWindField(mergedSamples.wind) : buildWindField([])),
    [mergedSamples.wind, windVisible],
  )

  const tempField = useMemo<ScalarField>(
    () => (thermalVisible ? buildScalarField(mergedSamples.temperature) : buildScalarField([])),
    [mergedSamples.temperature, thermalVisible],
  )

  const apparentField = useMemo<ScalarField>(
    () => (apparentVisible ? buildScalarField(mergedSamples.apparent) : buildScalarField([])),
    [mergedSamples.apparent, apparentVisible],
  )

  const humidityField = useMemo<ScalarField>(
    () => (humidityVisible ? buildScalarField(mergedSamples.humidity) : buildScalarField([])),
    [mergedSamples.humidity, humidityVisible],
  )

  const barometricField = useMemo<ScalarField>(() => {
    if (!barometricVisible) return buildScalarField([])
    const points: ScalarStation[] = []
    for (const feature of geoJson.features) {
      const dp = feature.properties.pressure_delta_3h
      if (dp === null) continue
      const [lon, lat] = feature.geometry.coordinates
      points.push({ lat, lon, value: dp })
    }
    return buildScalarField(points)
  }, [geoJson, barometricVisible])

  const pressureField = useMemo<ScalarField>(
    () => (isobarsVisible ? buildScalarField(mergedSamples.pressure) : buildScalarField([])),
    [mergedSamples.pressure, isobarsVisible],
  )

  const mlField = useMemo<ScalarField>(() => {
    if (!mlSkillVisible) return buildScalarField([])
    const points: ScalarStation[] = []
    for (const feature of geoJson.features) {
      const val =
        mlMode === 'mae'
          ? feature.properties.mae_delta
          : feature.properties.prediction_delta
      if (val === null) continue
      const [lon, lat] = feature.geometry.coordinates
      points.push({ lat, lon, value: val })
    }
    return buildScalarField(points)
  }, [geoJson, mlMode, mlSkillVisible])

  const mlRainField = useMemo<ScalarField>(() => {
    if (!mlRainVisible) return buildScalarField([])
    const points: ScalarStation[] = []
    for (const feature of geoJson.features) {
      const prob = feature.properties.predicted_rain
      if (prob === null) continue
      const [lon, lat] = feature.geometry.coordinates
      points.push({ lat, lon, value: clamp(prob * 100, 0, 100) })
    }
    return buildScalarField(points)
  }, [geoJson, mlRainVisible])

  /* Atmospheric weather field powering CloudsGlLayer + WeatherFxGlLayer (120-city resolution!). */
  const weatherField = useMemo(() => {
    if (!cloudsVisible && !weatherFxVisible) return buildWeatherField([], weatherPreview)
    return buildWeatherField(mergedSamples.weather, weatherPreview)
  }, [mergedSamples.weather, cloudsVisible, weatherFxVisible, weatherPreview])

  /* Real-time NOAA astronomical solar terminator (refreshes every 60 s while visible). */
  useEffect(() => {
    if (!terminatorVisible) return
    const timer = window.setInterval(() => setTerminatorTick((v) => v + 1), 60_000)
    return () => window.clearInterval(timer)
  }, [terminatorVisible])

  const terminatorData = useMemo(
    () => buildTerminatorGeoJSON(new Date()),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [terminatorTick],
  )

  const isobarContours = useMemo(
    () =>
      isobarsVisible && pressureField.stationCount >= 2
        ? buildContours(pressureField, { step: 2, majorEvery: 2 })
        : EMPTY_LINES,
    [isobarsVisible, pressureField],
  )
  const isobarCenters = useMemo(
    () =>
      isobarsVisible && pressureField.stationCount >= 3
        ? findSynopticExtrema(pressureField)
        : EMPTY_POINTS,
    [isobarsVisible, pressureField],
  )
  const isothermContours = useMemo(
    () =>
      thermalVisible && tempField.stationCount >= 2
        ? buildContours(tempField, { step: 2, majorEvery: 2 })
        : EMPTY_LINES,
    [thermalVisible, tempField],
  )

  /* Native WebGL custom layer instances (single reusable ScalarGlLayer + coordinated pacer). */
  const pacerRef = useRef<MapAnimationPacer>(new MapAnimationPacer())
  const windLayerRef = useRef<WindGlLayer | null>(null)
  if (!windLayerRef.current) {
    windLayerRef.current = new WindGlLayer({
      id: WIND_GL_LAYER_ID,
      particleCount: usesCooperativeGestures() || isLowCoreDevice() ? 320 : 550,
      visible: windVisible,
      opacity: windOpacity,
      isDark: effectiveDark,
      animated: effectiveMotion === 'full',
    })
  }
  const cloudsLayerRef = useRef<CloudsGlLayer | null>(null)
  if (!cloudsLayerRef.current) {
    cloudsLayerRef.current = new CloudsGlLayer({
      id: CLOUDS_GL_LAYER_ID,
      visible: cloudsVisible,
      opacity: cloudsOpacity,
      isDark: effectiveDark,
      animated: effectiveMotion === 'full',
    })
  }
  const weatherFxLayerRef = useRef<WeatherFxGlLayer | null>(null)
  if (!weatherFxLayerRef.current) {
    weatherFxLayerRef.current = new WeatherFxGlLayer({
      id: WEATHER_FX_GL_LAYER_ID,
      visible: weatherFxVisible,
      opacity: weatherFxOpacity,
      isDark: effectiveDark,
      animated: effectiveMotion === 'full',
    })
  }
  const surfaceLayerRef = useRef<ScalarGlLayer | null>(null)
  if (!surfaceLayerRef.current) {
    surfaceLayerRef.current = new ScalarGlLayer({
      id: SURFACE_GL_LAYER_ID,
      domain: RAMP_DOMAINS.temp,
      stops: rampRgbStops('temp'),
      visible: activeSurfaceId !== null,
      opacity: activeSurfaceOpacity,
      diverging: false,
      neutralDeadband: 0.08,
      transitionMs: 220,
    })
  }

  /* Preallocated 96x96 urban building wind-deflection grid (zero per-capture GC). */
  const urbanGridRef = useRef<UrbanWindGrid>(createUrbanWindGrid())
  const urbanCaptureTimerRef = useRef<number | null>(null)
  const urbanIdleHandleRef = useRef<number | null>(null)
  const lastUrbanCaptureRef = useRef<{
    lng: number
    lat: number
    zoom: number
  } | null>(null)
  const ofmBuildingsFailedRef = useRef(ofmBuildingsFailed)
  ofmBuildingsFailedRef.current = ofmBuildingsFailed

  const scheduleResize = useCallback(() => {
    if (mapRef.current === null) return
    if (resizeFrameRef.current !== null) return
    resizeFrameRef.current = requestAnimationFrame(() => {
      resizeFrameRef.current = null
      mapRef.current?.resize()
    })
  }, [])

  /* OpenSky aircraft feed + 60fps dead-reckoning kinematics & 30s wakes. */
  const getBounds = useCallback(() => mapRef.current?.getBounds() ?? null, [])
  const [aircraftRefresh, setAircraftRefresh] = useState(0)
  const aircraft = useAircraft(aircraftVisible, getBounds, undefined, undefined, aircraftRefresh)
  const aircraftCount = aircraft.data?.aircraft.length ?? 0

  const zoomToAircraft = useCallback(() => {
    const map = mapRef.current
    if (!map) return
    const width = map.getContainer().clientWidth || 800
    const targetSpan = 6
    const fitted = Math.log2((360 * width) / (512 * targetSpan))
    const zoom = Math.max(map.getZoom(), Math.min(10, fitted))
    map.easeTo({ zoom, duration: motionDuration(480, effectiveMotion) })
  }, [effectiveMotion])

  const aircraftSnapshot = useMemo(
    () => extrapolateAircraftSnapshot(aircraft.data, Date.now(), effectiveMotion === 'full'),
    [aircraft.data, effectiveMotion],
  )
  const aircraftSnapshotRef = useRef(aircraftSnapshot)
  aircraftSnapshotRef.current = aircraftSnapshot

  const [aircraftTip, setAircraftTip] = useState<AircraftTipState | null>(null)
  const aircraftTipRef = useRef<HTMLDivElement>(null)
  const aircraftTipStateRef = useRef<AircraftTipState | null>(null)
  aircraftTipStateRef.current = aircraftTip

  const [activeLiveCity, setActiveLiveCity] = useState<SpainLiveCardState | null>(null)
  const liveCardRef = useRef<HTMLDivElement>(null)
  const liveCardStateRef = useRef<SpainLiveCardState | null>(null)
  liveCardStateRef.current = activeLiveCity

  /* Ref-driven StationPopup, AtmosphericProbe & MapScaleBar (0 re-renders per frame). */
  const popupRef = useRef<HTMLDivElement>(null)
  const popupSizeRef = useRef({ width: 288, height: 260 })
  const popupSpringXRef = useRef<SpringAnimation | null>(null)
  const popupSpringYRef = useRef<SpringAnimation | null>(null)
  const probeRef = useRef<AtmosphericProbeHandle>(null)
  const scaleBarRef = useRef<MapScaleBarHandle>(null)
  const hoveredCityRef = useRef<string | null>(null)
  const prevZoomRef = useRef<number>(IBERIA_VIEW.zoom)
  const userPitchOverrideRef = useRef(false)

  const activeFeature = useMemo(
    () =>
      activeCity
        ? (geoJson.features.find((feature) => feature.properties.city === activeCity) ?? null)
        : null,
    [activeCity, geoJson],
  )

  const [viewDrifted, setViewDrifted] = useState(false)

  /* Live refs read inside callbacks bound once at map creation. */
  const selectedCityRef = useRef(selectedCity)
  const geoJsonRef = useRef(geoJson)
  const spainLiveGeoJsonRef = useRef(spainLiveGeoJson)
  const mergedSamplesRef = useRef(mergedSamples)
  const sceneBasemapRef = useRef<SceneBasemapId>(activeSceneBasemap)
  const isobarsDataRef = useRef({ lines: isobarContours, centers: isobarCenters })
  const isothermsDataRef = useRef(isothermContours)
  const terminatorDataRef = useRef(terminatorData)
  const windFieldRef = useRef(windField)
  const tempFieldRef = useRef(tempField)
  const apparentFieldRef = useRef(apparentField)
  const humidityFieldRef = useRef(humidityField)
  const barometricFieldRef = useRef(barometricField)
  const pressureFieldRef = useRef(pressureField)
  const mlFieldRef = useRef(mlField)
  const mlRainFieldRef = useRef(mlRainField)
  const mlSkillVisibleRef = useRef(mlSkillVisible)
  const humidityVisibleRef = useRef(humidityVisible)
  const barometricVisibleRef = useRef(barometricVisible)
  const mlRainVisibleRef = useRef(mlRainVisible)
  const mlModeRef = useRef(mlMode)
  const buildingsVisibleRef = useRef(buildingsVisible)
  const windVisibleRef = useRef(windVisible)
  const autoTiltRef = useRef(autoTilt)
  const urbanDeflectionRef = useRef(urbanDeflection)
  const popupDetachedRef = useRef(popupDetached)

  selectedCityRef.current = selectedCity
  geoJsonRef.current = geoJson
  spainLiveGeoJsonRef.current = spainLiveGeoJson
  mergedSamplesRef.current = mergedSamples
  effectiveMotionRef.current = effectiveMotion
  unitsRef.current = units
  sceneBasemapRef.current = activeSceneBasemap
  isobarsDataRef.current = { lines: isobarContours, centers: isobarCenters }
  isothermsDataRef.current = isothermContours
  terminatorDataRef.current = terminatorData
  windFieldRef.current = windField
  tempFieldRef.current = tempField
  apparentFieldRef.current = apparentField
  humidityFieldRef.current = humidityField
  barometricFieldRef.current = barometricField
  pressureFieldRef.current = pressureField
  mlFieldRef.current = mlField
  mlRainFieldRef.current = mlRainField
  mlSkillVisibleRef.current = mlSkillVisible
  humidityVisibleRef.current = humidityVisible
  barometricVisibleRef.current = barometricVisible
  mlRainVisibleRef.current = mlRainVisible
  mlModeRef.current = mlMode
  buildingsVisibleRef.current = buildingsVisible
  windVisibleRef.current = windVisible
  autoTiltRef.current = autoTilt
  urbanDeflectionRef.current = urbanDeflection
  popupDetachedRef.current = popupDetached

  useEffect(() => {
    if (!aircraftVisible) setAircraftTip(null)
  }, [aircraftVisible])

  useEffect(() => {
    if (!spainLiveVisible) setActiveLiveCity(null)
  }, [spainLiveVisible])

  const captureUrbanBuildings = useCallback(() => {
    const map = mapRef.current
    const grid = urbanGridRef.current
    if (
      !map ||
      !buildingsVisibleRef.current ||
      !windVisibleRef.current ||
      !urbanDeflectionRef.current
    ) {
      lastUrbanCaptureRef.current = null
      clearUrbanWindGrid(grid)
      windLayerRef.current?.setUrbanGrid(null)
      return
    }
    if (map.isMoving?.()) return
    const zoom = map.getZoom?.() ?? 5.1
    if (zoom < 13.2 || !map.getLayer(BUILDINGS_LAYER_ID)) {
      lastUrbanCaptureRef.current = null
      clearUrbanWindGrid(grid)
      windLayerRef.current?.setUrbanGrid(null)
      return
    }
    const boundsObj = map.getBounds?.()
    if (!boundsObj) return
    const bounds = {
      west: boundsObj.getWest(),
      south: boundsObj.getSouth(),
      east: boundsObj.getEast(),
      north: boundsObj.getNorth(),
    }
    const centerLng = 0.5 * (bounds.west + bounds.east)
    const centerLat = 0.5 * (bounds.south + bounds.north)
    const spanLng = Math.max(1e-5, bounds.east - bounds.west)
    const spanLat = Math.max(1e-5, bounds.north - bounds.south)
    const prev = lastUrbanCaptureRef.current
    if (
      prev &&
      Math.abs(centerLng - prev.lng) < spanLng * 0.15 &&
      Math.abs(centerLat - prev.lat) < spanLat * 0.15 &&
      Math.abs(zoom - prev.zoom) < 0.25
    ) {
      return
    }

    try {
      const cont = map.getContainer?.()
      const cw = cont?.clientWidth || 800
      const ch = cont?.clientHeight || 600
      const queryBox: [[number, number], [number, number]] = [
        [cw * 0.15, ch * 0.15],
        [cw * 0.85, ch * 0.85],
      ]
      const features = map.queryRenderedFeatures(queryBox as never, {
        layers: [BUILDINGS_LAYER_ID],
      }) as unknown as UrbanBuildingFeatureLike[]
      if (populateUrbanWindGrid(grid, features, bounds)) {
        lastUrbanCaptureRef.current = { lng: centerLng, lat: centerLat, zoom }
        windLayerRef.current?.setUrbanGrid(grid)
      } else {
        lastUrbanCaptureRef.current = null
        windLayerRef.current?.setUrbanGrid(null)
      }
    } catch {
      lastUrbanCaptureRef.current = null
      windLayerRef.current?.setUrbanGrid(null)
    }
  }, [])

  const scheduleUrbanCapture = useCallback(() => {
    if (urbanCaptureTimerRef.current !== null) {
      window.clearTimeout(urbanCaptureTimerRef.current)
    }
    if (
      urbanIdleHandleRef.current !== null &&
      typeof cancelIdleCallback === 'function'
    ) {
      cancelIdleCallback(urbanIdleHandleRef.current)
      urbanIdleHandleRef.current = null
    }
    urbanCaptureTimerRef.current = window.setTimeout(() => {
      urbanCaptureTimerRef.current = null
      if (typeof requestIdleCallback === 'function') {
        urbanIdleHandleRef.current = requestIdleCallback(
          () => {
            urbanIdleHandleRef.current = null
            captureUrbanBuildings()
          },
          { timeout: 400 },
        )
      } else {
        captureUrbanBuildings()
      }
    }, URBAN_CAPTURE_DEBOUNCE_MS)
  }, [captureUrbanBuildings])

  const positionAircraftTip = useCallback(() => {
    const map = mapRef.current
    const tipEl = aircraftTipRef.current
    const container = containerRef.current
    const tip = aircraftTipStateRef.current
    if (!map || !tipEl || !container || !tip) return
    const projected = map.project(tip.coords)
    const width = tipEl.offsetWidth || 104
    const height = tipEl.offsetHeight || 48
    const boxW = container.clientWidth || 800
    const boxH = container.clientHeight || 600
    const left = clamp(projected.x + 12, 8, Math.max(8, boxW - width - 8))
    const top = clamp(projected.y + 12, 8, Math.max(8, boxH - height - 8))
    tipEl.style.transform = `translate3d(${Math.round(left)}px, ${Math.round(top)}px, 0)`
  }, [])

  useLayoutEffect(() => {
    if (aircraftTip) positionAircraftTip()
  }, [aircraftTip, positionAircraftTip])

  const positionLiveCard = useCallback(() => {
    const map = mapRef.current
    const cardEl = liveCardRef.current
    const container = containerRef.current
    const live = liveCardStateRef.current
    if (!map || !cardEl || !container || !live) return
    const projected = map.project(live.coords)
    const width = cardEl.offsetWidth || 256
    const height = cardEl.offsetHeight || 196
    const boxW = container.clientWidth || 800
    const boxH = container.clientHeight || 600
    const left = clamp(projected.x - width / 2, 10, Math.max(10, boxW - width - 10))
    const maxTop = Math.max(HUD_SAFE_TOP_PX, boxH - height - 10)
    let top = projected.y - height - 16
    if (top < HUD_SAFE_TOP_PX) top = projected.y + 14
    top = clamp(top, HUD_SAFE_TOP_PX, maxTop)
    cardEl.style.transform = `translate3d(${Math.round(left)}px, ${Math.round(top)}px, 0)`
  }, [])

  useLayoutEffect(() => {
    if (activeLiveCity) positionLiveCard()
  }, [activeLiveCity, units, positionLiveCard])

  useEffect(() => {
    if (!activeLiveCity) return
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape' || event.defaultPrevented) return
      if (
        document.querySelector(
          '[role="dialog"][aria-modal="true"], [data-command-palette-open="true"], #station-search-results[role="listbox"], [data-window-id="shortcuts"]',
        )
      ) {
        return
      }
      event.preventDefault()
      setActiveLiveCity(null)
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [activeLiveCity])

  /* Map instance creation (runs once). */
  useEffect(() => {
    if (!containerRef.current || mapRef.current) return

    const isCoarse = usesCooperativeGestures()
    const rawDpr = typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1
    const mapPixelRatio = Math.min(rawDpr, isCoarse || isLowCoreDevice() ? 1.25 : 1.5)

    const map = new maplibregl.Map({
      container: containerRef.current,
      style: basemapStyle(sceneBasemapRef.current),
      center: IBERIA_VIEW.center,
      zoom: IBERIA_VIEW.zoom,
      pixelRatio: mapPixelRatio,
      attributionControl: { compact: true },
      locale: MAP_LOCALE,
      cooperativeGestures: isCoarse,
      trackResize: false,
    })

    const navigation = new maplibregl.NavigationControl({ showCompass: true })
    map.addControl(navigation, usesPhoneChrome() ? 'top-right' : 'bottom-right')

    if (typeof maplibregl.ScaleControl === 'function') {
      const scale = new maplibregl.ScaleControl({
        maxWidth: 100,
        unit: unitsRef.current === 'imperial' ? 'imperial' : 'metric',
      })
      map.addControl(scale, 'bottom-left')
      scaleControlRef.current = scale
    }

    const phoneChrome = window.matchMedia('(max-width: 767px)')
    const onChromeChange = (event: MediaQueryListEvent) => {
      if (typeof map.removeControl === 'function') map.removeControl(navigation)
      map.addControl(navigation, event.matches ? 'top-right' : 'bottom-right')
    }
    phoneChrome.addEventListener('change', onChromeChange)
    styleReadyRef.current = false
    mapRef.current = map
    setMapInstance(map)

    const setHoveredCity = (nextCity: string | null) => {
      const previous = hoveredCityRef.current
      if (previous === nextCity) return
      hoveredCityRef.current = nextCity
      if (typeof map.setFeatureState !== 'function' || !map.getSource(STATIONS_SOURCE)) return
      if (previous) {
        try {
          map.setFeatureState({ source: STATIONS_SOURCE, id: previous }, { hover: false })
        } catch {
          /* Source may be mid-swap */
        }
      }
      if (nextCity) {
        try {
          map.setFeatureState({ source: STATIONS_SOURCE, id: nextCity }, { hover: true })
        } catch {
          /* Source may be mid-swap */
        }
      }
    }

    const handleClick = (event: MapMouseEvent) => {
      if (!popupDetachedRef.current) setActiveCity(null)
      setActiveLiveCity(null)
      setAircraftTip(null)
      const clusterLayers = [CLUSTERS_LAYER].filter((id) => map.getLayer(id))
      if (clusterLayers.length) {
        const feature = map.queryRenderedFeatures(event.point, {
          layers: clusterLayers,
        })[0]
        const clusterId = feature?.properties?.cluster_id
        const source = map.getSource(STATIONS_SOURCE) as GeoJSONSource | undefined
        if (feature && typeof clusterId === 'number' && source) {
          void source.getClusterExpansionZoom(clusterId).then((zoom) => {
            if (mapRef.current !== map) return
            const geometry = feature.geometry
            if (geometry.type !== 'Point') return
            map.easeTo({
              center: geometry.coordinates as [number, number],
              zoom,
              duration: motionDuration(420, effectiveMotionRef.current),
            })
          })
          return
        }
      }

      const point = event.point
      const box: [{ x: number; y: number }, { x: number; y: number }] = [
        { x: point.x - TAP_TOLERANCE_PX, y: point.y - TAP_TOLERANCE_PX },
        { x: point.x + TAP_TOLERANCE_PX, y: point.y + TAP_TOLERANCE_PX },
      ]

      const pointLayers = [STATION_POINTS_LAYER].filter((id) => map.getLayer(id))
      if (pointLayers.length) {
        const candidates = map.queryRenderedFeatures(box as never, {
          layers: pointLayers,
        })
        if (candidates.length) {
          const distance = (candidate: (typeof candidates)[number]) => {
            const geometry = candidate.geometry
            if (geometry.type !== 'Point' || typeof map.project !== 'function') return 0
            const projected = map.project(geometry.coordinates as [number, number])
            return Math.hypot(projected.x - point.x, projected.y - point.y)
          }
          const nearest = candidates.reduce((best, candidate) =>
            distance(candidate) < distance(best) ? candidate : best,
          )
          const city = nearest.properties?.city
          if (typeof city === 'string') {
            setPopupDetached(false)
            setActiveCity(city)
            return
          }
        }
      }

      /* Secondary 120-city real-time Spain mesh pill tap -> compact floating telemetry card. */
      const liveLayers = [SPAIN_LIVE_CIRCLES_LAYER, SPAIN_LIVE_LABELS_LAYER].filter((id) =>
        map.getLayer(id),
      )
      if (!liveLayers.length) return
      const liveHits = map.queryRenderedFeatures(box as never, { layers: liveLayers })
      if (!liveHits.length) return
      const hitName = liveHits[0]?.properties?.name
      if (typeof hitName !== 'string') return
      const matched = spainLiveGeoJsonRef.current.features.find(
        (candidate) => candidate.properties.name === hitName,
      )
      if (matched) {
        setActiveLiveCity({
          coords: matched.geometry.coordinates,
          properties: matched.properties,
        })
      }
    }

    /* Single rAF-coalesced pointermove: throttled picking + 0-rerender probe & scale pip. */
    let moveRaf: number | null = null
    let pendingEvent: MapMouseEvent | null = null
    let lastPickMs = 0
    let lastPickX = -999
    let lastPickY = -999
    const sampleWindBuf = new Float32Array(2)
    const sampleScalarBuf = new Float32Array(2)

    const flushMouseMove = () => {
      moveRaf = null
      const event = pendingEvent
      pendingEvent = null
      if (!event || mapRef.current !== map) return

      /* Skip hover picking & DOM updates while actively panning/zooming or holding a button. */
      const origEvent = event.originalEvent as MouseEvent | undefined
      if (map.isMoving?.() || (origEvent && origEvent.buttons !== 0)) return

      const pt = event.point
      const now = typeof performance !== 'undefined' ? performance.now() : Date.now()
      const movedEnough = Math.hypot(pt.x - lastPickX, pt.y - lastPickY) >= 3
      const shouldPick =
        now - lastPickMs >= HOVER_PICK_THROTTLE_MS && (movedEnough || lastPickMs === 0)

      if (shouldPick) {
        lastPickMs = now
        lastPickX = pt.x
        lastPickY = pt.y
        const queryLayers = [
          CLUSTERS_LAYER,
          STATION_POINTS_LAYER,
          SPAIN_LIVE_CIRCLES_LAYER,
          SPAIN_LIVE_LABELS_LAYER,
          AIRCRAFT_LAYER,
        ].filter((id) => map.getLayer(id))
        let hoveredStationCity: string | null = null
        let hoveredCluster = false
        let hoveredLiveCity = false
        let hoveredAircraft: AircraftTipState | null = null

        if (queryLayers.length) {
          const box: [{ x: number; y: number }, { x: number; y: number }] = [
            { x: pt.x - HOVER_TOLERANCE_PX, y: pt.y - HOVER_TOLERANCE_PX },
            { x: pt.x + HOVER_TOLERANCE_PX, y: pt.y + HOVER_TOLERANCE_PX },
          ]
          const hits = map.queryRenderedFeatures(box as never, { layers: queryLayers })
          for (const hit of hits) {
            const layerId = (hit as { layer?: { id?: string } }).layer?.id
            if (layerId === STATION_POINTS_LAYER && !hoveredStationCity) {
              const city = hit.properties?.city
              if (typeof city === 'string') hoveredStationCity = city
            } else if (layerId === CLUSTERS_LAYER) {
              hoveredCluster = true
            } else if (
              layerId === SPAIN_LIVE_CIRCLES_LAYER ||
              layerId === SPAIN_LIVE_LABELS_LAYER
            ) {
              hoveredLiveCity = true
            } else if (
              layerId === AIRCRAFT_LAYER &&
              !hoveredAircraft &&
              hit.geometry.type === 'Point'
            ) {
              hoveredAircraft = {
                coords: hit.geometry.coordinates as [number, number],
                properties: hit.properties as unknown as AircraftProperties,
              }
            }
          }
        }

        setHoveredCity(hoveredStationCity)
        const nextCursor =
          hoveredStationCity || hoveredCluster || hoveredLiveCity ? 'pointer' : ''
        if (map.getCanvas().style.cursor !== nextCursor) {
          map.getCanvas().style.cursor = nextCursor
        }

        if (hoveredAircraft) {
          const nextTip = hoveredAircraft
          setAircraftTip((previous) =>
            previous?.properties.icao24 === nextTip.properties.icao24 ? previous : nextTip,
          )
        } else {
          setAircraftTip((previous) => (previous ? null : previous))
        }
      }

      /* Imperative atmospheric probe + Micro-Scale Bar cursor pip (0 React commits!). */
      const lngLat = event.lngLat
      if (lngLat) {
        const lat = lngLat.lat
        const lon = lngLat.lng
        const u = unitsRef.current
        const hasTemp =
          tempFieldRef.current.stationCount > 0
            ? sampleScalarInto(tempFieldRef.current, lat, lon, sampleScalarBuf)
            : sampleDirectIdwInto(mergedSamplesRef.current.temperature, lat, lon, sampleScalarBuf)
        const temperature = hasTemp ? sampleScalarBuf[0] : null
        const hasPressure =
          pressureFieldRef.current.stationCount > 0
            ? sampleScalarInto(pressureFieldRef.current, lat, lon, sampleScalarBuf)
            : sampleDirectIdwInto(mergedSamplesRef.current.pressure, lat, lon, sampleScalarBuf)
        const pressure = hasPressure ? sampleScalarBuf[0] : null

        let windSpeed: number | null = null
        let windFromDeg: number | null = null
        if (sampleWindInto(windFieldRef.current, lat, lon, sampleWindBuf)) {
          const wu = sampleWindBuf[0]
          const wv = sampleWindBuf[1]
          windSpeed = Math.hypot(wu, wv)
          windFromDeg = ((Math.atan2(-wu, -wv) * 180) / Math.PI + 360) % 360
        }

        let humidity: number | null = null
        let dewPoint: number | null = null
        if (
          humidityVisibleRef.current &&
          sampleScalarInto(humidityFieldRef.current, lat, lon, sampleScalarBuf)
        ) {
          humidity = sampleScalarBuf[0]
          if (temperature !== null) dewPoint = dewPointC(temperature, humidity)
        }

        let barometricDelta: number | null = null
        if (
          barometricVisibleRef.current &&
          sampleScalarInto(barometricFieldRef.current, lat, lon, sampleScalarBuf)
        ) {
          barometricDelta = sampleScalarBuf[0]
        }

        let rainProb: number | null = null
        if (
          mlRainVisibleRef.current &&
          sampleScalarInto(mlRainFieldRef.current, lat, lon, sampleScalarBuf)
        ) {
          rainProb = sampleScalarBuf[0]
        }

        let mlDelta: number | null = null
        if (
          mlSkillVisibleRef.current &&
          sampleScalarInto(mlFieldRef.current, lat, lon, sampleScalarBuf)
        ) {
          mlDelta = sampleScalarBuf[0]
        }

        probeRef.current?.update({
          lat,
          lon,
          temperature,
          windSpeed,
          windFromDeg,
          pressure,
          humidity,
          dewPoint,
          barometricDelta,
          rainProb,
          mlDelta,
          mlLabel: mlModeRef.current === 'mae' ? 'ΔMAE' : 'ΔT',
          units: u,
        })

        const scaleHandle = scaleBarRef.current
        if (scaleHandle) {
          const scaleId = scaleHandle.getActiveScaleId()
          if (scaleId === 'ml-skill') {
            const conv = mlDelta !== null && u === 'imperial' ? mlDelta * 1.8 : mlDelta
            scaleHandle.setCursorValue(
              mlDelta,
              conv !== null ? formatError(conv, temperatureUnit(u)) : undefined,
            )
          } else if (scaleId === 'ml-rain') {
            scaleHandle.setCursorValue(
              rainProb,
              rainProb !== null ? formatPercent(rainProb, 0) : undefined,
            )
          } else if (scaleId === 'barometric') {
            scaleHandle.setCursorValue(
              barometricDelta,
              barometricDelta !== null ? `${formatSigned(barometricDelta, 1)} hPa` : undefined,
            )
          } else if (scaleId === 'humidity') {
            scaleHandle.setCursorValue(
              humidity,
              humidity !== null ? formatPercent(humidity, 0) : undefined,
            )
          } else if (scaleId === 'apparent') {
            const hasApp = sampleScalarInto(apparentFieldRef.current, lat, lon, sampleScalarBuf)
            const app = hasApp ? sampleScalarBuf[0] : temperature
            scaleHandle.setCursorValue(app, app !== null ? formatTemperature(app, u) : undefined)
          } else if (scaleId === 'wind') {
            scaleHandle.setCursorValue(
              windSpeed,
              windSpeed !== null ? formatWind(windSpeed, u) : undefined,
            )
          } else {
            scaleHandle.setCursorValue(
              temperature,
              temperature !== null ? formatTemperature(temperature, u) : undefined,
            )
          }
        }
      }
    }

    const handleMove = (event: MapMouseEvent) => {
      pendingEvent = event
      if (moveRaf === null) moveRaf = requestAnimationFrame(flushMouseMove)
    }

    const handleMouseOut = () => {
      if (moveRaf !== null) {
        cancelAnimationFrame(moveRaf)
        moveRaf = null
      }
      pendingEvent = null
      setHoveredCity(null)
      probeRef.current?.clear()
      scaleBarRef.current?.clear()
      setAircraftTip((previous) => (previous ? null : previous))
    }

    const handleCameraMove = () => {
      if (moveRaf !== null) {
        cancelAnimationFrame(moveRaf)
        moveRaf = null
        pendingEvent = null
      }
      positionAircraftTip()
      positionLiveCard()
    }

    const handlePitchStart = (event: { originalEvent?: unknown }) => {
      /* Manual right-drag / two-finger pitch overrides automatic zoom tilting. */
      if (event?.originalEvent) {
        userPitchOverrideRef.current = true
      }
    }

    const handleCameraMoveEnd = () => {
      if (typeof map.getCenter !== 'function') return
      const center = map.getCenter()
      const zoom = map.getZoom()
      const bearing = typeof map.getBearing === 'function' ? map.getBearing() : 0
      const pitch = typeof map.getPitch === 'function' ? map.getPitch() : 0
      setIs3D(pitch >= 20)

      const drifted =
        Math.hypot(center.lng - IBERIA_VIEW.center[0], center.lat - IBERIA_VIEW.center[1]) > 0.6 ||
        Math.abs(zoom - IBERIA_VIEW.zoom) > 0.35 ||
        Math.abs(bearing) > 1 ||
        Math.abs(pitch) > 1
      setViewDrifted(drifted)

      /* Optional urban auto-tilt when crossing z13.8 upward or z12.6 downward. */
      const prevZoom = prevZoomRef.current
      prevZoomRef.current = zoom
      if (autoTiltRef.current && buildingsVisibleRef.current && !userPitchOverrideRef.current) {
        if (prevZoom < 13.8 && zoom >= 13.8 && pitch < 5) {
          map.easeTo({ pitch: 48, duration: motionDuration(420, effectiveMotionRef.current) })
        } else if (prevZoom >= 12.6 && zoom < 12.6 && pitch > 10) {
          map.easeTo({ pitch: 0, duration: motionDuration(360, effectiveMotionRef.current) })
        }
      }

      scheduleUrbanCapture()
    }

    const handleLayerError = (event: unknown) => {
      if (
        event &&
        typeof event === 'object' &&
        'sourceId' in event &&
        event.sourceId === OFM_BUILDINGS_SOURCE
      ) {
        /* Seamless zero-cost CARTO fallback when OpenFreeMap is unreachable. */
        setOfmBuildingsFailed(true)
        return
      }
      const id = failingLayerId(event, LAYER_CATALOG)
      if (!id) return
      setLayerErrors((previous) =>
        previous[id] ? previous : { ...previous, [id]: 'No se pudo cargar esta capa.' },
      )
    }

    const handleLayerData = (event: unknown) => {
      if (
        event &&
        typeof event === 'object' &&
        'sourceId' in event &&
        'isSourceLoaded' in event &&
        event.isSourceLoaded === true
      ) {
        const activeBuildingSource = ofmBuildingsFailedRef.current
          ? 'protomaps'
          : OFM_BUILDINGS_SOURCE
        if (event.sourceId === activeBuildingSource) {
          scheduleUrbanCapture()
        }
      }
      const id = loadedLayerId(event, LAYER_CATALOG)
      if (!id || !layerErrorsRef.current[id]) return
      setLayerErrors((previous) => {
        if (!previous[id]) return previous
        const next = { ...previous }
        delete next[id]
        return next
      })
    }

    const handleStyleLoad = () => {
      styleReadyRef.current = true
      setStyleReadyVersion((v) => v + 1)
    }

    const hostEl = containerRef.current
    map.on('style.load', handleStyleLoad)
    map.on('click', handleClick)
    map.on('mousemove', handleMove)
    map.on('move', handleCameraMove)
    map.on('resize', handleCameraMove)
    map.on('moveend', handleCameraMoveEnd)
    map.on('pitchstart', handlePitchStart as never)
    map.on('error', handleLayerError)
    map.on('sourcedata', handleLayerData)
    hostEl.addEventListener('mouseleave', handleMouseOut)

    pacerRef.current.start(map)

    const observer = new ResizeObserver(() => scheduleResize())
    observer.observe(hostEl)
    map.once('load', () => scheduleResize())

    return () => {
      pacerRef.current.stop()
      observer.disconnect()
      hostEl.removeEventListener('mouseleave', handleMouseOut)
      phoneChrome.removeEventListener('change', onChromeChange)
      if (moveRaf !== null) cancelAnimationFrame(moveRaf)
      if (urbanCaptureTimerRef.current !== null) {
        window.clearTimeout(urbanCaptureTimerRef.current)
        urbanCaptureTimerRef.current = null
      }
      if (
        urbanIdleHandleRef.current !== null &&
        typeof cancelIdleCallback === 'function'
      ) {
        cancelIdleCallback(urbanIdleHandleRef.current)
        urbanIdleHandleRef.current = null
      }
      if (resizeFrameRef.current !== null) {
        cancelAnimationFrame(resizeFrameRef.current)
        resizeFrameRef.current = null
      }
      popupSpringXRef.current?.cancel()
      popupSpringYRef.current?.cancel()
      styleReadyRef.current = false
      lastFlownCityRef.current = null
      lastUrbanCaptureRef.current = null
      map.off('style.load', handleStyleLoad)
      map.off('click', handleClick)
      map.off('mousemove', handleMove)
      map.off('move', handleCameraMove)
      map.off('resize', handleCameraMove)
      map.off('moveend', handleCameraMoveEnd)
      map.off('pitchstart', handlePitchStart as never)
      map.off('error', handleLayerError)
      map.off('sourcedata', handleLayerData)
      scaleControlRef.current = null
      map.remove()
      mapRef.current = null
      setMapInstance(null)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  useEffect(() => {
    scaleControlRef.current?.setUnit(units === 'imperial' ? 'imperial' : 'metric')
  }, [units])

  /* Basemap style swap (resets pooled radar state since setStyle wipes custom sources). */
  const appliedStyleRef = useRef<SceneBasemapId>(activeSceneBasemap)
  useEffect(() => {
    if (appliedStyleRef.current === activeSceneBasemap) return
    appliedStyleRef.current = activeSceneBasemap
    styleReadyRef.current = false
    radarEngineRef.current.reset()
    hoveredCityRef.current = null
    mapRef.current?.setStyle(basemapStyle(activeSceneBasemap), { diff: false })
  }, [activeSceneBasemap])

  /* Lightweight updates to WebGL custom layers (zero MapLibre style rebuilds!). */
  useEffect(() => {
    windLayerRef.current?.setField(windField)
  }, [windField])

  useEffect(() => {
    windLayerRef.current?.setVisible(windVisible)
    windLayerRef.current?.setOpacity(windOpacity)
  }, [windVisible, windOpacity])

  useEffect(() => {
    windLayerRef.current?.setUrbanDeflection(urbanDeflection)
    if (urbanDeflection) scheduleUrbanCapture()
    else windLayerRef.current?.setUrbanGrid(null)
  }, [urbanDeflection, buildingsVisible, windVisible, scheduleUrbanCapture])

  useEffect(() => {
    cloudsLayerRef.current?.setField(weatherField)
    weatherFxLayerRef.current?.setField(weatherField)
  }, [weatherField])

  useEffect(() => {
    cloudsLayerRef.current?.setVisible(cloudsVisible)
    cloudsLayerRef.current?.setOpacity(cloudsOpacity)
  }, [cloudsVisible, cloudsOpacity])

  useEffect(() => {
    weatherFxLayerRef.current?.setVisible(weatherFxVisible)
    weatherFxLayerRef.current?.setOpacity(weatherFxOpacity)
  }, [weatherFxVisible, weatherFxOpacity])

  /* Effective dark mode & coordinated MapAnimationPacer state sync. */
  useEffect(() => {
    const windStops = effectiveDark && !isDark ? DARK_WIND_RGB_STOPS : rampRgbStops('wind')
    windLayerRef.current?.setRamp(windStops, effectiveDark)
    cloudsLayerRef.current?.setDark(effectiveDark)
    weatherFxLayerRef.current?.setDark(effectiveDark)
  }, [effectiveDark, isDark, palette])

  useEffect(() => {
    const animated = effectiveMotion === 'full'
    windLayerRef.current?.setAnimated(animated)
    cloudsLayerRef.current?.setAnimated(animated)
    weatherFxLayerRef.current?.setAnimated(animated)
    surfaceLayerRef.current?.setAnimated(animated)
  }, [effectiveMotion])

  useEffect(() => {
    pacerRef.current.updateState({
      animated: effectiveMotion === 'full',
      windVisible,
      cloudsVisible,
      hasClouds: weatherField.hasClouds,
      weatherFxVisible,
      hasAnimatedFx: weatherField.hasAnimatedFx,
      buildingsVisible,
    })
  }, [
    effectiveMotion,
    windVisible,
    cloudsVisible,
    weatherField.hasClouds,
    weatherFxVisible,
    weatherField.hasAnimatedFx,
    buildingsVisible,
  ])

  /* Sync single reusable ScalarGlLayer to whichever exclusive surface is currently active. */
  useEffect(() => {
    const layer = surfaceLayerRef.current
    if (!layer) return
    if (!activeSurfaceId) {
      layer.setVisible(false)
      return
    }
    let field: ScalarField = tempField
    let domain: readonly [number, number] = RAMP_DOMAINS.temp
    let stops: readonly RgbTuple[] = rampRgbStops('temp')
    let diverging = false

    if (activeSurfaceId === 'apparent') {
      field = apparentField
      domain = RAMP_DOMAINS.temp
      stops = rampRgbStops('temp')
    } else if (activeSurfaceId === 'humidity') {
      field = humidityField
      domain = HUMIDITY_DOMAIN
      stops = hexStopsToRgb(humidityHexStops(effectiveDark))
    } else if (activeSurfaceId === 'barometric') {
      field = barometricField
      domain = BAROMETRIC_DOMAIN
      stops = hexStopsToRgb(barometricHexStops(effectiveDark))
      diverging = true
    } else if (activeSurfaceId === 'ml-skill') {
      field = mlField
      domain = mlMode === 'mae' ? ML_SKILL_DOMAIN : ML_DELTA_DOMAIN
      stops = hexStopsToRgb(
        mlMode === 'mae' ? mlSkillHexStops(effectiveDark) : mlDeltaHexStops(effectiveDark),
      )
      diverging = true
    } else if (activeSurfaceId === 'ml-rain') {
      field = mlRainField
      domain = ML_RAIN_DOMAIN
      stops = hexStopsToRgb(mlRainHexStops(effectiveDark))
    }

    layer.setStyle(stops, diverging)
    layer.setField(field, domain, true)
    layer.setOpacity(activeSurfaceOpacity)
    layer.setVisible(true)
  }, [
    activeSurfaceId,
    activeSurfaceOpacity,
    apparentField,
    barometricField,
    effectiveDark,
    humidityField,
    mlField,
    mlMode,
    mlRainField,
    palette,
    tempField,
  ])

  /* Diff-only style-load & lazy-mounted layer-stack synchronisation (zero redundant moveLayer / setPaintProperty!). */
  const prevThemeKeyRef = useRef('')
  const prevOrderKeyRef = useRef('')
  const prevLayerStateRef = useRef(new Map<string, { visible: boolean; opacity: number }>())
  const prevStyleVersionRef = useRef(-1)

  useEffect(() => {
    const map = mapRef.current
    if (!map) return
    let cancelled = false

    const apply = async (isFreshStyleLoad = false) => {
      if (cancelled || mapRef.current !== map || !styleReadyRef.current) return
      if (isFreshStyleLoad || prevStyleVersionRef.current !== styleReadyVersion) {
        prevStyleVersionRef.current = styleReadyVersion
        prevThemeKeyRef.current = ''
        prevOrderKeyRef.current = ''
        prevLayerStateRef.current.clear()
      }

      const useDarkCanvas = effectiveDark && !isDark
      const panel = useDarkCanvas ? DARK_MAP_SURFACE.panel : palette.panel
      const lineStrong = useDarkCanvas ? DARK_MAP_SURFACE.lineStrong : palette.lineStrong
      const fg = useDarkCanvas ? DARK_MAP_SURFACE.text : palette.text
      const fgMuted = useDarkCanvas ? DARK_MAP_SURFACE.textMuted : palette.textMuted
      const accent = palette.accent
      const modelColor = palette.model
      const accentSoft = readCssVar(
        '--accent-soft',
        effectiveDark ? 'rgba(72,183,243,0.16)' : 'rgba(11,118,184,0.12)',
      )
      const hillshadeShadow = effectiveDark
        ? MAP_PAINT.hillshadeShadow.dark
        : MAP_PAINT.hillshadeShadow.light

      const themeKey = `${effectiveDark}:${panel}:${lineStrong}:${fg}:${accent}:${modelColor}:${effectiveMotionRef.current}`
      const themeChanged = prevThemeKeyRef.current !== themeKey
      const orderKey = layerPrefs.layers.map((l) => l.id).join(',')
      const orderChanged = prevOrderKeyRef.current !== orderKey

      try {
        if (themeChanged) {
          applyAtmosphereTheme(map, effectiveDark, terminatorDataRef.current.subsolar.iberiaAzimuthDeg)
        }

        await ensureMapIcons(map)
        if (cancelled || mapRef.current !== map || !styleReadyRef.current) return

        if (!map.getSource(STATIONS_SOURCE)) {
          map.addSource(STATIONS_SOURCE, stationSourceSpec(geoJsonRef.current))
        }

        if (!map.getLayer(CLUSTERS_LAYER)) {
          map.addLayer({
            id: CLUSTERS_LAYER,
            type: 'circle',
            source: STATIONS_SOURCE,
            filter: ['has', 'point_count'],
            paint: {
              'circle-color': panel,
              'circle-stroke-color': lineStrong,
              'circle-stroke-width': 1,
              'circle-radius': ['step', ['get', 'point_count'], 13, 5, 17, 15, 21],
            },
          })
        } else if (themeChanged) {
          map.setPaintProperty(CLUSTERS_LAYER, 'circle-color', panel)
          map.setPaintProperty(CLUSTERS_LAYER, 'circle-stroke-color', lineStrong)
        }

        if (!map.getLayer(CLUSTER_COUNT_LAYER)) {
          map.addLayer({
            id: CLUSTER_COUNT_LAYER,
            type: 'symbol',
            source: STATIONS_SOURCE,
            filter: ['has', 'point_count'],
            layout: {
              'text-field': ['get', 'point_count_abbreviated'],
              'text-font': ['Open Sans Regular'],
              'text-size': 11,
            },
            paint: { 'text-color': fg },
          })
        } else if (themeChanged) {
          map.setPaintProperty(CLUSTER_COUNT_LAYER, 'text-color', fg)
        }

        const mlPrefNow = layerPrefs.layers.find((p) => p.id === 'ml-skill')
        const mlVisibleNow = mlPrefNow?.visible === true
        const mlOpacityNow = mlPrefNow?.opacity ?? 0.65
        const prevMl = prevLayerStateRef.current.get('ml-skill')
        if (!map.getLayer(STATION_UNCERTAINTY_LAYER)) {
          map.addLayer(
            stationUncertaintyLayerSpec(STATIONS_SOURCE, mlVisibleNow, mlOpacityNow, modelColor),
          )
        } else {
          if (prevMl?.visible !== mlVisibleNow) {
            map.setLayoutProperty(
              STATION_UNCERTAINTY_LAYER,
              'visibility',
              mlVisibleNow ? 'visible' : 'none',
            )
          }
          if (themeChanged) {
            map.setPaintProperty(STATION_UNCERTAINTY_LAYER, 'circle-color', modelColor)
            map.setPaintProperty(STATION_UNCERTAINTY_LAYER, 'circle-stroke-color', modelColor)
          }
          if (prevMl?.opacity !== mlOpacityNow || themeChanged) {
            map.setPaintProperty(STATION_UNCERTAINTY_LAYER, 'circle-opacity', mlOpacityNow * 0.14)
            map.setPaintProperty(
              STATION_UNCERTAINTY_LAYER,
              'circle-stroke-opacity',
              Math.min(1, mlOpacityNow * 0.92),
            )
          }
        }

        const hoverStroke = [
          'case',
          ['boolean', ['feature-state', 'hover'], false],
          accent,
          lineStrong,
        ]
        const hoverFill = [
          'case',
          ['boolean', ['feature-state', 'hover'], false],
          accentSoft,
          'transparent',
        ]
        const hoverRadius =
          effectiveMotionRef.current === 'full'
            ? ['case', ['boolean', ['feature-state', 'hover'], false], 16, 13]
            : 13

        if (!map.getLayer(STATION_HALO_LAYER)) {
          map.addLayer({
            id: STATION_HALO_LAYER,
            type: 'circle',
            source: STATIONS_SOURCE,
            filter: UNCLUSTERED_FILTER,
            paint: {
              'circle-color': hoverFill as never,
              'circle-stroke-color': hoverStroke as never,
              'circle-stroke-width': 1.5,
              'circle-radius': hoverRadius as never,
              'circle-radius-transition': {
                duration: effectiveMotionRef.current === 'full' ? 150 : 0,
                delay: 0,
              },
              'circle-translate': [0, -18],
            },
          })
        } else if (themeChanged) {
          map.setPaintProperty(STATION_HALO_LAYER, 'circle-color', hoverFill)
          map.setPaintProperty(STATION_HALO_LAYER, 'circle-stroke-color', hoverStroke)
          map.setPaintProperty(STATION_HALO_LAYER, 'circle-radius', hoverRadius)
        }

        if (!map.getLayer(STATION_SELECTED_LAYER)) {
          map.addLayer({
            id: STATION_SELECTED_LAYER,
            type: 'circle',
            source: STATIONS_SOURCE,
            filter: ['==', ['get', 'city'], selectedCityRef.current ?? ''],
            paint: {
              'circle-color': 'transparent',
              'circle-stroke-color': accent,
              'circle-stroke-width': 2,
              'circle-radius': 17,
              'circle-translate': [0, -18],
            },
          })
        } else if (themeChanged) {
          map.setPaintProperty(STATION_SELECTED_LAYER, 'circle-stroke-color', accent)
        }

        const tempExpr = rampStepExpression('temp', 'temperature')
        if (!map.getLayer(STATION_POINTS_LAYER)) {
          map.addLayer({
            id: STATION_POINTS_LAYER,
            type: 'symbol',
            source: STATIONS_SOURCE,
            filter: UNCLUSTERED_FILTER,
            layout: {
              'icon-image': ['concat', WEATHER_IMAGE_PREFIX, ['get', 'weather_icon']],
              'icon-size': 0.42,
              'icon-allow-overlap': true,
              'icon-ignore-placement': true,
            },
            paint: {
              'icon-translate': [0, -18],
              'icon-color': tempExpr,
              'icon-halo-color': fg,
              'icon-halo-width': 0.7,
            },
          })
        } else if (themeChanged) {
          map.setPaintProperty(STATION_POINTS_LAYER, 'icon-color', tempExpr)
          map.setPaintProperty(STATION_POINTS_LAYER, 'icon-halo-color', fg)
        }

        const stationAnchor = map.getLayer(STATION_UNCERTAINTY_LAYER)
          ? STATION_UNCERTAINTY_LAYER
          : map.getLayer(STATION_HALO_LAYER)
            ? STATION_HALO_LAYER
            : undefined
        const firstSymbolAnchor = findFirstSymbolLayerId(map) ?? stationAnchor

        /* Lazy-mount reusable surface WebGL layer ONLY once any surface layer becomes visible. */
        const surfaceLayer = surfaceLayerRef.current
        const anySurfaceVisible = layerPrefs.layers.some(
          (pref) => pref.visible && SURFACE_IDS.has(pref.id),
        )
        let surfaceJustAdded = false
        if (anySurfaceVisible && surfaceLayer && !map.getLayer(surfaceLayer.id)) {
          map.addLayer(surfaceLayer, stationAnchor)
          surfaceJustAdded = true
        }

        for (const { spec, pref } of orderedLayerPrefs(layerPrefs.layers, LAYER_CATALOG)) {
          const prev = prevLayerStateRef.current.get(spec.id)
          const visChanged = prev?.visible !== pref.visible
          const opChanged = prev?.opacity !== pref.opacity

          try {
            if (spec.id === 'radar') {
              /* Managed by its dedicated radar sync useEffect so 700ms ticks skip the other 16 layers. */
              prevLayerStateRef.current.set(spec.id, { visible: pref.visible, opacity: pref.opacity })
              continue
            }

            if (spec.renderer === 'wind') {
              const windLayer = windLayerRef.current
              if (windLayer) {
                const exists = Boolean(map.getLayer(windLayer.id))
                if (!exists && !pref.visible) continue
                let added = false
                if (!exists) {
                  map.addLayer(windLayer, stationAnchor)
                  added = true
                }
                if (orderChanged || added) map.moveLayer(windLayer.id, stationAnchor)
              }
              prevLayerStateRef.current.set(spec.id, { visible: pref.visible, opacity: pref.opacity })
              continue
            }

            if (spec.renderer === 'clouds') {
              const cloudsLayer = cloudsLayerRef.current
              if (cloudsLayer) {
                const exists = Boolean(map.getLayer(cloudsLayer.id))
                if (!exists && !pref.visible) continue
                let added = false
                if (!exists) {
                  map.addLayer(cloudsLayer, stationAnchor)
                  added = true
                }
                if (orderChanged || added) map.moveLayer(cloudsLayer.id, stationAnchor)
              }
              prevLayerStateRef.current.set(spec.id, { visible: pref.visible, opacity: pref.opacity })
              continue
            }

            if (spec.renderer === 'weather-fx') {
              const fxLayer = weatherFxLayerRef.current
              if (fxLayer) {
                const exists = Boolean(map.getLayer(fxLayer.id))
                if (!exists && !pref.visible) continue
                let added = false
                if (!exists) {
                  map.addLayer(fxLayer, stationAnchor)
                  added = true
                }
                if (orderChanged || added) map.moveLayer(fxLayer.id, stationAnchor)
              }
              prevLayerStateRef.current.set(spec.id, { visible: pref.visible, opacity: pref.opacity })
              continue
            }

            if (SURFACE_IDS.has(spec.id)) {
              if (
                pref.visible &&
                surfaceLayer &&
                map.getLayer(surfaceLayer.id) &&
                (orderChanged || surfaceJustAdded || visChanged)
              ) {
                map.moveLayer(surfaceLayer.id, stationAnchor)
              }
              if (spec.renderer === 'thermal') {
                const hasIso = Boolean(map.getLayer(ISOTHERMS_LAYER))
                if (!hasIso && !pref.visible) {
                  prevLayerStateRef.current.set(spec.id, { visible: pref.visible, opacity: pref.opacity })
                  continue
                }
                if (!map.getSource(ISOTHERMS_SOURCE)) {
                  map.addSource(ISOTHERMS_SOURCE, {
                    type: 'geojson',
                    data: isothermsDataRef.current,
                  })
                }
                let added = false
                if (!hasIso) {
                  map.addLayer(
                    isothermLineLayerSpec(pref.visible, pref.opacity, fgMuted),
                    stationAnchor,
                  )
                  added = true
                } else {
                  if (visChanged) {
                    map.setLayoutProperty(
                      ISOTHERMS_LAYER,
                      'visibility',
                      pref.visible ? 'visible' : 'none',
                    )
                  }
                  if (themeChanged) {
                    map.setPaintProperty(ISOTHERMS_LAYER, 'line-color', fgMuted)
                  }
                  if (opChanged) {
                    map.setPaintProperty(
                      ISOTHERMS_LAYER,
                      'line-opacity',
                      Math.min(1, pref.opacity * 0.9),
                    )
                  }
                }
                if (orderChanged || added) map.moveLayer(ISOTHERMS_LAYER, stationAnchor)
              }
              prevLayerStateRef.current.set(spec.id, { visible: pref.visible, opacity: pref.opacity })
              continue
            }

            if (spec.renderer === 'terminator') {
              const hasNight = Boolean(map.getLayer(TERMINATOR_NIGHT_LAYER))
              if (!hasNight && !pref.visible) {
                prevLayerStateRef.current.set(spec.id, { visible: pref.visible, opacity: pref.opacity })
                continue
              }
              if (!map.getSource(TERMINATOR_NIGHT_SOURCE)) {
                map.addSource(
                  TERMINATOR_NIGHT_SOURCE,
                  geojsonSourceSpec(spec, terminatorDataRef.current.night),
                )
              }
              if (!map.getSource(TERMINATOR_TWILIGHT_SOURCE)) {
                map.addSource(TERMINATOR_TWILIGHT_SOURCE, {
                  type: 'geojson',
                  data: terminatorDataRef.current.twilight,
                })
              }
              const nightSpec = terminatorNightLayerSpec(pref.visible, pref.opacity, effectiveDark)
              let addedNight = false
              if (!hasNight) {
                map.addLayer(nightSpec, stationAnchor)
                addedNight = true
              } else {
                if (visChanged) {
                  map.setLayoutProperty(
                    TERMINATOR_NIGHT_LAYER,
                    'visibility',
                    pref.visible ? 'visible' : 'none',
                  )
                }
                if (themeChanged) {
                  map.setPaintProperty(
                    TERMINATOR_NIGHT_LAYER,
                    'fill-color',
                    nightSpec.paint?.['fill-color'],
                  )
                }
                if (opChanged) {
                  map.setPaintProperty(TERMINATOR_NIGHT_LAYER, 'fill-opacity', pref.opacity)
                }
              }
              if (orderChanged || addedNight) map.moveLayer(TERMINATOR_NIGHT_LAYER, stationAnchor)

              const twiSpec = terminatorTwilightLayerSpec(pref.visible, pref.opacity, effectiveDark)
              let addedTwi = false
              if (!map.getLayer(TERMINATOR_TWILIGHT_LAYER)) {
                map.addLayer(twiSpec, stationAnchor)
                addedTwi = true
              } else {
                if (visChanged) {
                  map.setLayoutProperty(
                    TERMINATOR_TWILIGHT_LAYER,
                    'visibility',
                    pref.visible ? 'visible' : 'none',
                  )
                }
                if (themeChanged) {
                  map.setPaintProperty(
                    TERMINATOR_TWILIGHT_LAYER,
                    'line-color',
                    twiSpec.paint?.['line-color'],
                  )
                }
                if (opChanged) {
                  map.setPaintProperty(
                    TERMINATOR_TWILIGHT_LAYER,
                    'line-opacity',
                    Math.min(1, pref.opacity * 1.4),
                  )
                }
              }
              if (orderChanged || addedTwi) map.moveLayer(TERMINATOR_TWILIGHT_LAYER, stationAnchor)
              prevLayerStateRef.current.set(spec.id, { visible: pref.visible, opacity: pref.opacity })
              continue
            }

            if (spec.renderer === 'isobars') {
              const hasIsobars = Boolean(map.getLayer(ISOBARS_LAYER))
              if (!hasIsobars && !pref.visible) {
                prevLayerStateRef.current.set(spec.id, { visible: pref.visible, opacity: pref.opacity })
                continue
              }
              if (!map.getSource(ISOBARS_SOURCE)) {
                map.addSource(ISOBARS_SOURCE, geojsonSourceSpec(spec, isobarsDataRef.current.lines))
              }
              if (!map.getSource(ISOBARS_CENTERS_SOURCE)) {
                map.addSource(ISOBARS_CENTERS_SOURCE, {
                  type: 'geojson',
                  data: isobarsDataRef.current.centers,
                })
              }
              let added = false
              if (!hasIsobars) {
                map.addLayer(
                  isobarLineLayerSpec(pref.visible, pref.opacity, fgMuted),
                  stationAnchor,
                )
                added = true
              } else {
                if (visChanged) {
                  map.setLayoutProperty(
                    ISOBARS_LAYER,
                    'visibility',
                    pref.visible ? 'visible' : 'none',
                  )
                }
                if (themeChanged) map.setPaintProperty(ISOBARS_LAYER, 'line-color', fgMuted)
                if (opChanged) {
                  map.setPaintProperty(ISOBARS_LAYER, 'line-opacity', [
                    'case',
                    ['boolean', ['get', 'major'], false],
                    pref.opacity,
                    pref.opacity * 0.65,
                  ])
                }
              }
              if (orderChanged || added) map.moveLayer(ISOBARS_LAYER, stationAnchor)

              let addedLbl = false
              if (!map.getLayer(ISOBARS_LABELS_LAYER)) {
                map.addLayer(
                  isobarLabelLayerSpec(pref.visible, pref.opacity, fg, panel),
                  stationAnchor,
                )
                addedLbl = true
              } else {
                if (visChanged) {
                  map.setLayoutProperty(
                    ISOBARS_LABELS_LAYER,
                    'visibility',
                    pref.visible ? 'visible' : 'none',
                  )
                }
                if (themeChanged) {
                  map.setPaintProperty(ISOBARS_LABELS_LAYER, 'text-color', fg)
                  map.setPaintProperty(ISOBARS_LABELS_LAYER, 'text-halo-color', panel)
                }
                if (opChanged) {
                  map.setPaintProperty(ISOBARS_LABELS_LAYER, 'text-opacity', pref.opacity)
                }
              }
              if (orderChanged || addedLbl) map.moveLayer(ISOBARS_LABELS_LAYER, stationAnchor)

              let addedCtr = false
              if (!map.getLayer(ISOBARS_CENTERS_LAYER)) {
                map.addLayer(
                  isobarCentersLayerSpec(pref.visible, pref.opacity, accent, panel),
                  stationAnchor,
                )
                addedCtr = true
              } else {
                if (visChanged) {
                  map.setLayoutProperty(
                    ISOBARS_CENTERS_LAYER,
                    'visibility',
                    pref.visible ? 'visible' : 'none',
                  )
                }
                if (themeChanged) {
                  map.setPaintProperty(ISOBARS_CENTERS_LAYER, 'text-color', accent)
                  map.setPaintProperty(ISOBARS_CENTERS_LAYER, 'text-halo-color', panel)
                }
                if (opChanged) {
                  map.setPaintProperty(ISOBARS_CENTERS_LAYER, 'text-opacity', pref.opacity)
                }
              }
              if (orderChanged || addedCtr) map.moveLayer(ISOBARS_CENTERS_LAYER, stationAnchor)
              prevLayerStateRef.current.set(spec.id, { visible: pref.visible, opacity: pref.opacity })
              continue
            }

            if (spec.renderer === 'buildings') {
              const hasBldg = Boolean(map.getLayer(BUILDINGS_LAYER_ID))
              if (!hasBldg && !pref.visible) {
                prevLayerStateRef.current.set(spec.id, { visible: pref.visible, opacity: pref.opacity })
                continue
              }
              const isTopo = sceneBasemapRef.current === 'topo'
              if (visChanged || !hasBldg) {
                setCartoFakeBuildingsVisible(map, !pref.visible)
              }

              /* Lazy OpenFreeMap primary (100% render_height + hide_3d) with zero-cost CARTO fallback. */
              const useOfm = !ofmBuildingsFailed && pref.visible
              if (useOfm && !map.getSource(OFM_BUILDINGS_SOURCE)) {
                map.addSource(OFM_BUILDINGS_SOURCE, {
                  type: 'vector',
                  url: OFM_PLANET_TILEJSON,
                })
              }

              if (!useOfm && isTopo) {
                if (hasBldg && visChanged) {
                  map.setLayoutProperty(BUILDINGS_LAYER_ID, 'visibility', 'none')
                }
                prevLayerStateRef.current.set(spec.id, { visible: pref.visible, opacity: pref.opacity })
                continue
              }

              const desiredSpec = useOfm
                ? ofmBuildingsLayerSpec(pref.visible, pref.opacity, effectiveDark)
                : cartoBuildingsFallbackSpec(pref.visible, pref.opacity, effectiveDark)

              const existing = map.getLayer(BUILDINGS_LAYER_ID) as { source?: string } | undefined
              if (existing && existing.source && existing.source !== desiredSpec.source) {
                map.removeLayer(BUILDINGS_LAYER_ID)
              }

              if (!map.getLayer(BUILDINGS_LAYER_ID)) {
                map.addLayer(desiredSpec, firstSymbolAnchor)
              } else {
                if (visChanged) {
                  map.setLayoutProperty(
                    BUILDINGS_LAYER_ID,
                    'visibility',
                    pref.visible ? 'visible' : 'none',
                  )
                }
                const paint = desiredSpec.paint as Record<string, unknown>
                if (themeChanged) {
                  map.setPaintProperty(
                    BUILDINGS_LAYER_ID,
                    'fill-extrusion-color',
                    paint['fill-extrusion-color'],
                  )
                }
                if (opChanged) {
                  map.setPaintProperty(
                    BUILDINGS_LAYER_ID,
                    'fill-extrusion-opacity',
                    paint['fill-extrusion-opacity'],
                  )
                }
              }
              prevLayerStateRef.current.set(spec.id, { visible: pref.visible, opacity: pref.opacity })
              continue
            }

            if (spec.renderer === 'spain-live') {
              const hasCircles = Boolean(map.getLayer(SPAIN_LIVE_CIRCLES_LAYER))
              if (!hasCircles && !pref.visible) {
                prevLayerStateRef.current.set(spec.id, { visible: pref.visible, opacity: pref.opacity })
                continue
              }
              if (!map.getSource(SPAIN_LIVE_SOURCE)) {
                map.addSource(SPAIN_LIVE_SOURCE, geojsonSourceSpec(spec, spainLiveGeoJsonRef.current))
              }
              let addedCircles = false
              if (!hasCircles) {
                map.addLayer(
                  spainLiveCirclesLayerSpec(pref.visible, pref.opacity, tempExpr, panel),
                  stationAnchor,
                )
                addedCircles = true
              } else {
                if (visChanged) {
                  map.setLayoutProperty(
                    SPAIN_LIVE_CIRCLES_LAYER,
                    'visibility',
                    pref.visible ? 'visible' : 'none',
                  )
                }
                if (themeChanged) {
                  map.setPaintProperty(SPAIN_LIVE_CIRCLES_LAYER, 'circle-color', tempExpr)
                  map.setPaintProperty(SPAIN_LIVE_CIRCLES_LAYER, 'circle-stroke-color', panel)
                }
                if (opChanged) {
                  map.setPaintProperty(SPAIN_LIVE_CIRCLES_LAYER, 'circle-opacity', pref.opacity)
                }
              }
              if (orderChanged || addedCircles) map.moveLayer(SPAIN_LIVE_CIRCLES_LAYER, stationAnchor)

              let addedLabels = false
              if (!map.getLayer(SPAIN_LIVE_LABELS_LAYER)) {
                map.addLayer(
                  spainLiveLabelsLayerSpec(pref.visible, pref.opacity, fg, panel),
                  stationAnchor,
                )
                addedLabels = true
              } else {
                if (visChanged) {
                  map.setLayoutProperty(
                    SPAIN_LIVE_LABELS_LAYER,
                    'visibility',
                    pref.visible ? 'visible' : 'none',
                  )
                }
                if (themeChanged) {
                  map.setPaintProperty(SPAIN_LIVE_LABELS_LAYER, 'text-color', fg)
                  map.setPaintProperty(SPAIN_LIVE_LABELS_LAYER, 'text-halo-color', panel)
                }
                if (opChanged) {
                  map.setPaintProperty(SPAIN_LIVE_LABELS_LAYER, 'text-opacity', pref.opacity)
                }
              }
              if (orderChanged || addedLabels) map.moveLayer(SPAIN_LIVE_LABELS_LAYER, stationAnchor)
              prevLayerStateRef.current.set(spec.id, { visible: pref.visible, opacity: pref.opacity })
              continue
            }

            if (spec.renderer === 'aircraft') {
              const hasAir = Boolean(map.getLayer(AIRCRAFT_LAYER))
              if (!hasAir && !pref.visible) {
                prevLayerStateRef.current.set(spec.id, { visible: pref.visible, opacity: pref.opacity })
                continue
              }
              if (!map.getSource(AIRCRAFT_TRAILS_SOURCE)) {
                map.addSource(AIRCRAFT_TRAILS_SOURCE, {
                  type: 'geojson',
                  data: aircraftSnapshotRef.current.trails,
                })
              }
              let addedTrails = false
              if (!map.getLayer(AIRCRAFT_TRAILS_LAYER)) {
                map.addLayer(
                  aircraftTrailsLayerSpec(pref.visible, pref.opacity, fgMuted),
                  stationAnchor,
                )
                addedTrails = true
              } else {
                if (visChanged) {
                  map.setLayoutProperty(
                    AIRCRAFT_TRAILS_LAYER,
                    'visibility',
                    pref.visible ? 'visible' : 'none',
                  )
                }
                if (themeChanged) {
                  map.setPaintProperty(AIRCRAFT_TRAILS_LAYER, 'line-color', fgMuted)
                }
              }
              if (orderChanged || addedTrails) map.moveLayer(AIRCRAFT_TRAILS_LAYER, stationAnchor)

              const sourceId = overlaySourceId(spec.id)
              if (!map.getSource(sourceId)) {
                map.addSource(sourceId, geojsonSourceSpec(spec, aircraftSnapshotRef.current.points))
              }
              const symbolLayer = layerSpecFor(spec, pref, hillshadeShadow, {
                color: accent,
                halo: fg,
              })
              if (!symbolLayer) continue
              let addedAir = false
              if (!hasAir) {
                map.addLayer(symbolLayer, stationAnchor)
                addedAir = true
              } else {
                if (visChanged) {
                  map.setLayoutProperty(
                    symbolLayer.id,
                    'visibility',
                    pref.visible ? 'visible' : 'none',
                  )
                }
                if (themeChanged) {
                  map.setPaintProperty(symbolLayer.id, 'icon-color', accent)
                  map.setPaintProperty(symbolLayer.id, 'icon-halo-color', fg)
                }
                if (opChanged) {
                  map.setPaintProperty(
                    symbolLayer.id,
                    'icon-opacity',
                    aircraftOpacityExpression(pref.opacity),
                  )
                }
              }
              if (orderChanged || addedAir) map.moveLayer(symbolLayer.id, stationAnchor)
              prevLayerStateRef.current.set(spec.id, { visible: pref.visible, opacity: pref.opacity })
              continue
            }

            /* Lazy-mount raster & hillshade DEM overlays ONLY once enabled! */
            const layerId = overlayLayerId(spec.id)
            const hasOverlay = Boolean(map.getLayer(layerId))
            if (!hasOverlay && !pref.visible) {
              prevLayerStateRef.current.set(spec.id, { visible: pref.visible, opacity: pref.opacity })
              continue
            }

            const source = sourceSpecFor(spec, null)
            if (!source) continue
            const sourceId = overlaySourceId(spec.id)
            if (!map.getSource(sourceId)) {
              map.addSource(sourceId, source)
            }

            const layer = layerSpecFor(spec, pref, hillshadeShadow, {
              color: accent,
              halo: fg,
              isDark: effectiveDark,
            })
            if (!layer) continue
            let addedOverlay = false
            if (!hasOverlay) {
              map.addLayer(layer, stationAnchor)
              addedOverlay = true
            } else {
              if (visChanged) {
                map.setLayoutProperty(layerId, 'visibility', pref.visible ? 'visible' : 'none')
              }
              if (spec.renderer === 'hillshade') {
                if (opChanged) map.setPaintProperty(layerId, 'hillshade-exaggeration', pref.opacity)
                if (themeChanged) {
                  map.setPaintProperty(layerId, 'hillshade-shadow-color', hillshadeShadow)
                }
              } else if (opChanged) {
                map.setPaintProperty(
                  layerId,
                  'raster-opacity',
                  opacityExpression(spec, pref.opacity),
                )
              }
            }
            if (orderChanged || addedOverlay) map.moveLayer(layerId, stationAnchor)
            prevLayerStateRef.current.set(spec.id, { visible: pref.visible, opacity: pref.opacity })
          } catch {
            setLayerErrors((previous) =>
              previous[spec.id]
                ? previous
                : { ...previous, [spec.id]: 'No se pudo cargar esta capa.' },
            )
          }
        }

        prevThemeKeyRef.current = themeKey
        prevOrderKeyRef.current = orderKey
      } catch {
        /* A failed tile source must not take the basemap down. */
      }
    }

    const onStyleLoad = () => void apply(true)
    if (styleReadyRef.current) void apply(false)
    map.on('style.load', onStyleLoad)
    return () => {
      cancelled = true
      map.off('style.load', onStyleLoad)
    }
  }, [
    layerPrefs.layers,
    activeSceneBasemap,
    effectiveDark,
    isDark,
    palette,
    effectiveMotion,
    ofmBuildingsFailed,
    styleReadyVersion,
  ])

  /* Dedicated radar frame sync so 700ms playback ticks never re-run the other 16 layers. */
  useEffect(() => {
    const map = mapRef.current
    if (!map) return
    const radarSpec = LAYER_CATALOG.find((entry) => entry.id === 'radar')
    if (!radarSpec) return
    if (!radarVisible && radarEngineRef.current.cachedTimes.length === 0) return

    const syncRadar = () => {
      if (mapRef.current !== map || !styleReadyRef.current) return
      const stationAnchor = map.getLayer(STATION_UNCERTAINTY_LAYER)
        ? STATION_UNCERTAINTY_LAYER
        : map.getLayer(STATION_HALO_LAYER)
          ? STATION_HALO_LAYER
          : undefined
      radarEngineRef.current.sync(map, {
        spec: radarSpec,
        pref: { id: 'radar', visible: radarVisible, opacity: radarOpacity },
        host: radar.host,
        current: radar.current,
        next: radar.next,
        beforeId: stationAnchor,
        animated: effectiveMotion === 'full',
      })
    }

    if (styleReadyRef.current) syncRadar()
    map.on('style.load', syncRadar)
    return () => {
      map.off('style.load', syncRadar)
    }
  }, [
    radarVisible,
    radarOpacity,
    radar.host,
    radar.current,
    radar.next,
    effectiveMotion,
    activeSceneBasemap,
    styleReadyVersion,
  ])

  /* Push live GeoJSON updates in place. */
  useEffect(() => {
    const source = mapRef.current?.getSource(STATIONS_SOURCE) as GeoJSONSource | undefined
    if (source) source.setData(geoJson)
  }, [geoJson])

  useEffect(() => {
    const source = mapRef.current?.getSource(SPAIN_LIVE_SOURCE) as GeoJSONSource | undefined
    if (source) source.setData(spainLiveGeoJson)
  }, [spainLiveGeoJson])

  useEffect(() => {
    const map = mapRef.current
    const lines = map?.getSource(ISOBARS_SOURCE) as GeoJSONSource | undefined
    const centers = map?.getSource(ISOBARS_CENTERS_SOURCE) as GeoJSONSource | undefined
    if (lines) lines.setData(isobarContours)
    if (centers) centers.setData(isobarCenters)
  }, [isobarContours, isobarCenters])

  useEffect(() => {
    const source = mapRef.current?.getSource(ISOTHERMS_SOURCE) as GeoJSONSource | undefined
    if (source) source.setData(isothermContours)
  }, [isothermContours])

  useEffect(() => {
    const map = mapRef.current
    const night = map?.getSource(TERMINATOR_NIGHT_SOURCE) as GeoJSONSource | undefined
    const twilight = map?.getSource(TERMINATOR_TWILIGHT_SOURCE) as GeoJSONSource | undefined
    if (night) night.setData(terminatorData.night)
    if (twilight) twilight.setData(terminatorData.twilight)
  }, [terminatorData])

  useEffect(() => {
    const map = mapRef.current
    const pts = map?.getSource(AIRCRAFT_SOURCE) as GeoJSONSource | undefined
    const trails = map?.getSource(AIRCRAFT_TRAILS_SOURCE) as GeoJSONSource | undefined
    if (pts) pts.setData(aircraftSnapshot.points)
    if (trails) trails.setData(aircraftSnapshot.trails)
  }, [aircraftSnapshot])

  /* Smooth dead-reckoning aircraft motion between 60 s OpenSky polls. */
  useEffect(() => {
    const map = mapRef.current
    const raw = aircraft.data
    if (!map || !aircraftVisible || !raw || raw.aircraft.length === 0 || effectiveMotion !== 'full') {
      return
    }
    let frameId = 0
    let lastTick = 0
    const tick = (now: number) => {
      frameId = 0
      if (
        document.visibilityState !== 'hidden' &&
        !map.isMoving?.() &&
        now - lastTick >= AIRCRAFT_STEP_MS
      ) {
        lastTick = now
        const next = extrapolateAircraftSnapshot(raw, Date.now(), true)
        aircraftSnapshotRef.current = next
        const pts = map.getSource(AIRCRAFT_SOURCE) as GeoJSONSource | undefined
        const trails = map.getSource(AIRCRAFT_TRAILS_SOURCE) as GeoJSONSource | undefined
        if (pts) pts.setData(next.points)
        if (trails) trails.setData(next.trails)
      }
      frameId = requestAnimationFrame(tick)
    }
    frameId = requestAnimationFrame(tick)
    return () => {
      if (frameId) cancelAnimationFrame(frameId)
    }
  }, [aircraft.data, aircraftVisible, effectiveMotion])

  /* Selected-city emphasis ring filter. */
  useEffect(() => {
    const map = mapRef.current
    if (map?.getLayer(STATION_SELECTED_LAYER)) {
      map.setFilter(STATION_SELECTED_LAYER, ['==', ['get', 'city'], selectedCity ?? ''])
    }
  }, [selectedCity, layerPrefs.layers, activeSceneBasemap])

  /* Fly to selectedCity once style.load is ready — NEVER hijacks camera on 5-min refetches! */
  const lastFlownCityRef = useRef<string | null>(null)
  useEffect(() => {
    if (!selectedCity) {
      lastFlownCityRef.current = null
      return
    }
    if (lastFlownCityRef.current === selectedCity) return
    const map = mapRef.current
    if (!map || !styleReadyRef.current) return
    const feature = geoJson.features.find(
      (candidate) => candidate.properties.city === selectedCity,
    )
    if (!feature) return
    lastFlownCityRef.current = selectedCity
    setActiveLiveCity(null)
    map.easeTo({
      center: feature.geometry.coordinates as [number, number],
      zoom: Math.max(map.getZoom(), 7),
      duration: motionDuration(420, effectiveMotion),
    })
  }, [selectedCity, geoJson, effectiveMotion, styleReadyVersion])

  const computePopupAnchorPosition = useCallback((coords: [number, number]) => {
    const map = mapRef.current
    const container = containerRef.current
    if (!map || !container) return null
    const projected = map.project(coords)
    const { width, height } = popupSizeRef.current
    const boxW = container.clientWidth || 800
    const boxH = container.clientHeight || 600
    const left = clamp(projected.x - width / 2, 8, Math.max(8, boxW - width - 8))
    const maxTop = Math.max(HUD_SAFE_TOP_PX, boxH - height - 8)
    let top = projected.y - height - 26
    let placement: 'top' | 'bottom' = 'top'
    if (top < HUD_SAFE_TOP_PX) {
      top = projected.y + 14
      placement = 'bottom'
    }
    top = clamp(top, HUD_SAFE_TOP_PX, maxTop)
    return { left, top, placement }
  }, [])

  /* Zero-reflow ref-driven StationPopup tracking (paused cleanly while detached!). */
  useLayoutEffect(() => {
    const map = mapRef.current
    const container = containerRef.current
    const popup = popupRef.current
    if (!map || !container || !popup || !activeFeature || popupDetached) return

    const coords = activeFeature.geometry.coordinates as [number, number]

    const measureSize = () => {
      const w = popup.offsetWidth
      const h = popup.offsetHeight
      if (w > 0 && h > 0) popupSizeRef.current = { width: w, height: h }
    }

    const updatePosition = () => {
      const pos = computePopupAnchorPosition(coords)
      if (!pos) return
      popup.dataset.placement = pos.placement
      popup.style.transform = `translate3d(${Math.round(pos.left)}px, ${Math.round(pos.top)}px, 0)`
      popup.style.opacity = '1'
    }

    measureSize()
    updatePosition()

    const sizeObserver = new ResizeObserver(() => {
      measureSize()
      updatePosition()
    })
    sizeObserver.observe(popup)

    map.on('move', updatePosition)
    map.on('resize', updatePosition)
    return () => {
      sizeObserver.disconnect()
      map.off('move', updatePosition)
      map.off('resize', updatePosition)
    }
  }, [activeFeature, units, popupDetached, computePopupAnchorPosition])

  const reanchorTimerRef = useRef<number | null>(null)
  const reanchorPopup = useCallback(() => {
    const popup = popupRef.current
    if (reanchorTimerRef.current !== null) {
      window.clearTimeout(reanchorTimerRef.current)
      reanchorTimerRef.current = null
    }
    popupSpringXRef.current?.cancel()
    popupSpringYRef.current?.cancel()
    if (!popup || !activeFeature) {
      setPopupDetached(false)
      return
    }
    const coords = activeFeature.geometry.coordinates as [number, number]
    const target = computePopupAnchorPosition(coords)
    if (!target || !motionEnabled()) {
      setPopupDetached(false)
      return
    }
    const start = readCurrentTranslate(popup)
    if (Math.hypot(target.left - start.x, target.top - start.y) < 2) {
      popup.style.transform = `translate3d(${Math.round(target.left)}px, ${Math.round(target.top)}px, 0)`
      setPopupDetached(false)
      return
    }
    let curX = start.x
    let curY = start.y
    let finished = false
    let settled = 0
    const finish = () => {
      if (finished) return
      finished = true
      if (reanchorTimerRef.current !== null) {
        window.clearTimeout(reanchorTimerRef.current)
        reanchorTimerRef.current = null
      }
      popupSpringXRef.current?.cancel()
      popupSpringYRef.current?.cancel()
      popup.style.transform = `translate3d(${Math.round(target.left)}px, ${Math.round(target.top)}px, 0)`
      setPopupDetached(false)
    }
    const onDone = () => {
      settled += 1
      if (settled === 2) finish()
    }
    /* Crisp brisk snap (< 200ms guaranteed ceiling even on throttled CPUs). */
    reanchorTimerRef.current = window.setTimeout(finish, REANCHOR_MAX_MS)
    popupSpringXRef.current = animateSpring({
      from: start.x,
      to: target.left,
      stiffness: Math.max(560, SPRING_PRESETS.sheetSnap.stiffness),
      damping: 40,
      onUpdate: (v) => {
        curX = v
        popup.style.transform = `translate3d(${Math.round(curX)}px, ${Math.round(curY)}px, 0)`
      },
      onSettled: onDone,
    })
    popupSpringYRef.current = animateSpring({
      from: start.y,
      to: target.top,
      stiffness: Math.max(560, SPRING_PRESETS.sheetSnap.stiffness),
      damping: 40,
      onUpdate: (v) => {
        curY = v
        popup.style.transform = `translate3d(${Math.round(curX)}px, ${Math.round(curY)}px, 0)`
      },
      onSettled: onDone,
    })
  }, [activeFeature, computePopupAnchorPosition])

  useEffect(
    () => () => {
      if (reanchorTimerRef.current !== null) {
        window.clearTimeout(reanchorTimerRef.current)
        reanchorTimerRef.current = null
      }
    },
    [],
  )

  /* Click outside dismisses only while anchored (detached floating window stays open). */
  useEffect(() => {
    if (!activeCity || popupDetached) return
    const onPointerDown = (event: PointerEvent) => {
      const target = event.target as Node | null
      if (!target) return
      if (popupRef.current?.contains(target)) return
      if (containerRef.current?.contains(target)) return
      setActiveCity(null)
    }
    document.addEventListener('pointerdown', onPointerDown)
    return () => document.removeEventListener('pointerdown', onPointerDown)
  }, [activeCity, popupDetached])

  const closePopup = useCallback(() => {
    setPopupDetached(false)
    setActiveCity(null)
  }, [])

  useEffect(() => {
    if (!activeCity) return
    const returnTo = document.activeElement as HTMLElement | null
    popupRef.current?.focus()
    return () => returnTo?.focus?.()
  }, [activeCity])

  const changeLayer = useCallback(
    (id: string, visible: boolean) => {
      setLayerErrors((previous) => {
        if (!previous[id]) return previous
        const next = { ...previous }
        delete next[id]
        return next
      })
      layerPrefs.setVisible(id, visible)
    },
    [layerPrefs],
  )

  useEffect(() => {
    const map = mapRef.current
    if (!map || !aircraftVisible) return
    let lastBbox: string | null | undefined
    const onMoveEnd = () => {
      const bbox = viewportBbox(map.getBounds())
      if (bbox === lastBbox) return
      lastBbox = bbox
      setAircraftRefresh((value) => value + 1)
    }
    map.on('moveend', onMoveEnd)
    return () => {
      map.off('moveend', onMoveEnd)
    }
  }, [aircraftVisible])

  const flyToPreset = useCallback(
    (preset: 'iberia' | 'canarias') => {
      const map = mapRef.current
      if (!map) return
      const target = preset === 'canarias' ? CANARIAS_VIEW : IBERIA_VIEW
      userPitchOverrideRef.current = false
      setActiveLiveCity(null)
      setIs3D(false)
      map.easeTo({
        center: target.center,
        zoom: target.zoom,
        bearing: 0,
        pitch: 0,
        duration: motionDuration(420, effectiveMotion),
      })
    },
    [effectiveMotion],
  )

  const handleWeatherPreviewChange = useCallback(
    (mode: WeatherPreviewMode) => {
      setWeatherPreview(mode)
      if (mode !== 'live') {
        if (!weatherFxVisible) changeLayer('weather-fx', true)
        if (mode === 'cloudy' && !cloudsVisible) changeLayer('clouds', true)
      }
    },
    [changeLayer, cloudsVisible, weatherFxVisible],
  )

  const toggle3D = useCallback(() => {
    const map = mapRef.current
    if (!map) return
    userPitchOverrideRef.current = false
    if (!is3D) {
      if (!buildingsVisible) changeLayer('buildings', true)
      const currentBearing = typeof map.getBearing === 'function' ? map.getBearing() : 0
      setIs3D(true)
      map.easeTo({
        pitch: 52,
        bearing: Math.abs(currentBearing) < 1 ? -18 : currentBearing,
        zoom: Math.max(map.getZoom(), 14.8),
        duration: motionDuration(520, effectiveMotion),
      })
    } else {
      setIs3D(false)
      map.easeTo({
        pitch: 0,
        bearing: 0,
        duration: motionDuration(420, effectiveMotion),
      })
    }
  }, [buildingsVisible, changeLayer, effectiveMotion, is3D])

  const flyToCity3D = useCallback(
    (preset: City3DPreset) => {
      const map = mapRef.current
      if (!map) return
      userPitchOverrideRef.current = false
      setActiveLiveCity(null)
      changeLayer('buildings', true)
      if (!windVisible) changeLayer('wind', true)
      if (!weatherFxVisible) changeLayer('weather-fx', true)
      setIs3D(true)
      map.easeTo({
        center: [preset.center[0], preset.center[1]],
        zoom: preset.zoom,
        pitch: preset.pitch,
        bearing: preset.bearing,
        duration: motionDuration(620, effectiveMotion),
      })
    },
    [changeLayer, effectiveMotion, weatherFxVisible, windVisible],
  )

  const unavailable: Record<string, string> =
    radar.status === 'unavailable' ? { radar: 'Radar precipitaciones no disponible ahora.' } : {}

  const previewLabel =
    WEATHER_PREVIEW_OPTIONS.find((opt) => opt.id === weatherPreview)?.label ?? ''

  const layerControlProps = {
    layers: layerPrefs.layers,
    onVisibleChange: changeLayer,
    onOpacityChange: layerPrefs.setOpacity,
    onMove: layerPrefs.moveVisible,
    onReorder: layerPrefs.reorder,
    basemap,
    onBasemapChange: setBasemap,
    sceneBasemap: activeSceneBasemap,
    onSceneBasemapChange: handleSceneBasemapChange,
    units,
    unavailable,
    errors: layerErrors,
    aircraftStatus: aircraft.status,
    aircraftCount,
    onZoomToAircraft: zoomToAircraft,
    is3D,
    onToggle3D: toggle3D,
    autoTilt,
    onAutoTiltChange: setAutoTilt,
    urbanDeflection,
    onUrbanDeflectionChange: setUrbanDeflection,
    weatherPreview,
    onWeatherPreviewChange: handleWeatherPreviewChange,
    onFlyToCity3D: flyToCity3D,
  }

  return (
    <div
      ref={workspaceRef}
      data-layers-open={studioDockedOpen ? 'true' : 'false'}
      className={cn(
        'map-workspace group/map relative h-full w-full min-w-0 overflow-hidden',
        className,
      )}
    >
      {/* Full-bleed interactive 3D map canvas. Every HUD surface floats cleanly above it. */}
      <div className="map-viewport relative h-full w-full min-w-0 overflow-hidden">
        <div
          ref={containerRef}
          role="region"
          aria-label="Mapa de estaciones meteorológicas"
          className="relative h-full w-full bg-panel-2"
        />

        {/* Media-gated layers studio: desktop never commits MobileMapLayers, phone never commits MapStudioDock. */}
        {isDesktopViewport ? (
          <MapStudioDock {...layerControlProps} onOpenChange={setStudioDockedOpen} />
        ) : (
          <MobileMapLayers {...layerControlProps} map={mapInstance} />
        )}

        {/* Top-right HUD: left-16 clears mobile Capas trigger cleanly (0px overlap!). */}
        <div className="pointer-events-none absolute left-16 right-14 top-3 z-10 flex flex-wrap items-center justify-end gap-1.5 md:left-auto md:right-3">
          {weatherPreview !== 'live' ? (
            <div
              role="status"
              className="pointer-events-auto inline-flex h-8 items-center gap-1.5 rounded-control border border-accent bg-panel/95 px-2 text-caption font-medium text-fg shadow-ui"
            >
              <span>Vista previa: {previewLabel}</span>
              <button
                type="button"
                onClick={() => setWeatherPreview('live')}
                aria-label="Volver a clima en vivo"
                className="inline-flex h-5 w-5 items-center justify-center rounded-chip text-fg-2 hover:bg-panel-2 hover:text-fg"
              >
                <X aria-hidden className="h-3 w-3" />
              </button>
            </div>
          ) : null}

          <div
            role="group"
            aria-label="Vistas rápidas del mapa"
            className="pointer-events-auto hidden items-center rounded-control border border-line bg-panel/95 p-0.5 shadow-ui sm:flex"
          >
            <button
              type="button"
              onClick={() => flyToPreset('iberia')}
              aria-label="Centrar en Península Ibérica"
              className={cn(
                'inline-flex h-7 items-center rounded-chip px-2 text-caption font-medium transition-transform duration-[120ms] ease-[var(--ease-ui)] active:scale-[0.97] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent motion-reduce:transition-none',
                viewDrifted ? 'text-fg hover:bg-panel-2' : 'text-fg-2 hover:text-fg',
              )}
            >
              Iberia
            </button>
            <span aria-hidden="true" className="h-3.5 w-px bg-line" />
            <button
              type="button"
              onClick={() => flyToPreset('canarias')}
              aria-label="Centrar en Islas Canarias"
              className="inline-flex h-7 items-center rounded-chip px-2 text-caption font-medium text-fg-2 transition-transform duration-[120ms] ease-[var(--ease-ui)] hover:bg-panel-2 hover:text-fg active:scale-[0.97] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent motion-reduce:transition-none"
            >
              Canarias
            </button>
          </div>

          <button
            type="button"
            aria-pressed={spainLiveVisible}
            aria-label="Alternar red en tiempo real de 120 ciudades de España"
            onClick={() => changeLayer('spain-live', !spainLiveVisible)}
            className={cn(
              'pointer-events-auto inline-flex h-11 items-center gap-1.5 rounded-control border bg-panel/95 px-2 text-caption font-medium shadow-ui transition-transform duration-[120ms] ease-[var(--ease-ui)] active:scale-[0.97] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent motion-reduce:transition-none sm:h-8 sm:px-2.5 sm:text-label',
              spainLiveVisible
                ? 'border-accent text-accent'
                : 'border-line text-fg-2 hover:border-line-strong hover:text-fg',
            )}
          >
            <Globe
              aria-hidden="true"
              className={cn('h-3.5 w-3.5', spainLiveVisible ? 'text-accent' : 'text-fg-3')}
            />
            <span className="nums">
              {spainLive.data?.count
                ? `${formatInteger(spainLive.data.count)} ciudades`
                : '120 ciudades'}
            </span>
          </button>

          <button
            type="button"
            aria-pressed={is3D}
            aria-label={is3D ? 'Cambiar cámara a vista 2D' : 'Cambiar cámara a vista 3D'}
            onClick={toggle3D}
            className={cn(
              'pointer-events-auto inline-flex h-11 items-center gap-1 rounded-control border bg-panel/95 px-2 text-caption font-medium shadow-ui transition-transform duration-[120ms] ease-[var(--ease-ui)] active:scale-[0.97] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent motion-reduce:transition-none sm:h-8 sm:px-2.5 sm:text-label',
              is3D
                ? 'border-accent text-accent'
                : 'border-line text-fg-2 hover:border-line-strong hover:text-fg',
            )}
          >
            <Box aria-hidden className={cn('h-3.5 w-3.5', is3D ? 'text-accent' : 'text-fg-3')} />
            <span>{is3D ? '3D' : '2D'}</span>
          </button>

          <button
            type="button"
            aria-pressed={mlSkillVisible}
            onClick={() => changeLayer('ml-skill', !mlSkillVisible)}
            className={cn(
              'pointer-events-auto inline-flex h-11 items-center gap-1.5 rounded-control border bg-panel/95 px-2 text-caption font-medium shadow-ui transition-transform duration-[120ms] ease-[var(--ease-ui)] active:scale-[0.97] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent motion-reduce:transition-none sm:h-8 sm:px-2.5 sm:text-label',
              mlSkillVisible
                ? 'border-model text-fg'
                : 'border-line text-fg-2 hover:border-line-strong hover:text-fg',
            )}
          >
            <span
              aria-hidden="true"
              className={cn(
                'h-2 w-2 rounded-full',
                mlSkillVisible ? 'bg-model' : 'bg-model/60',
              )}
            />
            <span>Campo ML</span>
          </button>
        </div>

        {/* Live zero-re-render atmospheric cursor probe (clears floating rail / docked studio). */}
        <AtmosphericProbe
          ref={probeRef}
          className="absolute left-3 top-3 z-10 max-w-[calc(100%-22rem)] flex-wrap gap-y-0.5 md:left-[4.25rem] md:group-data-[layers-open=true]/map:left-[21rem] md:group-data-[layers-open=true]/map:max-w-[calc(100%-38rem)]"
        />

        {/* Razor-thin draggable/collapsible floating horizontal Micro-Scale Bar (replaces Leyenda!). */}
        <MapScaleBar
          ref={scaleBarRef}
          layers={layerPrefs.layers}
          units={units}
          isDark={effectiveDark}
          mlMode={mlMode}
        />

        {/* Clamped GPU-translated hover tooltip for ADS-B aircraft. */}
        {aircraftTip ? (
          <div
            ref={aircraftTipRef}
            role="tooltip"
            className="pointer-events-none absolute left-0 top-0 z-10 rounded-control border border-line bg-panel/95 px-2 py-1 text-caption leading-tight text-fg shadow-ui"
          >
            <div className="nums font-medium">
              {aircraftTip.properties.callsign ?? aircraftTip.properties.icao24}
            </div>
            {aircraftTip.properties.altitude_m !== null ? (
              <div className="nums text-fg-2">
                {Math.round(aircraftTip.properties.altitude_m)} m
              </div>
            ) : null}
            {aircraftTip.properties.velocity_ms !== null ? (
              <div className="nums text-fg-2">
                {Math.round(aircraftTip.properties.velocity_ms)} m/s
              </div>
            ) : null}
          </div>
        ) : null}

        {/* Compact floating telemetry mini-card for any of the 120 real-time Spain mesh cities. */}
        {activeLiveCity ? (
          <div
            ref={liveCardRef}
            role="dialog"
            aria-label={activeLiveCity.properties.name}
            data-live-city-card="true"
            className="absolute left-0 top-0 z-30 w-64 rounded-panel border border-line-strong bg-panel p-3 shadow-window"
          >
            <div className="flex items-start justify-between gap-2">
              <div className="min-w-0">
                <h3 className="truncate text-h2 font-display font-semibold text-fg">
                  {activeLiveCity.properties.name}
                </h3>
                <p className="truncate text-caption text-fg-3">
                  {activeLiveCity.properties.province} · {activeLiveCity.properties.community}
                  {isNum(activeLiveCity.properties.elevation)
                    ? ` · ${formatInteger(Math.round(activeLiveCity.properties.elevation))} m`
                    : ''}
                </p>
              </div>
              <button
                type="button"
                onClick={() => setActiveLiveCity(null)}
                aria-label={`Cerrar ${activeLiveCity.properties.name}`}
                className="-mr-1 -mt-1 inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-control text-fg-3 hover:bg-panel-2 hover:text-fg pointer-coarse:h-11 pointer-coarse:w-11"
              >
                <X aria-hidden="true" className="h-3.5 w-3.5" />
              </button>
            </div>

            <div className="mt-2 flex items-baseline justify-between gap-2 border-t border-line pt-2">
              <span className="nums text-numeric font-semibold text-fg">
                {formatTemperature(activeLiveCity.properties.temperature, units)}
              </span>
              <span className="truncate text-caption text-fg-2">
                {describeWeather(activeLiveCity.properties.weather_code, 1).label}
              </span>
            </div>

            <dl className="mt-2 grid grid-cols-2 gap-x-3 gap-y-1.5 border-t border-line pt-2 text-caption">
              <div>
                <dt className="text-fg-3">Sensación</dt>
                <dd className="nums font-medium text-fg">
                  {formatTemperature(activeLiveCity.properties.apparent_temperature, units)}
                </dd>
              </div>
              <div>
                <dt className="text-fg-3">Lluvia</dt>
                <dd className="nums font-medium text-fg">
                  {formatPrecipitation(
                    activeLiveCity.properties.precipitation ?? activeLiveCity.properties.rain,
                    units,
                  )}
                </dd>
              </div>
              <div>
                <dt className="text-fg-3">Humedad</dt>
                <dd className="nums font-medium text-fg">
                  {formatPercent(activeLiveCity.properties.humidity, 0)}
                </dd>
              </div>
              <div>
                <dt className="text-fg-3">Viento</dt>
                <dd className="nums font-medium text-fg">
                  {formatWind(activeLiveCity.properties.wind_speed, units)}
                  {isNum(activeLiveCity.properties.wind_direction)
                    ? ` ${compassPoint(activeLiveCity.properties.wind_direction)}`
                    : ''}
                </dd>
              </div>
              <div>
                <dt className="text-fg-3">Presión</dt>
                <dd className="nums font-medium text-fg">
                  {formatPressure(activeLiveCity.properties.pressure, units)}
                </dd>
              </div>
              <div>
                <dt className="text-fg-3">Nubosidad</dt>
                <dd className="nums font-medium text-fg">
                  {formatPercent(activeLiveCity.properties.cloud_cover, 0)}
                </dd>
              </div>
            </dl>

            {activeLiveCity.properties.observed_at ? (
              <p className="mt-2 border-t border-line pt-1.5 text-caption text-fg-3">
                Actualizado {formatRelative(activeLiveCity.properties.observed_at, 'es-ES', 'short')} · Red España en vivo
              </p>
            ) : null}
          </div>
        ) : null}

        {/* Detachable & draggable station inspector card (Temp + Rain ML forecasts). */}
        {activeFeature ? (
          <StationPopup
            station={activeFeature.properties}
            units={units}
            containerRef={popupRef}
            detached={popupDetached}
            onDetach={() => setPopupDetached(true)}
            onReanchor={reanchorPopup}
            onClose={closePopup}
            onOpenStation={onSelect}
          />
        ) : null}

        {/* Non-overlapping bottom dock clearing MapScaleBar, MapStudioDock, NavigationControl & attribution. */}
        {mlSkillVisible || mlRainVisible || radarVisible ? (
          <div
            data-map-bottom-dock=""
            className="pointer-events-none absolute bottom-[5.25rem] left-3 right-3 z-10 flex flex-col items-center gap-1.5 md:bottom-12 md:left-[18.5rem] md:right-14 md:group-data-[layers-open=true]/map:left-[21rem]"
          >
            {mlSkillVisible || mlRainVisible ? (
              <MlHorizonControls
                horizon={mlHorizon}
                onHorizonChange={setMlHorizon}
                mode={mlMode}
                onModeChange={setMlMode}
                surface={mlRainVisible && !mlSkillVisible ? 'ml-rain' : 'ml-skill'}
                status={mlData.status}
                anyStale={mlData.anyStale}
                activeModelLabel={mlData.activeModelLabel}
                isDark={effectiveDark}
                className="pointer-events-auto max-w-full"
              />
            ) : null}

            {radarVisible ? (
              <RadarControls
                frames={radar.frames}
                index={radar.index}
                onIndex={radar.setIndex}
                playing={radar.playing}
                onTogglePlay={radar.togglePlay}
                speed={radar.speed}
                onCycleSpeed={radar.cycleSpeed}
                reducedMotion={effectiveMotion !== 'full'}
                className="pointer-events-auto"
              />
            ) : null}
          </div>
        ) : null}
      </div>
    </div>
  )
})
