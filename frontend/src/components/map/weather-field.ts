import {
  computeFieldBounds,
  gridCentres,
  supportTaper,
  type FieldBounds,
} from './spatial-field'
import { latToMercatorY, lonToMercatorX } from './wind-advection'
import { toUV } from './wind-field'

/**
 * Spatial atmospheric field builder powering `CloudsGlLayer` and `WeatherFxGlLayer`.
 *
 * Packs real station telemetry (`precipitation`, `cloud_cover`, `weather_code`,
 * `relative_humidity`, `temperature`, `wind_speed`, `wind_direction`, `is_day`)
 * into three tiny RGBA8 `Uint8Array` textures (< 4 KB each), updated only on
 * 5-minute station polls or preview-mode changes (zero per-frame CPU!).
 */

export type WeatherPreviewMode =
  | 'live'
  | 'rain'
  | 'storm'
  | 'mist'
  | 'cloudy'
  | 'snow'
  | 'sunny'

export interface WeatherPreviewOption {
  id: WeatherPreviewMode
  label: string
}

export const WEATHER_PREVIEW_OPTIONS: readonly WeatherPreviewOption[] = [
  { id: 'live', label: 'En vivo' },
  { id: 'rain', label: 'Lluvia' },
  { id: 'storm', label: 'Tormenta' },
  { id: 'mist', label: 'Niebla' },
  { id: 'cloudy', label: 'Nubes' },
  { id: 'snow', label: 'Nieve' },
  { id: 'sunny', label: 'Sol' },
]

export interface WeatherStationSample {
  lat: number
  lon: number
  temperature: number | null
  relative_humidity: number | null
  precipitation: number | null
  cloud_cover: number | null
  weather_code: number | null
  wind_speed: number | null
  wind_direction: number | null
  is_day: number | null
}

export interface WeatherMercBounds {
  x0: number
  yTop: number
  x1: number
  yBot: number
  /** Exact 3-point quadratic Mercator-to-latitude correction term (0 exp/atan in GLSL). */
  latCurveK: number
}

export interface WeatherField {
  bounds: FieldBounds
  mercBounds: WeatherMercBounds
  step: number
  cols: number
  rows: number
  /** RGBA8: R=rain, G=cloudCover, B=mist, A=confidence. */
  texA: Uint8Array
  /** RGBA8: R=sunnySheen, G=snow, B=storm, A=isDay. */
  texB: Uint8Array
  /** RGBA8: R=windU [-60..60] km/h, G=windV [-60..60] km/h, B=0, A=255. */
  windTex: Uint8Array
  stationCount: number
  preview: WeatherPreviewMode
  /** True when at least one supported cell exceeds the 0.04 cloud visibility threshold. */
  hasClouds: boolean
  /** True when at least one supported cell has active sun, mist, rain, snow, or storm FX. */
  hasActiveFx: boolean
  /** True when at least one supported cell has animated FX (rain, mist, snow, or storm). */
  hasAnimatedFx: boolean
}

const DEG2RAD = Math.PI / 180

function mercatorYToLat(y: number): number {
  return (Math.atan(Math.sinh(Math.PI * (1 - 2 * y))) * 180) / Math.PI
}

function computeWeatherMercBounds(bounds: FieldBounds): WeatherMercBounds {
  const x0 = lonToMercatorX(bounds.west)
  const x1 = lonToMercatorX(bounds.east)
  const yTop = latToMercatorY(bounds.north)
  const yBot = latToMercatorY(bounds.south)
  const latMid = mercatorYToLat(0.5 * (yTop + yBot))
  const fvMid = (latMid - bounds.south) / Math.max(bounds.north - bounds.south, 1e-5)
  return { x0, yTop, x1, yBot, latCurveK: 4 * (fvMid - 0.5) }
}

const WEATHER_GRID_STEP = 0.4
const WEATHER_SMOOTHING_DEG = 0.45
const MAX_WEATHER_CELLS = 2400

function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0
  return value < 0 ? 0 : value > 1 ? 1 : value
}

function toByte(value01: number): number {
  return Math.round(clamp01(value01) * 255)
}

function encodeSignedWind(kmh: number): number {
  return toByte((kmh + 60) / 120)
}

/**
 * Physical Magnus-Tetens dew-point temperature (`T_d`, °C) from dry-bulb
 * temperature (°C) and relative humidity (`%`).
 */
export function dewPointC(tempC: number, rhPercent: number): number {
  const rh = Math.max(1, Math.min(100, rhPercent))
  const gamma = Math.log(rh / 100) + (17.625 * tempC) / (243.04 + tempC)
  return (243.04 * gamma) / (17.625 - gamma)
}

/** Fallback cloud cover fraction when `cloud_cover` is absent from the payload. */
function cloudFromWmo(wmo: number | null): number {
  if (wmo === null) return 0.2
  if (wmo === 0) return 0.04
  if (wmo === 1) return 0.22
  if (wmo === 2) return 0.55
  if (wmo === 3) return 0.9
  if (wmo >= 45) return 0.82
  return 0.3
}

function encodeStationChannels(s: WeatherStationSample): {
  rain: number
  cloud: number
  mist: number
  sun: number
  snow: number
  storm: number
  day: number
  u: number
  v: number
} {
  const wmo = s.weather_code
  const precip = s.precipitation ?? 0
  const temp = s.temperature
  const rh = s.relative_humidity
  const windSpeed = s.wind_speed ?? 0

  /* Rain intensity [0..1] combining measured mm/h and WMO code floor. */
  let rain = clamp01(precip / 8)
  if (wmo !== null) {
    if (wmo >= 51 && wmo <= 57) rain = Math.max(rain, 0.25)
    else if ((wmo >= 61 && wmo <= 67) || wmo === 80 || wmo === 81) {
      rain = Math.max(rain, wmo === 65 ? 0.85 : 0.5)
    } else if (wmo === 82 || (wmo >= 95 && wmo <= 99)) {
      rain = Math.max(rain, 0.85)
    }
  }

  /* Cloud cover [0..1] from real station telemetry with WMO fallback. */
  const cloud =
    s.cloud_cover !== null && Number.isFinite(s.cloud_cover)
      ? clamp01(s.cloud_cover / 100)
      : cloudFromWmo(wmo)

  /* Mist / fog [0..1]: WMO 45/48 or physical Magnus-Tetens dew-point spread. */
  let mist = 0
  if (wmo === 45 || wmo === 48) {
    mist = 0.95
  } else if (temp !== null && rh !== null && rh >= 84 && windSpeed < 20) {
    const spread = temp - dewPointC(temp, rh)
    if (spread < 2.8) {
      mist = clamp01((2.8 - spread) / 2.8) * clamp01((rh - 82) / 18) * 0.72
    }
  }

  /* Snow [0..1]: snow WMO codes or freezing precipitation. */
  let snow = 0
  if (wmo === 71 || wmo === 77 || wmo === 85) snow = 0.45
  else if (wmo === 73) snow = 0.7
  else if (wmo === 75 || wmo === 86) snow = 1
  else if (precip > 0 && temp !== null && temp <= 1) {
    snow = Math.max(0.35, clamp01(precip / 4))
  }
  /* If snowing, keep liquid rain suppressed so snowflakes read cleanly. */
  if (snow >= 0.45 && (wmo === 71 || wmo === 73 || wmo === 75 || wmo === 77 || wmo === 85 || wmo === 86)) {
    rain = 0
  }

  /* Thunderstorm [0..1] from WMO 95/96/99. */
  let storm = 0
  if (wmo === 95) storm = 0.65
  else if (wmo === 96) storm = 0.85
  else if (wmo === 99) storm = 1

  const day = s.is_day === 1 ? 1 : 0

  /* Warm clear-day sunny sheen over genuinely sunny daytime stations. */
  const sun =
    day === 1 && precip <= 0 && cloud <= 0.35 && (wmo === 0 || wmo === 1)
      ? clamp01(1 - cloud * 2.2)
      : 0

  let u = 0
  let v = 0
  if (s.wind_speed !== null && s.wind_direction !== null) {
    const [wu, wv] = toUV(s.wind_speed, s.wind_direction)
    u = wu
    v = wv
  }

  return { rain, cloud, mist, sun, snow, storm, day, u, v }
}

/** Deterministic spatial modulation so preview modes feel organic, never flat wallpaper. */
function previewModulation(lat: number, lon: number): number {
  const wave =
    Math.sin(lon * 0.85 + lat * 0.55) * 0.5 +
    Math.cos(lon * 1.4 - lat * 1.15) * 0.5
  return 0.68 + 0.32 * (wave * 0.5 + 0.5)
}

function applyPreviewOverride(
  preview: WeatherPreviewMode,
  lat: number,
  lon: number,
  base: {
    rain: number
    cloud: number
    mist: number
    sun: number
    snow: number
    storm: number
    day: number
    u: number
    v: number
  },
) {
  const m = previewModulation(lat, lon)
  if (preview === 'rain') {
    return {
      ...base,
      rain: clamp01(0.76 * m),
      cloud: clamp01(0.78 + 0.14 * m),
      mist: 0.16,
      sun: 0,
      snow: 0,
      storm: 0,
      u: base.u || 14,
      v: base.v || -6,
    }
  }
  if (preview === 'storm') {
    return {
      ...base,
      rain: clamp01(0.92 * m),
      cloud: clamp01(0.88 + 0.1 * m),
      mist: 0.22,
      sun: 0,
      snow: 0,
      storm: clamp01(0.85 * m),
      u: base.u || 28,
      v: base.v || -14,
    }
  }
  if (preview === 'mist') {
    return {
      ...base,
      rain: 0,
      cloud: clamp01(0.45 * m),
      mist: clamp01(0.88 * m),
      sun: 0,
      snow: 0,
      storm: 0,
      u: 4,
      v: 2,
    }
  }
  if (preview === 'cloudy') {
    return {
      ...base,
      rain: 0,
      cloud: clamp01(0.84 * m),
      mist: 0.08,
      sun: 0,
      snow: 0,
      storm: 0,
      u: base.u || 16,
      v: base.v || 5,
    }
  }
  if (preview === 'snow') {
    return {
      ...base,
      rain: 0,
      cloud: clamp01(0.72 * m),
      mist: 0.2,
      sun: 0,
      snow: clamp01(0.82 * m),
      storm: 0,
      u: base.u || 10,
      v: base.v || -8,
    }
  }
  if (preview === 'sunny') {
    return {
      ...base,
      rain: 0,
      cloud: clamp01(0.14 * m),
      mist: 0,
      sun: clamp01(0.92 * m),
      snow: 0,
      storm: 0,
      day: 1,
    }
  }
  return base
}

/**
 * Interpolates station atmospheric telemetry into 3 compact RGBA8 textures via
 * Barnes objective analysis, tapering cleanly over ocean via support confidence.
 */
export function buildWeatherField(
  stations: readonly WeatherStationSample[],
  preview: WeatherPreviewMode = 'live',
): WeatherField {
  const usable = stations.filter(
    (s) => Number.isFinite(s.lat) && Number.isFinite(s.lon),
  )

  const bounds = computeFieldBounds(usable)
  const mercBounds = computeWeatherMercBounds(bounds)
  const spanLon = Math.max(0.5, bounds.east - bounds.west)
  const spanLat = Math.max(0.5, bounds.north - bounds.south)
  const adaptiveStep = Math.max(
    WEATHER_GRID_STEP,
    Math.sqrt((spanLon * spanLat) / MAX_WEATHER_CELLS),
  )
  const step = Math.round(adaptiveStep * 100) / 100

  const { cols, rows, lat, lon } = gridCentres(bounds, step)
  const count = cols * rows
  const texA = new Uint8Array(count * 4)
  const texB = new Uint8Array(count * 4)
  const windTex = new Uint8Array(count * 4)

  if (usable.length === 0) {
    /* Fill neutral wind (0,0 -> 128,128) so shaders never read bias. */
    for (let i = 0; i < count; i += 1) {
      windTex[i * 4] = 128
      windTex[i * 4 + 1] = 128
      windTex[i * 4 + 3] = 255
    }
    return {
      bounds,
      mercBounds,
      step,
      cols,
      rows,
      texA,
      texB,
      windTex,
      stationCount: 0,
      preview,
      hasClouds: false,
      hasActiveFx: false,
      hasAnimatedFx: false,
    }
  }

  /* Pack station coordinates & channels into flat typed arrays for tight inner loops. */
  const n = usable.length
  const sLat = new Float64Array(n)
  const sLon = new Float64Array(n)
  const sRain = new Float64Array(n)
  const sCloud = new Float64Array(n)
  const sMist = new Float64Array(n)
  const sSun = new Float64Array(n)
  const sSnow = new Float64Array(n)
  const sStorm = new Float64Array(n)
  const sDay = new Float64Array(n)
  const sU = new Float64Array(n)
  const sV = new Float64Array(n)

  for (let i = 0; i < n; i += 1) {
    const s = usable[i]
    const e = encodeStationChannels(s)
    sLat[i] = s.lat
    sLon[i] = s.lon
    sRain[i] = e.rain
    sCloud[i] = e.cloud
    sMist[i] = e.mist
    sSun[i] = e.sun
    sSnow[i] = e.snow
    sStorm[i] = e.storm
    sDay[i] = e.day
    sU[i] = e.u
    sV[i] = e.v
  }

  const smoothSq = WEATHER_SMOOTHING_DEG * WEATHER_SMOOTHING_DEG
  const isLive = preview === 'live'
  const baseScratch = {
    rain: 0,
    cloud: 0,
    mist: 0,
    sun: 0,
    snow: 0,
    storm: 0,
    day: 0,
    u: 0,
    v: 0,
  }

  let hasClouds = false
  let hasActiveFx = false
  let hasAnimatedFx = false

  for (let r = 0; r < rows; r += 1) {
    const cellLat = lat[r]
    const cosLat = Math.cos(cellLat * DEG2RAD)
    const rowOffset = r * cols
    for (let c = 0; c < cols; c += 1) {
      const cellLon = lon[c]
      const index = rowOffset + c
      let wSum = 0
      let rain = 0
      let cloud = 0
      let mist = 0
      let sun = 0
      let snow = 0
      let storm = 0
      let day = 0
      let u = 0
      let v = 0
      let nearestSq = Infinity

      for (let i = 0; i < n; i += 1) {
        const dLat = sLat[i] - cellLat
        const dLon = (sLon[i] - cellLon) * cosLat
        const dSq = dLat * dLat + dLon * dLon
        if (dSq < nearestSq) nearestSq = dSq
        const w = 1 / (dSq + smoothSq)
        wSum += w
        rain += sRain[i] * w
        cloud += sCloud[i] * w
        mist += sMist[i] * w
        sun += sSun[i] * w
        snow += sSnow[i] * w
        storm += sStorm[i] * w
        day += sDay[i] * w
        u += sU[i] * w
        v += sV[i] * w
      }

      const conf = supportTaper(Math.sqrt(nearestSq))
      const inv = wSum > 0 ? 1 / wSum : 0
      let fRain = rain * inv
      let fCloud = cloud * inv
      let fMist = mist * inv
      let fSun = sun * inv
      let fSnow = snow * inv
      let fStorm = storm * inv
      let fDay = day * inv
      let fU = u * inv
      let fV = v * inv

      if (!isLive) {
        baseScratch.rain = fRain
        baseScratch.cloud = fCloud
        baseScratch.mist = fMist
        baseScratch.sun = fSun
        baseScratch.snow = fSnow
        baseScratch.storm = fStorm
        baseScratch.day = fDay
        baseScratch.u = fU
        baseScratch.v = fV
        const final = applyPreviewOverride(preview, cellLat, cellLon, baseScratch)
        fRain = final.rain
        fCloud = final.cloud
        fMist = final.mist
        fSun = final.sun
        fSnow = final.snow
        fStorm = final.storm
        fDay = final.day
        fU = final.u
        fV = final.v
      }

      if (conf > 0.02) {
        if (fCloud >= 0.04) hasClouds = true
        if (fRain > 0.04 || fMist > 0.05 || fSnow > 0.04 || fStorm > 0.12) {
          hasAnimatedFx = true
          hasActiveFx = true
        } else if (fSun > 0.08) {
          hasActiveFx = true
        }
      }

      const off = index * 4
      texA[off] = toByte(fRain)
      texA[off + 1] = toByte(fCloud)
      texA[off + 2] = toByte(fMist)
      texA[off + 3] = toByte(conf)

      texB[off] = toByte(fSun)
      texB[off + 1] = toByte(fSnow)
      texB[off + 2] = toByte(fStorm)
      texB[off + 3] = toByte(fDay)

      windTex[off] = encodeSignedWind(fU)
      windTex[off + 1] = encodeSignedWind(fV)
      windTex[off + 2] = 0
      windTex[off + 3] = 255
    }
  }

  return {
    bounds,
    mercBounds,
    step,
    cols,
    rows,
    texA,
    texB,
    windTex,
    stationCount: usable.length,
    preview,
    hasClouds,
    hasActiveFx,
    hasAnimatedFx,
  }
}
