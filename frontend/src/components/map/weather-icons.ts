import type maplibregl from 'maplibre-gl'

import type { WeatherIconName } from '@/lib/weather'

import { AIRCRAFT_TRIANGLE_IMAGE } from './aircraft'

/**
 * Pure static SVG rasteriser for MapLibre SDF station and aircraft icons.
 *
 * Uses the exact Lucide v0.474.0 path geometry without importing
 * `react-dom/server` (`renderToStaticMarkup`), saving ~230 kB raw (~73 kB gz)
 * from the lazy `StationMap` bundle.
 */

export const WEATHER_IMAGE_PREFIX = 'meteoml-wc-'

const ICON_PX = 64
const PIXEL_RATIO = 2

const SVG_OPEN =
  '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#ffffff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
const SVG_CLOSE = '</svg>'

/** Exact Lucide weather primitives matching `WEATHER_ICONS` in `lib/weather.ts`. */
export const WEATHER_SVG_BODIES: Record<WeatherIconName, string> = {
  sun:
    '<circle cx="12" cy="12" r="4"/>' +
    '<path d="M12 2v2"/><path d="M12 20v2"/>' +
    '<path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/>' +
    '<path d="M2 12h2"/><path d="M20 12h2"/>' +
    '<path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/>',
  'cloud-sun':
    '<path d="M12 2v2"/><path d="m4.93 4.93 1.41 1.41"/>' +
    '<path d="M20 12h2"/><path d="m19.07 4.93-1.41 1.41"/>' +
    '<path d="M15.947 12.65a4 4 0 0 0-5.925-4.128"/>' +
    '<path d="M13 22H7a5 5 0 1 1 4.9-6H13a3 3 0 0 1 0 6Z"/>',
  cloud: '<path d="M17.5 19H9a7 7 0 1 1 6.71-9h1.79a4.5 4.5 0 1 1 0 9Z"/>',
  fog:
    '<path d="M4 14.899A7 7 0 1 1 15.71 8h1.79a4.5 4.5 0 0 1 2.5 8.242"/>' +
    '<path d="M16 17H7"/><path d="M17 21H9"/>',
  drizzle:
    '<path d="M4 14.899A7 7 0 1 1 15.71 8h1.79a4.5 4.5 0 0 1 2.5 8.242"/>' +
    '<path d="M8 19v1"/><path d="M8 14v1"/>' +
    '<path d="M16 19v1"/><path d="M16 14v1"/>' +
    '<path d="M12 21v1"/><path d="M12 16v1"/>',
  rain:
    '<path d="M4 14.899A7 7 0 1 1 15.71 8h1.79a4.5 4.5 0 0 1 2.5 8.242"/>' +
    '<path d="M16 14v6"/><path d="M8 14v6"/><path d="M12 16v6"/>',
  snow:
    '<path d="M4 14.899A7 7 0 1 1 15.71 8h1.79a4.5 4.5 0 0 1 2.5 8.242"/>' +
    '<path d="M8 15h.01"/><path d="M8 19h.01"/>' +
    '<path d="M12 17h.01"/><path d="M12 21h.01"/>' +
    '<path d="M16 15h.01"/><path d="M16 19h.01"/>',
  storm:
    '<path d="M6 16.326A7 7 0 1 1 15.71 8h1.79a4.5 4.5 0 0 1 .5 8.973"/>' +
    '<path d="m13 12-3 5h4l-3 5"/>',
  moon: '<path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/>',
  'moon-star':
    '<path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9"/>' +
    '<path d="M20 3v4"/><path d="M22 5h-4"/>',
  'cloud-moon':
    '<path d="M10.188 8.5A6 6 0 0 1 16 4a1 1 0 0 0 6 6 6 6 0 0 1-3 5.197"/>' +
    '<path d="M13 16a3 3 0 1 1 0 6H7a5 5 0 1 1 4.9-6Z"/>',
}

/** True north-aligned aviation chevron so `icon-rotate: heading` points accurately. */
const AIRCRAFT_SVG_BODY = '<polygon points="12 2 19.5 20.5 12 16.5 4.5 20.5 12 2" fill="#ffffff"/>'

export function buildSvgDataUrl(body: string): string {
  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(`${SVG_OPEN}${body}${SVG_CLOSE}`)}`
}

export function weatherIconDataUrl(name: WeatherIconName): string {
  return buildSvgDataUrl(WEATHER_SVG_BODIES[name])
}

export function aircraftIconDataUrl(): string {
  return buildSvgDataUrl(AIRCRAFT_SVG_BODY)
}

const imageDataCache = new Map<string, ImageData>()
const inflightRaster = new Map<string, Promise<ImageData>>()

function rasterise(source: string): Promise<ImageData> {
  return new Promise((resolve, reject) => {
    const image = new Image()
    image.onload = () => {
      const canvas = document.createElement('canvas')
      canvas.width = ICON_PX
      canvas.height = ICON_PX
      const context = canvas.getContext('2d')
      if (!context) {
        reject(new Error('2d context unavailable'))
        return
      }
      context.clearRect(0, 0, ICON_PX, ICON_PX)
      context.drawImage(image, 0, 0, ICON_PX, ICON_PX)
      resolve(context.getImageData(0, 0, ICON_PX, ICON_PX))
    }
    image.onerror = () => reject(new Error('icon failed to load'))
    image.src = source
  })
}

function getOrRasterise(id: string, dataUrl: string): Promise<ImageData> {
  const cached = imageDataCache.get(id)
  if (cached) return Promise.resolve(cached)
  const pending = inflightRaster.get(id)
  if (pending) return pending
  const job = rasterise(dataUrl)
    .then((data) => {
      imageDataCache.set(id, data)
      return data
    })
    .finally(() => {
      inflightRaster.delete(id)
    })
  inflightRaster.set(id, job)
  return job
}

async function addSdfImage(map: maplibregl.Map, id: string, dataUrl: string): Promise<void> {
  const data = await getOrRasterise(id, dataUrl)
  if (!map.hasImage(id)) map.addImage(id, data, { sdf: true, pixelRatio: PIXEL_RATIO })
}

const WEATHER_ICON_NAMES = Object.keys(WEATHER_SVG_BODIES) as WeatherIconName[]

/**
 * Adds every weather glyph plus the north-aligned aircraft chevron as MapLibre
 * SDF images. Caches rasterized `ImageData` across basemap style swaps and
 * returns immediately when every icon is already registered on `map`.
 */
export function ensureMapIcons(map: maplibregl.Map): Promise<void> {
  let jobs: Array<Promise<void>> | null = null

  const ensureOne = (id: string, dataUrl: string) => {
    if (map.hasImage(id)) return
    const cached = imageDataCache.get(id)
    if (cached) {
      map.addImage(id, cached, { sdf: true, pixelRatio: PIXEL_RATIO })
      return
    }
    if (!jobs) jobs = []
    jobs.push(addSdfImage(map, id, dataUrl).catch(() => {}))
  }

  for (let i = 0; i < WEATHER_ICON_NAMES.length; i += 1) {
    const name = WEATHER_ICON_NAMES[i]
    ensureOne(`${WEATHER_IMAGE_PREFIX}${name}`, weatherIconDataUrl(name))
  }
  ensureOne(AIRCRAFT_TRIANGLE_IMAGE, aircraftIconDataUrl())

  return jobs ? Promise.all(jobs).then(() => undefined) : Promise.resolve()
}
