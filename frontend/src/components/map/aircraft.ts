import type { Feature, FeatureCollection, Point } from 'geojson'
import { useEffect, useRef, useState } from 'react'

import { apiGet } from '@/api/client'
import {
  aircraftCollectionSchema,
  type Aircraft,
  type AircraftCollection,
} from '@/api/schemas'

/**
 * Real-time aircraft overlay, proxied by `GET /api/map/aircraft`.
 *
 * OpenSky's anonymous budget (400 credits/day, 10 s state resolution) is why
 * this polls slowly: the layer is off by default and, while enabled, reads one
 * rounded viewport every 60 s — the same window the server caches. A viewport
 * wider than 10° on either axis is not fetched at all; the API rejects it, and
 * a continent-sized triangle soup would not be legible anyway.
 */

/** Same window as the server-side TTL: a faster poll could only hit the cache. */
export const AIRCRAFT_POLL_MS = 60_000
export const MAX_VIEWPORT_SPAN_DEGREES = 10
export const AIRCRAFT_TRIANGLE_IMAGE = 'meteoml-aircraft'

export interface MapBoundsLike {
  getWest(): number
  getSouth(): number
  getEast(): number
  getNorth(): number
}

/**
 * The viewport as `minLon,minLat,maxLon,maxLat`, or `null` when it is unknown
 * or wider than the overlay's 10° budget on either axis. One decimal matches
 * the backend's cache key.
 */
export function viewportBbox(
  bounds: MapBoundsLike | null | undefined,
  maxSpanDegrees: number = MAX_VIEWPORT_SPAN_DEGREES,
): string | null {
  if (!bounds) return null
  const west = bounds.getWest()
  const south = bounds.getSouth()
  const east = bounds.getEast()
  const north = bounds.getNorth()
  if (![west, south, east, north].every(Number.isFinite)) return null
  if (east - west > maxSpanDegrees || north - south > maxSpanDegrees) return null
  const rounded = [west, south, east, north].map((value) => {
    const step = Math.round(value * 10) / 10
    /* `-0.0` would not match the backend's normalised key. */
    return (step === 0 ? 0 : step).toFixed(1)
  })
  /* Rounding must not push a just-under-10° viewport over the server cap. */
  if (Number(rounded[2]) - Number(rounded[0]) > maxSpanDegrees) return null
  if (Number(rounded[3]) - Number(rounded[1]) > maxSpanDegrees) return null
  return rounded.join(',')
}

export interface AircraftProperties {
  icao24: string
  callsign: string | null
  altitude_m: number | null
  velocity_ms: number | null
  heading: number | null
  on_ground: boolean
}

export type AircraftFeatureCollection = FeatureCollection<Point, AircraftProperties>

export function toAircraftGeoJSON(
  collection: AircraftCollection | null,
): AircraftFeatureCollection {
  return {
    type: 'FeatureCollection',
    features: (collection?.aircraft ?? []).map(toFeature),
  }
}

function toFeature(aircraft: Aircraft): Feature<Point, AircraftProperties> {
  return {
    type: 'Feature',
    geometry: { type: 'Point', coordinates: [aircraft.lon, aircraft.lat] },
    properties: {
      icao24: aircraft.icao24,
      callsign: aircraft.callsign,
      altitude_m: aircraft.altitude_m,
      velocity_ms: aircraft.velocity_ms,
      heading: aircraft.heading,
      on_ground: aircraft.on_ground,
    },
  }
}

/** One request; a 503 (OpenSky down or over budget) reaches the caller as ApiError. */
export async function fetchAircraft(
  bbox: string,
  signal?: AbortSignal,
): Promise<AircraftCollection> {
  return apiGet(`/map/aircraft?bbox=${encodeURIComponent(bbox)}`, aircraftCollectionSchema, {
    signal,
  })
}

export type AircraftStatus = 'idle' | 'loading' | 'ready' | 'unavailable' | 'skipped'

export interface AircraftState {
  status: AircraftStatus
  data: AircraftCollection | null
}

/**
 * Polls the viewport every `pollMs` only while `enabled` **and** the tab is
 * visible. Hiding the tab clears the timer and aborts the in-flight request;
 * showing it refetches once and resumes. The loader is injectable so tests
 * never touch the network.
 */
export function useAircraft(
  enabled: boolean,
  getBounds: () => MapBoundsLike | null | undefined,
  load: (bbox: string, signal?: AbortSignal) => Promise<AircraftCollection> = fetchAircraft,
  pollMs: number = AIRCRAFT_POLL_MS,
  /** Bump to refetch at once (e.g. after a zoom into the viewport budget). */
  refreshToken = 0,
): AircraftState {
  const [state, setState] = useState<AircraftState>({ status: 'idle', data: null })
  const loadRef = useRef(load)
  const boundsRef = useRef(getBounds)

  useEffect(() => {
    loadRef.current = load
  }, [load])
  useEffect(() => {
    boundsRef.current = getBounds
  }, [getBounds])

  useEffect(() => {
    if (!enabled) {
      setState({ status: 'idle', data: null })
      return
    }

    let cancelled = false
    let timer: number | undefined
    let controller: AbortController | null = null
    let retry: number | undefined = undefined
    let skips = 0

    const tick = async () => {
      const bbox = viewportBbox(boundsRef.current())
      if (!bbox) {
        /* The map is not ready on the first tick, and a viewport can shrink into
           the 10° budget after a zoom. Waiting a whole poll interval left the
           layer blank for a minute; retry quickly a few times, then fall back to
           the interval so a permanently wide viewport costs one timer a minute. */
        setState({ status: 'skipped', data: null })
        const delay = skips < 3 ? 2_000 : pollMs
        skips += 1
        if (retry === undefined && !cancelled) {
          retry = window.setTimeout(() => {
            retry = undefined
            void tick()
          }, delay)
        }
        return
      }
      skips = 0
      controller?.abort()
      const current = new AbortController()
      controller = current
      setState((previous) =>
        previous.status === 'ready' ? previous : { status: 'loading', data: previous.data },
      )
      try {
        const data = await loadRef.current(bbox, current.signal)
        if (!cancelled) setState({ status: 'ready', data })
      } catch (error) {
        if (cancelled || current.signal.aborted) return
        if (error instanceof DOMException && error.name === 'AbortError') return
        setState({ status: 'unavailable', data: null })
        /* An undeployed endpoint must cost one request, not one a minute: stop
           the timer until the user or a viewport change asks again. */
        if (timer !== undefined) {
          window.clearInterval(timer)
          timer = undefined
        }
      }
    }

    const start = () => {
      if (cancelled || timer !== undefined) return
      void tick()
      timer = window.setInterval(() => {
        void tick()
      }, pollMs)
    }
    const stop = () => {
      if (timer !== undefined) {
        window.clearInterval(timer)
        timer = undefined
      }
      if (retry !== undefined) {
        window.clearTimeout(retry)
        retry = undefined
      }
      controller?.abort()
      controller = null
    }
    const onVisibility = () => {
      if (document.visibilityState === 'visible') start()
      else stop()
    }

    if (document.visibilityState === 'visible') start()
    document.addEventListener('visibilitychange', onVisibility)
    return () => {
      cancelled = true
      stop()
      document.removeEventListener('visibilitychange', onVisibility)
    }
  }, [enabled, pollMs, refreshToken])

  return state
}
