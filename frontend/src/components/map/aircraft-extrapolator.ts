import type { Feature, FeatureCollection, LineString, Point } from 'geojson'

import type { Aircraft, AircraftCollection } from '@/api/schemas'

import type { AircraftFeatureCollection, AircraftProperties } from './aircraft'

/**
 * Pure dead-reckoning aircraft kinematics & 30-second trailing wake generator.
 *
 * OpenSky's anonymous rate limit caps polling to once per 60 s. Between polls,
 * airborne aircraft glide smoothly along their reported true track and ground
 * speed (clamped to `MAX_EXTRAPOLATION_SECONDS = 65` so stale snapshots never
 * drift off the continent), with a subtle 30 s wake vector behind each plane.
 */

export const MAX_EXTRAPOLATION_SECONDS = 65
export const DEFAULT_WAKE_SECONDS = 30
const METRES_PER_DEG_LAT = 111_320

export interface AircraftTrailProperties {
  icao24: string
}

export type AircraftTrailCollection = FeatureCollection<LineString, AircraftTrailProperties>

/** Advance one aircraft by `dtSeconds` along its true heading (`0° = north, 90° = east`). */
export function extrapolatePosition(
  aircraft: Aircraft,
  dtSeconds: number,
): [number, number] {
  if (
    aircraft.on_ground ||
    !Number.isFinite(dtSeconds) ||
    dtSeconds === 0 ||
    aircraft.velocity_ms === null ||
    aircraft.heading === null ||
    !Number.isFinite(aircraft.velocity_ms) ||
    !Number.isFinite(aircraft.heading) ||
    aircraft.velocity_ms <= 0
  ) {
    return [aircraft.lon, aircraft.lat]
  }

  const rad = (aircraft.heading * Math.PI) / 180
  const latRad = (aircraft.lat * Math.PI) / 180
  const cosLat = Math.max(0.15, Math.cos(latRad))
  const distance = aircraft.velocity_ms * dtSeconds

  const dLat = (distance * Math.cos(rad)) / METRES_PER_DEG_LAT
  const dLon = (distance * Math.sin(rad)) / (METRES_PER_DEG_LAT * cosLat)

  return [aircraft.lon + dLon, Math.max(-85, Math.min(85, aircraft.lat + dLat))]
}

function clampDeltaSeconds(collection: AircraftCollection, nowMs: number, animate: boolean): number {
  if (!animate) return 0
  const snapshotMs = Date.parse(collection.updated_at)
  if (!Number.isFinite(snapshotMs)) return 0
  return Math.max(0, Math.min(MAX_EXTRAPOLATION_SECONDS, (nowMs - snapshotMs) / 1000))
}

/**
 * Extrapolated GeoJSON points and companion 30-second trailing heading wakes
 * computed in a single pass over the OpenSky snapshot.
 */
export function extrapolateAircraftSnapshot(
  collection: AircraftCollection | null,
  nowMs: number,
  animate: boolean,
  wakeSeconds: number = DEFAULT_WAKE_SECONDS,
): { points: AircraftFeatureCollection; trails: AircraftTrailCollection } {
  if (!collection || collection.aircraft.length === 0) {
    return {
      points: { type: 'FeatureCollection', features: [] },
      trails: { type: 'FeatureCollection', features: [] },
    }
  }

  const dtSec = clampDeltaSeconds(collection, nowMs, animate)
  const points: Array<Feature<Point, AircraftProperties>> = []
  const trails: Array<Feature<LineString, AircraftTrailProperties>> = []

  for (const aircraft of collection.aircraft) {
    const [lon, lat] = extrapolatePosition(aircraft, dtSec)
    points.push({
      type: 'Feature',
      geometry: { type: 'Point', coordinates: [lon, lat] },
      properties: {
        icao24: aircraft.icao24,
        callsign: aircraft.callsign,
        altitude_m: aircraft.altitude_m,
        velocity_ms: aircraft.velocity_ms,
        heading: aircraft.heading,
        on_ground: aircraft.on_ground,
      },
    })

    if (
      !aircraft.on_ground &&
      aircraft.velocity_ms !== null &&
      aircraft.velocity_ms > 5 &&
      aircraft.heading !== null &&
      wakeSeconds > 0
    ) {
      const [tailLon, tailLat] = extrapolatePosition(
        { ...aircraft, lon, lat },
        -wakeSeconds,
      )
      trails.push({
        type: 'Feature',
        geometry: {
          type: 'LineString',
          coordinates: [
            [tailLon, tailLat],
            [lon, lat],
          ],
        },
        properties: { icao24: aircraft.icao24 },
      })
    }
  }

  return {
    points: { type: 'FeatureCollection', features: points },
    trails: { type: 'FeatureCollection', features: trails },
  }
}
