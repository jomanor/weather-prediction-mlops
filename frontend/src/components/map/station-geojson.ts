import type { Feature, FeatureCollection, Point } from 'geojson'
import type { GeoJSONSourceSpecification } from 'maplibre-gl'

import type { StationCollection, StationFeature } from '@/api/schemas'
import { weatherIconName } from '@/lib/weather'

/**
 * Optional additive fields served by enriched `GET /api/v1/map/stations` or
 * merged client-side from `/predictions/latest`, `/benchmark` and `/weather/current`.
 */
export interface StationEnrichment {
  pressure?: number | null
  pressure_delta_3h?: number | null
  cloud_cover?: number | null
  predicted_temperature?: number | null
  predicted_rain?: number | null
  temp_lower?: number | null
  temp_upper?: number | null
  prediction_delta?: number | null
  prediction_horizon?: number | null
  prediction_stale?: boolean | null
  model_name?: string | null
  model_version?: string | null
  model_mae?: number | null
  aemet_mae?: number | null
}

export type StationEnrichmentMap = ReadonlyMap<string, StationEnrichment>

export interface StationProperties {
  city: string
  temperature: number | null
  apparent_temperature: number | null
  relative_humidity: number | null
  wind_speed: number | null
  wind_direction: number | null
  precipitation: number | null
  weather_code: number | null
  /** Per-station day/night flag; `null` when the API cannot tell. */
  is_day: number | null
  observed_at: string
  /** Derived client-side: SDF image suffix (`sun`, `rain`, …). */
  weather_icon: string
  /** Additive meteorological & MLOps spatial diagnostic fields. */
  pressure: number | null
  pressure_delta_3h: number | null
  cloud_cover: number | null
  predicted_temperature: number | null
  predicted_rain: number | null
  temp_lower: number | null
  temp_upper: number | null
  prediction_delta: number | null
  prediction_horizon: number | null
  prediction_stale: boolean
  model_name: string | null
  model_version: string | null
  /** 80 % conformal interval width (`temp_upper - temp_lower`) for GPU halo rings. */
  interval_width: number | null
  model_mae: number | null
  aemet_mae: number | null
  /** `model_mae - aemet_mae` (negative means ML model beats AEMET). */
  mae_delta: number | null
}

export type StationFeatureCollection = FeatureCollection<Point, StationProperties>

/** One place for the clustering contract, shared by the map and its tests. */
export const STATION_CLUSTER_SOURCE = {
  cluster: true,
  clusterRadius: 44,
  clusterMaxZoom: 9,
  /** Stable string feature ID so MapLibre GPU `feature-state` hover works with 0 re-renders. */
  promoteId: 'city',
} as const

export function stationSourceSpec(
  data: StationFeatureCollection,
): GeoJSONSourceSpecification {
  return { type: 'geojson', data, ...STATION_CLUSTER_SOURCE }
}

function readNum(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

function readStr(value: unknown): string | null {
  return typeof value === 'string' && value.length > 0 ? value : null
}

/**
 * Maps the `GET /api/map/stations` contract onto the GeoJSON the cluster source
 * consumes, adding the weather-icon key and merging additive pressure / ML
 * prediction / benchmark fields cleanly.
 */
export function toStationGeoJSON(
  collection: StationCollection | null,
  enrichment?: StationEnrichmentMap,
): StationFeatureCollection {
  return {
    type: 'FeatureCollection',
    features: (collection?.features ?? []).map((feature) => toFeature(feature, enrichment)),
  }
}

function toFeature(
  feature: StationFeature,
  enrichment?: StationEnrichmentMap,
): Feature<Point, StationProperties> {
  const properties = feature.properties
  /* Read optional backend-enriched fields safely regardless of schema version. */
  const raw = properties as unknown as Record<string, unknown>
  const extra = enrichment?.get(properties.city)

  const pressure = extra?.pressure ?? readNum(raw.pressure)
  const pressure_delta_3h =
    extra?.pressure_delta_3h !== undefined ? extra.pressure_delta_3h : readNum(raw.pressure_delta_3h)
  const cloud_cover = extra?.cloud_cover ?? readNum(raw.cloud_cover)
  const predicted_temperature =
    extra?.predicted_temperature !== undefined
      ? extra.predicted_temperature
      : readNum(raw.predicted_temperature)
  const predicted_rain =
    extra?.predicted_rain !== undefined ? extra.predicted_rain : readNum(raw.predicted_rain)
  const temp_lower =
    extra?.temp_lower !== undefined ? extra.temp_lower : readNum(raw.temp_lower)
  const temp_upper =
    extra?.temp_upper !== undefined ? extra.temp_upper : readNum(raw.temp_upper)

  const rawDelta =
    extra?.prediction_delta !== undefined
      ? extra.prediction_delta
      : readNum(raw.prediction_delta)
  const prediction_delta =
    rawDelta !== null
      ? rawDelta
      : predicted_temperature !== null && properties.temperature !== null
        ? predicted_temperature - properties.temperature
        : null

  const prediction_horizon =
    extra?.prediction_horizon !== undefined
      ? extra.prediction_horizon
      : readNum(raw.prediction_horizon)
  const prediction_stale =
    extra?.prediction_stale !== undefined
      ? Boolean(extra.prediction_stale)
      : raw.prediction_stale === true
  const model_name =
    extra?.model_name !== undefined ? extra.model_name : readStr(raw.model_name)
  const model_version =
    extra?.model_version !== undefined ? extra.model_version : readStr(raw.model_version)

  const interval_width =
    temp_lower !== null && temp_upper !== null && temp_upper >= temp_lower
      ? temp_upper - temp_lower
      : null

  const model_mae = extra?.model_mae ?? null
  const aemet_mae = extra?.aemet_mae ?? null
  const mae_delta =
    model_mae !== null && aemet_mae !== null ? model_mae - aemet_mae : null

  return {
    type: 'Feature',
    geometry: { type: 'Point', coordinates: feature.geometry.coordinates },
    properties: {
      ...properties,
      weather_icon: weatherIconName(properties.weather_code, properties.is_day),
      pressure,
      pressure_delta_3h,
      cloud_cover,
      predicted_temperature,
      predicted_rain,
      temp_lower,
      temp_upper,
      prediction_delta,
      prediction_horizon,
      prediction_stale,
      model_name,
      model_version,
      interval_width,
      model_mae,
      aemet_mae,
      mae_delta,
    },
  }
}
