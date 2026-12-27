import { queryKeys, useApiQuery, useApiQueryWithDataAge } from '@/api/queries'
import { FRESHNESS } from '@/api/cache'
import { stationCollectionSchema, stationsResponseSchema } from '@/api/schemas'

/**
 * Resumen queries: the national station list and the bulk map layer.
 *
 * Reading only. The registry writes (`POST /cities`, `DELETE /cities/{name}`)
 * are gated on the backend, so the UI does not offer them; `/geo/search` lost
 * its only consumer with the city manager.
 */

export const useStations = () =>
  useApiQueryWithDataAge(queryKeys.stations, '/weather/current', stationsResponseSchema, {
    staleTime: FRESHNESS.currentWeather,
    /* The one surface that must stay live: the observation table and its
       freshness line poll at the ingest cadence while Resumen is mounted. */
    refetchInterval: FRESHNESS.currentWeather,
    snapshotKey: 'stations',
  })

/** Bulk GeoJSON for the clustered map layer (Batch 2 endpoint). */
export const useMapStations = () =>
  useApiQuery(queryKeys.mapStations, '/map/stations', stationCollectionSchema, {
    staleTime: FRESHNESS.currentWeather,
    refetchInterval: FRESHNESS.currentWeather,
    snapshotKey: 'map-stations',
  })
