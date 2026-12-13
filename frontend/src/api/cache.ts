/**
 * How long the client may reuse a response, keyed to the writer that makes it
 * change. Keep these next to the API contract: a reader must never poll faster
 * than the thing that produces the data, and a route swap must not re-request
 * a payload that is still inside its window.
 *
 * Sources of truth:
 * - observations (`/weather/current`, `/map/stations`): the ingest cadence
 *   (`raw_weather` writers; `backend/app/core/cache.py` `CACHE_TTL_LIVE_SECONDS`
 *   is 30 s, so a faster reader only re-reads the same rows);
 * - series (`/weather/series`): the station page's 5 min refresh window;
 * - quality (`/weather/quality`): `CACHE_TTL_AGGREGATE_SECONDS` (300 s) in
 *   `backend/app/core/cache.py`;
 * - pipeline (`/models`, `/analytics/*`, `/predictions/*`): the hourly
 *   inference/rebuild in `.github/workflows/ml-pipeline.yml`;
 * - registry (`/cities`): manual station CRUD, so it changes far less often.
 */
const MINUTE = 60_000

export const FRESHNESS = {
  currentWeather: 15 * MINUTE,
  series: 5 * MINUTE,
  quality: 5 * MINUTE,
  pipeline: 60 * MINUTE,
  registry: 30 * MINUTE,
} as const

/**
 * Inactive queries stay in memory for the longest freshness window, so a trip
 * through another surface does not evict data that is still within `staleTime`.
 */
export const CACHE_RETENTION = FRESHNESS.pipeline

/** Fallback for a query that forgot to declare its own window. */
export const DEFAULT_STALE_TIME = MINUTE
