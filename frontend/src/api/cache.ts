import type { z } from 'zod'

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
const HOUR = 60 * MINUTE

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

/** Zero-dependency `localStorage` warm snapshots for instant first paint on cold starts. */
export const WARM_SNAPSHOT_PREFIX = 'meteoml.snap.v1.'
export const WARM_SNAPSHOT_VERSION = 1
export const WARM_SNAPSHOT_MAX_AGE_MS = 24 * HOUR

export interface WarmSnapshot<T> {
  data: T
  updatedAt: number
}

/**
 * Read and schema-validate a persisted warm snapshot. Corrupt, version-mismatched,
 * schema-incompatible, or expired snapshots degrade cleanly to `null`.
 */
export function readWarmSnapshot<T>(
  key: string,
  schema: z.ZodType<T, z.ZodTypeDef, unknown>,
  maxAgeMs = WARM_SNAPSHOT_MAX_AGE_MS,
): WarmSnapshot<T> | null {
  const storageKey = `${WARM_SNAPSHOT_PREFIX}${key}`
  let raw: string | null
  try {
    raw = localStorage.getItem(storageKey)
  } catch {
    return null
  }
  if (!raw) return null

  let parsed: unknown
  try {
    parsed = JSON.parse(raw)
  } catch {
    removeWarmSnapshot(storageKey)
    return null
  }
  if (!parsed || typeof parsed !== 'object') {
    removeWarmSnapshot(storageKey)
    return null
  }

  const record = parsed as Record<string, unknown>
  const updatedAt = record.updatedAt
  const now = Date.now()
  if (
    record.version !== WARM_SNAPSHOT_VERSION ||
    typeof updatedAt !== 'number' ||
    !Number.isFinite(updatedAt) ||
    now - updatedAt > maxAgeMs ||
    updatedAt > now + MINUTE
  ) {
    removeWarmSnapshot(storageKey)
    return null
  }

  const validated = schema.safeParse(record.data)
  if (!validated.success) {
    removeWarmSnapshot(storageKey)
    return null
  }
  return { data: validated.data, updatedAt }
}

/** Persist a validated warm snapshot in `localStorage`, ignoring quota/private-mode errors. */
export function writeWarmSnapshot<T>(
  key: string,
  data: T,
  schema?: z.ZodType<T, z.ZodTypeDef, unknown>,
): void {
  if (data === null || data === undefined) return
  if (schema && !schema.safeParse(data).success) return
  try {
    localStorage.setItem(
      `${WARM_SNAPSHOT_PREFIX}${key}`,
      JSON.stringify({ version: WARM_SNAPSHOT_VERSION, updatedAt: Date.now(), data }),
    )
  } catch {
    /* Private browsing / quota exceeded: in-memory query cache still serves the session. */
  }
}

function removeWarmSnapshot(storageKey: string): void {
  try {
    localStorage.removeItem(storageKey)
  } catch {
    /* Ignore storage errors. */
  }
}

export function clearWarmSnapshots(): void {
  try {
    const keys: string[] = []
    for (let i = 0; i < localStorage.length; i += 1) {
      const name = localStorage.key(i)
      if (name?.startsWith(WARM_SNAPSHOT_PREFIX)) keys.push(name)
    }
    for (const name of keys) localStorage.removeItem(name)
  } catch {
    /* Ignore storage errors. */
  }
}
