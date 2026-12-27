import { QueryClient } from '@tanstack/react-query'

import { CACHE_RETENTION, DEFAULT_STALE_TIME } from '@/api/cache'
import { ApiError } from '@/api/client'

export const TRANSIENT_MAX_RETRIES = 3

/**
 * Retry transient cold-start/network/gateway errors up to 3 times while
 * failing fast on deterministic 4xx client errors (400/401/403/404/422).
 */
export function shouldRetryQuery(failureCount: number, error: unknown): boolean {
  if (failureCount >= TRANSIENT_MAX_RETRIES) return false
  if (typeof ApiError === 'function' && error instanceof ApiError) {
    return error.isTransient
  }
  return true
}

/** Exponential backoff across the 3 retry attempts: 2 s, 4 s, 8 s. */
export function transientRetryDelay(attemptIndex: number): number {
  return Math.min(2_000 * 2 ** attemptIndex, 8_000)
}

/**
 * The app's single query cache.
 *
 * Finding 15: the poll is the only refresh path, so the moment the viewer comes
 * back to the tab is when re-reading is worth paying for. React Query only
 * refetches queries that are already stale, so both the per-endpoint windows
 * (`api/cache.ts`) and the retention below keep a route swap from re-requesting
 * data that has not changed.
 */
export function createQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: {
        refetchOnWindowFocus: true,
        staleTime: DEFAULT_STALE_TIME,
        gcTime: CACHE_RETENTION,
        retry: shouldRetryQuery,
        retryDelay: transientRetryDelay,
      },
    },
  })
}
