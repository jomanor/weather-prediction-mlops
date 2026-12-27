import { describe, expect, it } from 'vitest'

import { CACHE_RETENTION, DEFAULT_STALE_TIME, FRESHNESS } from '@/api/cache'
import { ApiError } from '@/api/client'
import { createQueryClient, shouldRetryQuery, transientRetryDelay } from '@/app/queryClient'

/**
 * Finding 15: a poll already runs, and window focus is the human's refetch
 * gesture. The defaults below are what makes a route swap cheap: a remount only
 * refetches once the endpoint's own window has elapsed.
 *
 * `src/test/query-cache.test.tsx` proves the behaviour with the real hooks; this
 * test pins the browser-wide defaults and the cadence constants so an edit
 * cannot silently go back to `staleTime: 0` or shrink the retention.
 */
describe('React Query defaults', () => {
  it('refetches stale queries on focus and retries transient cold-start errors with exponential backoff', () => {
    const defaults = createQueryClient().getDefaultOptions().queries
    expect(defaults?.refetchOnWindowFocus).toBe(true)
    expect(defaults?.staleTime).toBe(DEFAULT_STALE_TIME)
    expect(defaults?.gcTime).toBe(CACHE_RETENTION)
    expect(defaults?.retry).toBe(shouldRetryQuery)
    expect(defaults?.retryDelay).toBe(transientRetryDelay)

    /* Transient cold-start / gateway errors retry 3 times (failureCount 0, 1, 2) then stop. */
    for (const status of [0, 408, 502, 503, 504]) {
      const err = new ApiError('transient', status)
      expect(shouldRetryQuery(0, err), `status ${status} attempt 0`).toBe(true)
      expect(shouldRetryQuery(1, err), `status ${status} attempt 1`).toBe(true)
      expect(shouldRetryQuery(2, err), `status ${status} attempt 2`).toBe(true)
      expect(shouldRetryQuery(3, err), `status ${status} attempt 3`).toBe(false)
    }

    /* Deterministic 4xx client errors fail fast with zero retries. */
    for (const status of [400, 401, 403, 404, 422]) {
      expect(shouldRetryQuery(0, new ApiError('client error', status)), `status ${status}`).toBe(
        false,
      )
    }

    /* Exponential backoff across 3 retries: 2 s, 4 s, 8 s. */
    expect(transientRetryDelay(0)).toBe(2_000)
    expect(transientRetryDelay(1)).toBe(4_000)
    expect(transientRetryDelay(2)).toBe(8_000)
    expect(transientRetryDelay(3)).toBe(8_000)
  })

  it('keeps a short fallback while every endpoint declares its writer cadence', () => {
    expect(DEFAULT_STALE_TIME).toBe(60_000)
    expect(FRESHNESS).toEqual({
      currentWeather: 15 * 60_000,
      series: 5 * 60_000,
      quality: 5 * 60_000,
      pipeline: 60 * 60_000,
      registry: 30 * 60_000,
    })
    /* Inactive data must outlive the longest stale window, or a route swap
       would evict and refetch something that never became stale. */
    expect(CACHE_RETENTION).toBeGreaterThanOrEqual(FRESHNESS.pipeline)
  })
})
