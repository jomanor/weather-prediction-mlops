import { describe, expect, it } from 'vitest'

import { CACHE_RETENTION, DEFAULT_STALE_TIME, FRESHNESS } from '@/api/cache'
import { createQueryClient } from '@/app/queryClient'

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
  it('refetches stale queries when the window regains focus', () => {
    const defaults = createQueryClient().getDefaultOptions().queries
    expect(defaults?.refetchOnWindowFocus).toBe(true)
    expect(defaults?.staleTime).toBe(DEFAULT_STALE_TIME)
    expect(defaults?.gcTime).toBe(CACHE_RETENTION)
    expect(defaults?.retry).toBe(1)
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
