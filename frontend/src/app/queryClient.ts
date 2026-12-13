import { QueryClient } from '@tanstack/react-query'

import { CACHE_RETENTION, DEFAULT_STALE_TIME } from '@/api/cache'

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
        retry: 1,
      },
    },
  })
}
