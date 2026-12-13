import { queryKeys, useApiQuery } from '@/api/queries'
import { FRESHNESS } from '@/api/cache'
import { benchmarkSchema, modelsResponseSchema } from '@/api/schemas'

/** Sistema-scoped queries: the model registry and the AEMET benchmark. */

/**
 * Registry of trained artefacts served by `/api/models`.
 *
 * `?slim=1` is the list payload: the per-slice diagnostics block (84 % of the
 * full document at 75 artefacts) is replaced by `drift_psi_max`, the only
 * diagnostic any row draws. Nothing on this surface opens a slice view, so the
 * full document is not requested here.
 */
export const useModels = () =>
  useApiQuery(queryKeys.models, '/models?slim=1', modelsResponseSchema, {
    staleTime: FRESHNESS.pipeline,
  })

/**
 * The same registry with its stored slice diagnostics (`by_city`,
 * `by_hour_of_day`). Only the read-only what-if explorer needs the slices; the
 * list view keeps the slim payload. Separate cache key, same freshness window.
 */
export const useModelsFull = () =>
  useApiQuery([...queryKeys.models, 'full'], '/models', modelsResponseSchema, {
    staleTime: FRESHNESS.pipeline,
  })

/** Per-city observed/model/AEMET series and metrics. */
export const useBenchmark = (city: string, hours = 24) =>
  useApiQuery(
    queryKeys.benchmark(city, hours),
    `/benchmark/${encodeURIComponent(city)}?hours=${hours}`,
    benchmarkSchema,
    { enabled: Boolean(city), staleTime: FRESHNESS.pipeline },
  )
