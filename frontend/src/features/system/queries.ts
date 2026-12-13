import { queryKeys, useApiQuery } from '@/api/queries'
import { FRESHNESS } from '@/api/cache'
import { benchmarkSchema, modelsResponseSchema } from '@/api/schemas'

/** Sistema-scoped queries: the model registry and the AEMET benchmark. */

/** Registry of trained artefacts served by `/api/models`. */
export const useModels = () =>
  useApiQuery(queryKeys.models, '/models', modelsResponseSchema, {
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
