import { z } from 'zod'

import { queryKeys, useApiQuery } from '@/api/queries'
import { FRESHNESS } from '@/api/cache'
import { predictionSchema } from '@/api/schemas'

/** Station-scoped prediction query; the observation series is shared (`api/queries`). */

/** Contract 2: M2 prediction horizons, mirrored by the backend config. */
export const PREDICTION_HORIZONS = [1, 3, 6, 12, 24] as const
export type PredictionHorizon = (typeof PREDICTION_HORIZONS)[number]

/**
 * Contract 2: prediction history for one city, unfiltered by horizon.
 *
 * One query per station: the page derives the latest run, the card row for the
 * selected horizon and the chart curve from the same window. Filtering by
 * horizon here would return at most one model point per inference run, i.e. a
 * point cloud instead of a forecast curve.
 */
export const usePredictions = (city: string, limit = 200) =>
  useApiQuery(
    queryKeys.predictions(city, limit),
    `/predictions/${encodeURIComponent(city)}?limit=${limit}`,
    z.array(predictionSchema),
    {
      enabled: Boolean(city),
      allowNotFound: true,
      staleTime: FRESHNESS.pipeline,
    },
  )
