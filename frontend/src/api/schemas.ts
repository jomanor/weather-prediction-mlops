import { z } from 'zod'

/**
 * Runtime schemas for the backend contract in `docs/api-contract.md`.
 *
 * Parsing is tolerant (missing keys are coerced) but the resulting *types* are
 * strict, so a drifting backend fails loudly instead of rendering `undefined`.
 */

const nullableNumber = z
  .number()
  .nullish()
  .transform((value) => value ?? null)

const nullableString = z
  .string()
  .nullish()
  .transform((value) => value ?? null)

const optionalNullableNumber = z.number().nullish()
const optionalNullableString = z.string().nullish()
const optionalNullableBoolean = z.boolean().nullish()

const isoDate = z.string()

/**
 * Open-Meteo's day/night flag: `1` daytime, `0` night. Additive and nullable —
 * payloads served before the backend deploy omit the key, and any other value
 * is treated as unknown rather than trusted.
 */
const isDayFlag = z
  .number()
  .nullish()
  .transform((value) => (value === 0 || value === 1 ? value : null))

export const currentWeatherSchema = z.object({
  city: z.string(),
  latitude: nullableNumber,
  longitude: nullableNumber,
  temperature: nullableNumber,
  apparent_temperature: nullableNumber,
  humidity: nullableNumber,
  pressure: nullableNumber,
  wind_speed: nullableNumber,
  wind_direction: nullableNumber,
  precipitation: nullableNumber,
  cloud_cover: nullableNumber,
  weather_code: nullableNumber,
  /* Batch 6 (night icons): `is_day` is the per-station flag, never the viewer's
     clock. Missing/absent → null, which `describeWeather` handles. */
  is_day: isDayFlag,
  observed_at: isoDate,
})
export type CurrentWeather = z.infer<typeof currentWeatherSchema>

export const weatherPointSchema = currentWeatherSchema
export type WeatherPoint = z.infer<typeof weatherPointSchema>

export const predictionSchema = z.object({
  city: z.string(),
  source_timestamp: isoDate,
  prediction_timestamp: isoDate,
  horizon_hours: z
    .number()
    .optional()
    .transform((value) => value ?? 1),
  predicted_temperature: nullableNumber,
  predicted_rain: nullableNumber,
  observed_temperature: nullableNumber,
  /* Contract 2: prediction intervals are additive; legacy docs carry null. */
  temp_lower: nullableNumber,
  temp_upper: nullableNumber,
  interval_level: nullableNumber,
  temp_model_name: nullableString,
  temp_model_version: nullableString,
  rain_model_name: nullableString,
  rain_model_version: nullableString,
  /* Batch 5 R6: age of the source observation and a server-side stale flag
     (24 h default). Additive; older payloads omit them. */
  source_age_hours: nullableNumber,
  stale: z
    .boolean()
    .optional()
    .transform((value) => value ?? false),
})
export type Prediction = z.infer<typeof predictionSchema>

export const metricsSchema = z.object({
  mae: nullableNumber,
  rmse: nullableNumber,
  bias: nullableNumber,
  n: z
    .number()
    .optional()
    .transform((value) => value ?? 0),
})
export type Metrics = z.infer<typeof metricsSchema>

export const seriesPointSchema = z.object({
  timestamp: isoDate,
  observed: nullableNumber,
  model: nullableNumber,
  aemet: nullableNumber,
  residual_model: nullableNumber,
  residual_aemet: nullableNumber,
  observed_rain_mm: optionalNullableNumber,
  observed_will_rain: optionalNullableBoolean,
  model_rain_prob: optionalNullableNumber,
})
export type SeriesPoint = z.infer<typeof seriesPointSchema>

export const rainBenchmarkMetricsSchema = z.object({
  n_samples: z
    .number()
    .nullish()
    .transform((value) => value ?? 0),
  rain_events: z
    .number()
    .nullish()
    .transform((value) => value ?? 0),
  prevalence: optionalNullableNumber,
  model_brier: optionalNullableNumber,
  climatology_brier: optionalNullableNumber,
  persistence_brier: optionalNullableNumber,
  brier_skill: optionalNullableNumber,
  hit_rate: optionalNullableNumber,
  recall: optionalNullableNumber,
  false_alarm_rate: optionalNullableNumber,
  mean_predicted_prob: optionalNullableNumber,
  auc_roc: optionalNullableNumber,
})
export type RainBenchmarkMetrics = z.infer<typeof rainBenchmarkMetricsSchema>

export const benchmarkSchema = z.object({
  city: z.string(),
  hours: z.number(),
  generated_at: isoDate,
  aemet: z.object({
    available: z.boolean(),
    error: nullableString,
    issued_at: nullableString,
  }),
  series: z.array(seriesPointSchema),
  metrics: z.object({ model: metricsSchema, aemet: metricsSchema }),
  rain: rainBenchmarkMetricsSchema.nullish(),
})
export type Benchmark = z.infer<typeof benchmarkSchema>

export const benchmarkSummarySchema = z.object({
  generated_at: isoDate,
  aemet_configured: z.boolean(),
  cities: z.array(
    z.object({
      city: z.string(),
      n: z.number(),
      model: metricsSchema,
      aemet: metricsSchema,
      rain: rainBenchmarkMetricsSchema.nullish(),
    }),
  ),
  rain: rainBenchmarkMetricsSchema.nullish(),
})
export type BenchmarkSummary = z.infer<typeof benchmarkSummarySchema>

/**
 * Contract 3: one row of a slice diagnostic. Temperature slices fill
 * `rmse`/`mae`/`bias`; rain slices fill `brier`. The unused keys arrive as
 * `null`, and a slice with no rows is emitted with `n: 0` and null metrics.
 */
export const sliceMetricSchema = z.object({
  label: z.string(),
  n: z
    .number()
    .nullish()
    .transform((value) => value ?? 0),
  rmse: nullableNumber,
  mae: nullableNumber,
  bias: nullableNumber,
  brier: nullableNumber,
})
export type SliceMetric = z.infer<typeof sliceMetricSchema>

/**
 * Contract 3: temporal-test diagnostics. Missing/legacy registry rows send
 * `null` (or omit the key); every bucket then defaults to empty rather than
 * inventing a value. `drift_psi` is per numeric feature and nullable.
 */
export const modelDiagnosticsSchema = z
  .object({
    by_city: z
      .array(sliceMetricSchema)
      .nullish()
      .transform((value) => value ?? []),
    by_hour_of_day: z
      .array(sliceMetricSchema)
      .nullish()
      .transform((value) => value ?? []),
    by_rain_bucket: z
      .array(sliceMetricSchema)
      .nullish()
      .transform((value) => value ?? []),
    drift_psi: z
      .record(z.string(), nullableNumber)
      .nullish()
      .transform((value) => value ?? {}),
  })
  .partial()
  .nullish()
  .transform((value) => ({
    by_city: value?.by_city ?? [],
    by_hour_of_day: value?.by_hour_of_day ?? [],
    by_rain_bucket: value?.by_rain_bucket ?? [],
    drift_psi: value?.drift_psi ?? {},
  }))
export type ModelDiagnostics = z.infer<typeof modelDiagnosticsSchema>

export const registryModelSchema = z.object({
  name: z.string(),
  // ``ModelInfo`` declares these three nullable: the contract allows a row
  // whose name cannot be parsed into a target/horizon, or whose version was
  // never recorded. The schema accepts that payload (instead of rejecting it)
  // and normalises the value to the display-safe default the table already
  // assumes.
  version: z.string().nullish().transform((value) => value ?? ''),
  target: z.string().nullish().transform((value) => value ?? ''),
  horizon_hours: z.number().nullish().transform((value) => value ?? 0),
  created_at: nullableString,
  // The registry stores artefacts without metrics/stage, so the API sends an
  // explicit `null` for both; `nullish()` accepts it as well as a missing key.
  // Contract 3: the honest-metric keys are additive and nullable — a registry
  // row written before the temporal split simply omits them.
  metrics: z
    .object({
      rmse: nullableNumber,
      mae: nullableNumber,
      r2: nullableNumber,
      auc_roc: nullableNumber,
      auc_pr: nullableNumber,
      persistence_rmse: nullableNumber,
      climatology_rmse: nullableNumber,
      skill_score: nullableNumber,
      // Which forecast ``skill_score`` is relative to. `null`/absent on rows
      // written before the field existed — the UI must not assume one.
      skill_reference: nullableString,
      brier: nullableNumber,
      persistence_brier: nullableNumber,
      prevalence: nullableNumber,
      coverage: nullableNumber,
      n_test: optionalNullableNumber,
    })
    .partial()
    .nullish()
    .transform((value) => value ?? {}),
  split: z
    .object({
      kind: z.string(),
      train_end: nullableString,
      val_end: nullableString,
      test_start: nullableString,
    })
    .partial()
    .nullish()
    .transform((value) => value ?? null),
  interval: z
    .object({
      level: nullableNumber,
      lower_offset: nullableNumber,
      upper_offset: nullableNumber,
    })
    .partial()
    .nullish()
    .transform((value) => value ?? null),
  /* Contract 3: additive slice diagnostics + train→test drift PSI. */
  diagnostics: modelDiagnosticsSchema,
  /* The list endpoint's `?slim=1` replaces the slice block with its one
     rendered fact: the largest drift PSI across features (null when the
     registry carries no PSI). */
  drift_psi_max: nullableNumber,
  commit: nullableString,
  stage: z
    .string()
    .nullish()
    .transform((value) => value ?? 'none'),
  /* Additive MLOps model-card fields; legacy rows omit them cleanly. */
  model_type: optionalNullableString,
  artifact_format: optionalNullableString,
  feature_importance: z.record(z.string(), z.number()).nullish(),
  params: z.record(z.string(), z.unknown()).nullish(),
  data_snapshot: z
    .object({
      rows: optionalNullableNumber,
      from_ts: optionalNullableString,
      to_ts: optionalNullableString,
      cities: z.array(z.string()).nullish(),
      city_count: optionalNullableNumber,
      feature_count: optionalNullableNumber,
      features: z.array(z.string()).nullish(),
    })
    .partial()
    .passthrough()
    .nullish(),
  lineage: z
    .object({
      git_sha: optionalNullableString,
      commit: optionalNullableString,
      feature_schema_hash: optionalNullableString,
      artifact_sha256: optionalNullableString,
      artifact_bytes: optionalNullableNumber,
      training_duration_seconds: optionalNullableNumber,
      train_window_days: optionalNullableNumber,
      seed: optionalNullableNumber,
      runtime: z.record(z.string(), z.unknown()).nullish(),
    })
    .partial()
    .passthrough()
    .nullish(),
  promotion: z
    .object({
      promoted_at: optionalNullableString,
      promoted_by: optionalNullableString,
      superseded_at: optionalNullableString,
      superseded_via: optionalNullableString,
      reason: optionalNullableString,
    })
    .partial()
    .passthrough()
    .nullish(),
  calibration: z
    .object({
      method: optionalNullableString,
      level: optionalNullableNumber,
      coverage: optionalNullableNumber,
      avg_width: optionalNullableNumber,
      mean_width: optionalNullableNumber,
      ece: optionalNullableNumber,
      reliability_bins: z.array(z.record(z.string(), z.unknown())).nullish(),
    })
    .partial()
    .passthrough()
    .nullish(),
})
export const ModelInfoSchema = registryModelSchema
export type RegistryModel = z.infer<typeof registryModelSchema>
export type ModelInfo = RegistryModel

export const modelsResponseSchema = z.object({
  count: z.number(),
  models: z.array(registryModelSchema),
})
export type ModelsResponse = z.infer<typeof modelsResponseSchema>

export const stationsResponseSchema = z.object({
  count: z.number(),
  stations: z.array(currentWeatherSchema),
})
export type StationsResponse = z.infer<typeof stationsResponseSchema>

/**
 * `GET /api/v1/map/stations` — GeoJSON FeatureCollection of the latest
 * observation (and optional joined ML forecast) per city. Coordinates are
 * `[longitude, latitude]`.
 */
export const StationFeaturePropertiesSchema = z.object({
  city: z.string(),
  temperature: nullableNumber,
  apparent_temperature: nullableNumber,
  relative_humidity: nullableNumber,
  wind_speed: nullableNumber,
  wind_direction: nullableNumber,
  precipitation: nullableNumber,
  weather_code: nullableNumber,
  /* Same nullable day/night flag as `currentWeatherSchema`. */
  is_day: isDayFlag,
  observed_at: isoDate,
  /* Additive synoptic & ML forecast properties; legacy backends omit them. */
  pressure: optionalNullableNumber,
  cloud_cover: optionalNullableNumber,
  predicted_temperature: optionalNullableNumber,
  predicted_rain: optionalNullableNumber,
  temp_lower: optionalNullableNumber,
  temp_upper: optionalNullableNumber,
  prediction_delta: optionalNullableNumber,
  prediction_horizon: optionalNullableNumber,
  prediction_stale: optionalNullableBoolean,
  model_name: optionalNullableString,
  model_version: optionalNullableString,
})
export type StationFeatureProperties = z.infer<typeof StationFeaturePropertiesSchema>

export const stationFeatureSchema = z.object({
  type: z.literal('Feature'),
  geometry: z.object({
    type: z.literal('Point'),
    coordinates: z.tuple([z.number(), z.number()]),
  }),
  properties: StationFeaturePropertiesSchema,
})
export type StationFeature = z.infer<typeof stationFeatureSchema>

export const stationCollectionSchema = z.object({
  type: z.literal('FeatureCollection'),
  features: z.array(stationFeatureSchema),
})
export type StationCollection = z.infer<typeof stationCollectionSchema>

/**
 * `GET /api/map/aircraft?bbox=` — one OpenSky state-vector snapshot per rounded
 * viewport. `updated_at` is the upstream state-vector time, not the fetch time.
 */
export const aircraftSchema = z.object({
  icao24: z.string(),
  callsign: nullableString,
  lat: z.number(),
  lon: z.number(),
  altitude_m: nullableNumber,
  velocity_ms: nullableNumber,
  heading: nullableNumber,
  on_ground: z.boolean(),
})
export type Aircraft = z.infer<typeof aircraftSchema>

export const aircraftCollectionSchema = z.object({
  updated_at: isoDate,
  source: z.enum(['opensky', 'adsblol', 'adsbfi']),
  aircraft: z.array(aircraftSchema),
})
export type AircraftCollection = z.infer<typeof aircraftCollectionSchema>

/** `GET /api/weather/quality?days=7` — per-city data-quality meter (Contract 1). */
export const weatherQualitySchema = z.object({
  generated_at: isoDate,
  days: z.number(),
  cities: z.array(
    z.object({
      city: z.string(),
      expected_hours: z.number(),
      observed_hours: z.number(),
      completeness: z.number(),
      max_gap_hours: nullableNumber,
      null_rate: nullableNumber,
      last_observed_at: nullableString,
      age_hours: nullableNumber,
      status: z.enum(['ok', 'warn', 'bad']),
    }),
  ),
})
export type WeatherQuality = z.infer<typeof weatherQualitySchema>
export type CityQuality = WeatherQuality['cities'][number]

export const historyResponseSchema = z.object({
  city: z.string(),
  hours: z.number(),
  count: z.number(),
  points: z.array(weatherPointSchema),
})
export type HistoryResponse = z.infer<typeof historyResponseSchema>

/**
 * `GET /api/weather/series?cities=&hours=&fields=&step_hours=` — one bulk read
 * for 1–15 cities. A point is the *same* `CurrentWeather`-shaped object `/current`
 * and `/history` serve, so the columns are reused from `weatherPointSchema`
 * rather than re-declared. Ordering is per city: oldest → newest.
 *
 * `latest_timestamp` is the newest observation inside the window, `null` when the
 * city has no rows in it. A city the caller asked for always appears, with
 * `count: 0` and no points — the endpoint has no per-city 404.
 */
export const citySeriesSchema = z.object({
  city: z.string(),
  count: z.number(),
  latest_timestamp: nullableString,
  points: z.array(weatherPointSchema),
})
export type CitySeries = z.infer<typeof citySeriesSchema>

export const seriesResponseSchema = z.object({
  hours: z.number(),
  count: z.number(),
  cities: z.array(citySeriesSchema),
})
export type SeriesResponse = z.infer<typeof seriesResponseSchema>

/** Station registry entry, as served by the `cities` collection. */
export const citySchema = z.object({
  name: z.string(),
  /**
   * ISO 3166-1 alpha-2, upper-case; the registry keys on `(name, country)`.
   * Optional on purpose: the field arrived with that key change, and a client
   * bundle that outlives the backend it was built against (a cached tab, or a
   * Netlify deploy that lands before Render's) must still parse the payload.
   */
  country: z
    .string()
    .regex(/^[A-Z]{2}$/)
    .optional(),
  latitude: z.number(),
  longitude: z.number(),
})
export type City = z.infer<typeof citySchema>

/** Counts are never fabricated: a missing count is zero rows, not `null`. */
const sampleCount = z
  .number()
  .nullish()
  .transform((value) => value ?? 0)

/** Per-sector sample counts by Beaufort-aligned km/h speed bands. */
export const windSpeedBandsSchema = z.object({
  calm: sampleCount,
  light: sampleCount,
  moderate: sampleCount,
  strong: sampleCount,
  gale: sampleCount,
})
export type WindSpeedBands = z.infer<typeof windSpeedBandsSchema>

/** `GET /api/analytics/wind-rose` — 16 direction sectors, speed km/h. */
export const windRoseSectorSchema = z.object({
  sector: z.number(),
  count: sampleCount,
  mean_speed: nullableNumber,
  avg_speed: optionalNullableNumber,
  max_speed: optionalNullableNumber,
  bands: windSpeedBandsSchema.nullish(),
})
export type WindRoseSector = z.infer<typeof windRoseSectorSchema>

export const windRoseSchema = z.object({
  city: z.string(),
  days: z.number(),
  generated_at: nullableString,
  sectors: z.array(windRoseSectorSchema),
})
export type WindRose = z.infer<typeof windRoseSchema>

/** `GET /api/analytics/diurnal` — every canonical city × local hour. */
export const diurnalCellSchema = z.object({
  city: z.string(),
  hour: z.number(),
  tmean: nullableNumber,
  n: sampleCount,
})
export type DiurnalCell = z.infer<typeof diurnalCellSchema>

export const diurnalSchema = z.object({
  days: z.number(),
  generated_at: nullableString,
  cells: z.array(diurnalCellSchema),
})
export type Diurnal = z.infer<typeof diurnalSchema>
