import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { describe, expect, it } from 'vitest'
import type { z } from 'zod'

import {
  aircraftCollectionSchema,
  aircraftSchema,
  benchmarkSchema,
  benchmarkSummarySchema,
  citySchema,
  citySeriesSchema,
  currentWeatherSchema,
  diurnalCellSchema,
  diurnalSchema,
  historyResponseSchema,
  metricsSchema,
  modelDiagnosticsSchema,
  modelsResponseSchema,
  predictionSchema,
  registryModelSchema,
  seriesPointSchema,
  seriesResponseSchema,
  sliceMetricSchema,
  stationCollectionSchema,
  stationFeatureSchema,
  stationsResponseSchema,
  weatherQualitySchema,
  windRoseSchema,
  windRoseSectorSchema,
} from '@/api/schemas'

import type { components } from '@/api/generated'
import {
  modelsDriftSchema,
  modelsShadowSchema,
  modelsVerificationSchema,
  serviceMetricsSchema,
} from '@/features/system/queries'

/**
 * The frontend's zod schemas and the backend's OpenAPI document cannot drift
 * silently (roadmap F3).
 *
 * `backend/openapi.json` is generated from the FastAPI app, `src/api/generated.ts`
 * from that snapshot, and CI regenerates both and fails on a diff. This test is
 * the hand-written half: the runtime half compares property sets of the zod
 * objects the client actually parses with against the snapshot, and the
 * compile-time half asserts that every field the backend *requires* is modelled
 * by the schema — a newly required backend field fails `tsc`, not production.
 */

/** The committed snapshot: the same bytes `gen:api` consumed. */
const SNAPSHOT = JSON.parse(
  readFileSync(resolve(process.cwd(), '..', 'backend', 'openapi.json'), 'utf8'),
) as {
  components: {
    schemas: Record<string, { properties?: Record<string, unknown>; required?: string[] }>
  }
}

function component(name: string) {
  const schema = SNAPSHOT.components.schemas[name]
  if (!schema?.properties) throw new Error(`component ${name} not in the snapshot`)
  return schema
}

/**
 * The keys a zod schema models, unwrapping the `.partial().nullish().transform()`
 * layers: the contract test cares about names, not about normalisation.
 */
function zodKeys(schema: unknown): string[] {
  let current = schema as {
    shape?: Record<string, unknown>
    unwrap?: () => unknown
    innerType?: () => unknown
  }
  for (let i = 0; i < 4 && current.shape === undefined; i += 1) {
    if (typeof current.unwrap === 'function') current = current.unwrap() as typeof current
    else if (typeof current.innerType === 'function') {
      current = current.innerType() as typeof current
    } else break
  }
  if (!current.shape) throw new Error('not an object schema')
  return Object.keys(current.shape)
}

const sorted = (values: string[]) => [...values].sort()

/* The six highest-traffic payloads, each paired with its OpenAPI component. */
const CONTRACTS: ReadonlyArray<{ name: string; zod: z.ZodTypeAny; component: string }> = [
  { name: 'models list', zod: modelsResponseSchema, component: 'ModelsResponse' },
  { name: 'registry model', zod: registryModelSchema, component: 'ModelInfo' },
  { name: 'predictions', zod: predictionSchema, component: 'Prediction' },
  { name: 'series', zod: seriesResponseSchema, component: 'SeriesResponse' },
  { name: 'cities', zod: citySchema, component: 'City' },
  { name: 'quality', zod: weatherQualitySchema, component: 'WeatherQuality' },
  { name: 'benchmark', zod: benchmarkSchema, component: 'BenchmarkResponse' },
]

describe('OpenAPI snapshot ↔ zod contract', () => {
  for (const contract of CONTRACTS) {
    it(`${contract.name}: the payload and the schema name the same fields`, () => {
      expect(sorted(zodKeys(contract.zod))).toEqual(
        sorted(Object.keys(component(contract.component).properties ?? {})),
      )
    })

    it(`${contract.name}: every field the API requires is modelled`, () => {
      const required = component(contract.component).required ?? []
      expect(required.filter((key) => !zodKeys(contract.zod).includes(key))).toEqual([])
    })
  }

  it('the registry metrics block models every backend metric', () => {
    /* Metrics are rendered per row: a renamed backend key would parse to
       `undefined` and paint "—" instead of failing, so it is pinned here. */
    const apiKeys = sorted(Object.keys(component('ModelMetrics').properties ?? {}))
    const zodKeysModelled = sorted(zodKeys(registryModelSchema.shape.metrics))
    expect(apiKeys.filter((key) => !zodKeysModelled.includes(key))).toEqual([])
  })

  it('models no metric key the payload never carries', () => {
    /* The reverse direction: a metric the client parses but the API cannot send
       would paint "—" forever. The AUC columns used to be exactly that; the
       backend now persists them (null on regression slots), so the set is empty
       and a field added to the client alone fails here. */
    const apiKeys = Object.keys(component('ModelMetrics').properties ?? {})
    expect(sorted(zodKeys(registryModelSchema.shape.metrics).filter((key) => !apiKeys.includes(key)))).toEqual([])
  })

  it('the quality meter and the series share their row shapes', () => {
    expect(sorted(Object.keys(weatherQualitySchema.shape.cities.element.shape))).toEqual(
      sorted(Object.keys(component('CityQuality').properties ?? {})),
    )
    expect(sorted(Object.keys(seriesResponseSchema.shape.cities.element.shape))).toEqual(
      sorted(Object.keys(component('CitySeries').properties ?? {})),
    )
  })
})

/* ------------------------------------------------------------------------- *
 * Compile-time half: if the backend starts requiring a field the client does
 * not model, this fails `npm run typecheck`. `Expect` keeps `tsc` honest about
 * the assertion instead of silently widening it.
 * ------------------------------------------------------------------------- */

type Expect<T extends true> = T
type ApiRequiredKeys<T> = { [K in keyof T]-?: undefined extends T[K] ? never : K }[keyof T]
type CoversApiRequired<Zod, Api> = ApiRequiredKeys<Api> extends keyof Zod ? true : false

type Generated = components['schemas']

export type ModelsListIsModelled = Expect<
  CoversApiRequired<z.infer<typeof modelsResponseSchema>, Generated['ModelsResponse']>
>
export type RegistryModelIsModelled = Expect<
  CoversApiRequired<z.infer<typeof registryModelSchema>, Generated['ModelInfo']>
>
export type PredictionIsModelled = Expect<
  CoversApiRequired<z.infer<typeof predictionSchema>, Generated['Prediction']>
>
export type SeriesIsModelled = Expect<
  CoversApiRequired<z.infer<typeof seriesResponseSchema>, Generated['SeriesResponse']>
>
export type CityIsModelled = Expect<
  CoversApiRequired<z.infer<typeof citySchema>, Generated['City']>
>
export type QualityIsModelled = Expect<
  CoversApiRequired<z.infer<typeof weatherQualitySchema>, Generated['WeatherQuality']>
>
export type BenchmarkIsModelled = Expect<
  CoversApiRequired<z.infer<typeof benchmarkSchema>, Generated['BenchmarkResponse']>
>

/* ------------------------------------------------------------------------- *
 * Compile-time half II: field types and nullability.
 *
 * The checks above only prove a *name* exists. They stay green if the backend
 * turns `number | null` into `string | null`, or makes a required field
 * nullable, while the zod schema keeps rejecting the payload. These assertions
 * compare the whole accepted shape (what `schema.parse` admits) with the
 * generated component, recursively through arrays and nested objects.
 *
 * `z.input` is deliberate, not `z.infer`: nullability is a property of the
 * payload the client has to *accept*. Where the schema normalises (`null` →
 * `'none'`, missing → `0`) the output type is checked by the consumers and by
 * the runtime tests; the guard here is that the raw API value cannot slip past
 * validation.
 * ------------------------------------------------------------------------- */

type StripNullish<T> = Exclude<T, null | undefined>
type AcceptsNull<T> = null extends T ? true : false
type AcceptsUndefined<T> = undefined extends T ? true : false
type LastSegment<Path extends string> =
  Path extends `${string}.${infer Rest}` ? LastSegment<Rest> : Path

/**
 * Fields where the zod schema is intentionally *narrower* than the snapshot:
 * `split`/`interval` are untyped `dict`s in the backend (zod validates their
 * known keys), and a GeoJSON Point always has exactly two coordinates. For
 * these the assertion is inverted — everything the schema accepts must still be
 * a legal API value — so a backend type change is caught without pretending the
 * schema models the free-form dict's every possible key.
 */
type NarrowedField = 'split' | 'interval' | 'coordinates'

/** `Api` values must all be accepted by the schema (`Zod`). */
type Accepts<Api, Zod, Path extends string> =
  AcceptsNull<Api> extends true
    ? AcceptsNull<Zod> extends true
      ? AcceptsOptional<Api, Zod, Path>
      : Path
    : AcceptsOptional<Api, Zod, Path>

type AcceptsOptional<Api, Zod, Path extends string> =
  AcceptsUndefined<Api> extends true
    ? AcceptsUndefined<Zod> extends true
      ? AcceptsDefined<Api, Zod, Path>
      : Path
    : AcceptsDefined<Api, Zod, Path>

type AcceptsDefined<Api, Zod, Path extends string> =
  [StripNullish<Api>] extends [readonly unknown[]]
    ? [Extract<StripNullish<Zod>, readonly unknown[]>] extends [never]
      ? Path
      : Accepts<
          StripNullish<Api>[number],
          Extract<StripNullish<Zod>, readonly unknown[]>[number],
          Path
        >
    : [StripNullish<Api>] extends [object]
      ? [StripNullish<Zod>] extends [object]
        ? Collect<ObjectAccepts<StripNullish<Api>, StripNullish<Zod>, Path>>
        : Path
      : StripNullish<Api> extends StripNullish<Zod>
        ? true
        : Path

/** Collapse the per-field results: `true` when all matched, the path(s) when not. */
type Collect<T> = [Exclude<T, true>] extends [never] ? true : Exclude<T, true>

type ObjectAccepts<Api, Zod, Path extends string> = {
  [K in keyof Api]-?: K extends keyof Zod
    ? LastSegment<`${Path}.${K & string}`> extends NarrowedField
      ? NarrowedAccepts<Api[K], Zod[K], `${Path}.${K & string}`>
      : Accepts<Api[K], Zod[K], `${Path}.${K & string}`>
    : `${Path}.${K & string}`
}[keyof Api]

/** The narrowed direction: the schema's accepted values are a subset of the API's. */
type NarrowedAccepts<Api, Zod, Path extends string> =
  AcceptsNull<Zod> extends true
    ? AcceptsNull<Api> extends true
      ? NarrowedOptional<Api, Zod, Path>
      : Path
    : NarrowedOptional<Api, Zod, Path>

type NarrowedOptional<Api, Zod, Path extends string> =
  AcceptsUndefined<Zod> extends true
    ? AcceptsUndefined<Api> extends true
      ? StripNullish<Zod> extends StripNullish<Api>
        ? true
        : Path
      : Path
    : StripNullish<Zod> extends StripNullish<Api>
      ? true
      : Path

type G = components['schemas']
type Input<Schema extends z.ZodTypeAny> = z.input<Schema>
type Matches<Api, Schema extends z.ZodTypeAny> = Accepts<Api, Input<Schema>, 'payload'>

/* One pair per payload the client parses; nested objects are reached through
   the recursion, and pinned explicitly below where they have their own name. */
export type ModelsListTypes = Expect<Matches<G['ModelsResponse'], typeof modelsResponseSchema>>
export type RegistryModelTypes = Expect<Matches<G['ModelInfo'], typeof registryModelSchema>>
export type PredictionTypes = Expect<Matches<G['Prediction'], typeof predictionSchema>>
export type SeriesTypes = Expect<Matches<G['SeriesResponse'], typeof seriesResponseSchema>>
export type CityTypes = Expect<Matches<G['City'], typeof citySchema>>
export type QualityTypes = Expect<Matches<G['WeatherQuality'], typeof weatherQualitySchema>>
export type BenchmarkTypes = Expect<Matches<G['BenchmarkResponse'], typeof benchmarkSchema>>
export type BenchmarkSummaryTypes = Expect<Matches<G['BenchmarkSummary'], typeof benchmarkSummarySchema>>
export type CurrentWeatherTypes = Expect<Matches<G['CurrentWeather'], typeof currentWeatherSchema>>
export type StationFeatureTypes = Expect<Matches<G['StationFeature'], typeof stationFeatureSchema>>
export type StationCollectionTypes = Expect<Matches<G['StationCollection'], typeof stationCollectionSchema>>
export type CitySeriesTypes = Expect<Matches<G['CitySeries'], typeof citySeriesSchema>>
export type HistoryTypes = Expect<Matches<G['HistoryResponse'], typeof historyResponseSchema>>
export type StationsTypes = Expect<Matches<G['CurrentWeatherList'], typeof stationsResponseSchema>>
export type AircraftTypes = Expect<Matches<G['Aircraft'], typeof aircraftSchema>>
export type AircraftCollectionTypes = Expect<Matches<G['AircraftCollection'], typeof aircraftCollectionSchema>>
export type WindRoseTypes = Expect<Matches<G['WindRoseResponse'], typeof windRoseSchema>>
export type DiurnalTypes = Expect<Matches<G['DiurnalResponse'], typeof diurnalSchema>>

/* Nested components: a drift inside one of these must name the block, not only
   the response that happens to embed it. */
export type ModelMetricsTypes = Expect<Matches<G['ModelMetrics'], typeof registryModelSchema.shape.metrics>>
export type ModelDiagnosticsTypes = Expect<
  Matches<G['ModelDiagnostics'], typeof modelDiagnosticsSchema>
>
export type SliceMetricTypes = Expect<Matches<G['SliceMetric'], typeof sliceMetricSchema>>
export type CityQualityTypes = Expect<
  Matches<G['CityQuality'], typeof weatherQualitySchema.shape.cities.element>
>
export type SeriesPointTypes = Expect<Matches<G['SeriesPoint'], typeof seriesPointSchema>>
export type MetricsTypes = Expect<Matches<G['Metrics'], typeof metricsSchema>>
export type AemetStatusTypes = Expect<Matches<G['AemetStatus'], typeof benchmarkSchema.shape.aemet>>
export type StationPropertiesTypes = Expect<
  Matches<G['StationProperties'], typeof stationFeatureSchema.shape.properties>
>
export type StationPointTypes = Expect<
  Matches<G['StationPoint'], typeof stationFeatureSchema.shape.geometry>
>
export type WindSectorTypes = Expect<Matches<G['WindSector'], typeof windRoseSectorSchema>>
export type DiurnalCellTypes = Expect<Matches<G['DiurnalCell'], typeof diurnalCellSchema>>

/* Wave 2 MLOps telemetry endpoints: prove every backend response shape is
   accepted by the Sistema query schemas without compile-time or runtime drift. */
export type ServiceMetricsTypes = Expect<
  Matches<G['MetricsResponse'], typeof serviceMetricsSchema>
>
export type ModelsVerificationTypes = Expect<
  Matches<G['VerificationResponse'], typeof modelsVerificationSchema>
>
export type ModelsShadowTypes = Expect<Matches<G['ShadowResponse'], typeof modelsShadowSchema>>
export type ModelsDriftTypes = Expect<Matches<G['DriftResponse'], typeof modelsDriftSchema>>

/* The free-form dicts cannot be compared field-by-field; pin the two
   directions the schema does model so a shape change is still caught. */
export type SplitIsObjectOrNull = Expect<
  [z.input<typeof registryModelSchema.shape.split>] extends [
    Record<string, unknown> | null | undefined,
  ]
    ? true
    : false
>
export type IntervalIsObjectOrNull = Expect<
  [z.input<typeof registryModelSchema.shape.interval>] extends [
    Record<string, unknown> | null | undefined,
  ]
    ? true
    : false
>
