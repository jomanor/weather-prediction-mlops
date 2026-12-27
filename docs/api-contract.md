# API contract v2

Single source of truth for the `backend/` service and the `frontend/` app.
Both sides must match this document. Changing it means changing both sides
in the same PR.

Canonical base path: `/api/v1` (Batch 5). The same route objects are also served under `/api` as a
deprecated alias — both answer identically, but new clients should use `/api/v1`. Render's health check and
the current frontend still use `/api`; removing the alias is a coordinated change.
Content type: `application/json`
Timestamps: ISO-8601 UTC strings (`2026-09-23T14:00:00Z`).
Nullable fields are always present in the payload, `null` when unknown —
never omitted.
Response headers: cached endpoints send `ETag`, `Cache-Control` and `X-Data-Age-Seconds`; every response
sends `X-Request-Id` (also embedded in error bodies).

## Health

`GET /api/health`

```json
{ "status": "ok", "service": "weather-api", "version": "2.0.0", "time": "2026-09-23T14:00:00Z" }
```

## Weather

### `GET /api/cities`

```json
["Alicante", "Barcelona", "Madrid"]
```

### `GET /api/weather/current`

Latest observation per city.

```json
{ "count": 2, "stations": [CurrentWeather, ...] }
```

### `GET /api/weather/current/{city}`

`CurrentWeather` or `404`.

### `GET /api/weather/history/{city}?hours=24&limit=200`

```json
{ "city": "Madrid", "hours": 24, "count": 24, "points": [WeatherPoint, ...] }
```

### `GET /api/weather/series?cities=Madrid,Barcelona&hours=24&fields=&step_hours=1`

One bulk query, one compact series per city. The station page reads this
instead of `/current` + `/history` (Batch 6c).

- `cities` — required, comma separated, 1..15 names (the request cap is 15;
  the registry holds **14** stations since 2026-11-11), deduplicated in request
  order (the response keeps that order); names longer than the registry cap are
  `422`. An empty or oversized list is `422`.
- `hours` — integer 1..168, default 24.
- `fields` — comma separated projection, `null`/absent means every field.
  Accepted values: `temperature`, `apparent_temperature`, `humidity`,
  `pressure`, `wind_speed`, `wind_direction`, `precipitation`, `cloud_cover`,
  `weather_code`, `is_day`. Anything else is `422` (`Unknown field(s): …`).
  `city` and `observed_at` are always present.
- `step_hours` — integer 1..24, default 1 (downsample to at most one point per N
  hours).

Cached 30 s: key = cities (request order) + hours + sorted fields + step, with
`ETag`/`Cache-Control`/`304` like the other read routes.

```json
{
  "hours": 24,
  "count": 2,
  "cities": [
    { "city": "Madrid", "count": 24, "latest_timestamp": "2026-09-23T13:00:00Z",
      "points": [WeatherPoint, ...] }
  ]
}
```

`count` at the top level is the number of cities requested, not points;
`latest_timestamp` is `null` for a city with no rows (its `points` is `[]`, and
the city is not dropped). Points are chronological, oldest → newest. A city with
no rows is not a `404` in the bulk form.

### `GET /api/weather/quality?days=7`

Data-quality meter over `weather_features` (the model's actual input), one
entry per city in the window `[now - days, now]`. `days` is an integer 1..30,
default 7. Cached 300 s with an ETag/`Cache-Control` like the other read
routes. `completeness = observed_hours / (days * 24)` clamped to 1.0;
`max_gap_hours` is the largest separation between consecutive observed hours
(0 when there are fewer than two points); `null_rate` is the fraction of
observed rows with a null `temperature` (null when there are no rows);
`age_hours = now - last_observed_at`.

`status` grades completeness (≥ 0.95 / ≥ 0.80) and age (≤ 12 h / ≤ 18 h)
independently; the worst of the two wins and a missing last observation is
`bad`. Exactly those inclusivity edges apply (`completeness == 0.95` and
`age_hours == 12.0` are `ok`; `0.80`/`18.0` are `warn`). The age gates are
calibrated to the ~6 h feature-rebuild cycle (~2x ok, ~3x warn — one missed
rebuild); the target-drop that previously forced a healthy pipeline to land
~6 h stale was fixed in Batch 4, so the gates are honest, not loosened.

The response always carries one entry per station in the Mongo `cities` registry
(`DEFAULT_CITIES` in `app/core/cities.py` — 14 Spanish stations, big enough to
seed a fresh database — is the seed and the empty-registry fallback), so a city
whose feature rows stopped arriving
is reported `bad` with `observed_hours: 0` instead of disappearing, and a
station deleted from the registry stops being reported. Duplicate
`(city, timestamp)` rows are counted once.

```json
{
  "generated_at": "2026-09-25T12:00:00Z",
  "days": 7,
  "cities": [
    {
      "city": "Madrid",
      "expected_hours": 168,
      "observed_hours": 165,
      "completeness": 0.982,
      "max_gap_hours": 3.0,
      "null_rate": 0.012,
      "last_observed_at": "2026-09-25T11:00:00Z",
      "age_hours": 1.0,
      "status": "ok"
    }
  ]
}
```

## Map

### `GET /api/map/stations`

GeoJSON `FeatureCollection` of the latest observation per city, joined against
the stored coordinates. Cached 30 s with `ETag`/`Cache-Control`/`304`. No bbox
parameter and no spatial index: the whole 14-station collection is served.
Stations without coordinates are omitted; every other city always appears.

```json
{
  "type": "FeatureCollection",
  "features": [
    {
      "type": "Feature",
      "geometry": { "type": "Point", "coordinates": [-3.7038, 40.4168] },
      "properties": {
        "city": "Madrid",
        "temperature": 21.4,
        "apparent_temperature": 21.0,
        "relative_humidity": 61.0,
        "wind_speed": 11.3,
        "wind_direction": 220.0,
        "precipitation": 0.0,
        "weather_code": 2,
        "is_day": 1,
        "observed_at": "2026-09-23T14:00:00Z"
      }
    }
  ]
}
```

`coordinates` is `[longitude, latitude]` (GeoJSON order), unlike the lat/lon
fields of `CurrentWeather`. The humidity property is named `relative_humidity`
here, not `humidity`.

### `GET /api/map/aircraft?bbox=minLon,minLat,maxLon,maxLat`

Real-time aircraft over one viewport, proxied server-side from **adsb.fi**
`/api/v2/lat/{lat}/lon/{lon}/dist/{nm}` or **adsb.lol** `/v2/...` by default
(`air_traffic_provider=auto`: adsbfi then adsblol fallback, keyless, fetched
through the Netlify edge proxy so Render's shared egress IP is not rate-limited),
or from **OpenSky Network** `/api/states/all` when `AIR_TRAFFIC_PROVIDER=opensky`.
`source` in the response is the active provider (`adsbfi`, `adsblol` or
`opensky`). The bbox is required and is capped at **10° on each axis**: a wider
viewport is `400` (`bbox_too_large`), a malformed one is `400` (`invalid_bbox`).
Coordinates are rounded to one decimal before the upstream call and the cache
key.

The response is cached in-process for `AIR_TRAFFIC_TTL_SECONDS` (default **60 s**)
per rounded bbox; a cache hit makes **no** upstream request. At most **200**
aircraft are returned, nearest to the bbox centre first. Malformed upstream rows
are skipped, never guessed at.

```json
{
  "updated_at": "2026-12-13T12:00:00Z",
  "source": "adsbfi",
  "aircraft": [
    {
      "icao24": "abc123",
      "callsign": "IBE123",
      "lat": 39.6,
      "lon": -3.5,
      "altitude_m": 10000.0,
      "velocity_ms": 240.0,
      "heading": 90.0,
      "on_ground": false
    }
  ]
}
```

`updated_at` is the upstream state-vector time (not the fetch time); `callsign`,
`altitude_m`, `velocity_ms` and `heading` are `null` when the upstream row has no
value. Heading is the true track in degrees clockwise from north.

**Rate budget.** adsb.fi and adsb.lol are keyless; OpenSky's anonymous tier
allows **400 credits/day** shared per egress IP, which Render free instances
exhaust frequently. The 60 s TTL plus the frontend's 60 s poll (only while its
layer is enabled and the tab is visible) is the whole budget policy: the server
never polls upstream on its own, and `AIR_TRAFFIC_ENABLED=false` disables the
route with a `503` (`air_traffic_disabled`). An upstream 429, 5xx or timeout
becomes `503` (`air_traffic_unavailable`) and is **not** cached, so the next
request retries; the map keeps working and shows the layer's inline failure row.

## Predictions (real GBT output)

### `GET /api/predictions/latest?horizon=`

`horizon` is an optional integer 1..48. Omitted, the response carries one row
per `(city, horizon_hours)` (cities × horizons) — the newest
`prediction_timestamp` for each pair. Provided, it is filtered to that
horizon, one row per city. `generated_at` is the max `prediction_timestamp`
across the returned rows (null when empty).

```json
{ "count": 70, "generated_at": "2026-09-23T14:00:00Z", "predictions": [Prediction, ...] }
```

Every `Prediction` also carries `source_age_hours` (number|null) and `stale`
(boolean): the age of `source_timestamp` at request time, and whether it exceeds
`PREDICTION_STALE_AFTER_HOURS` — **12 h**, a plain constant in
`backend/app/core/thresholds.py` with no env override, because the watchdog,
the inference job and the pipeline summary judge the same rows (finding 5: the
API said 24 h while the watchdog said 12 h). Stale rows stay visible and
flagged — never dropped. A missing `source_timestamp` yields `null`/`false`.
`/latest` is cached for 30 s (with `ETag`/`Cache-Control` and a `304` on
`If-None-Match`); age and `stale` are stamped inside the loader against one
`now`, so a hit can lag the clock by at most the TTL.

### `GET /api/predictions/{city}?limit=48&horizon=`

`Prediction[]` or `404` when the city has no predictions. `limit` is 1..500
(default 48) and keeps the latest window; `horizon` is an optional 1..48
filter. The response is chronological, oldest → newest.

## Benchmark: model vs AEMET vs observed

### `GET /api/benchmark/{city}?hours=24`

```json
{
  "city": "Madrid",
  "hours": 24,
  "generated_at": "2026-09-23T14:00:00Z",
  "aemet": { "available": true, "error": null, "issued_at": "2026-09-23T06:00:00Z" },
  "series": [
    {
      "timestamp": "2026-09-23T14:00:00Z",
      "observed": 24.1,
      "model": 23.6,
      "aemet": 24.8,
      "residual_model": -0.5,
      "residual_aemet": 0.7
    }
  ],
  "metrics": {
    "model": { "mae": 1.12, "rmse": 1.44, "bias": -0.08, "n": 24 },
    "aemet": { "mae": 1.31, "rmse": 1.70, "bias": 0.22, "n": 24 }
  }
}
```

`aemet.available` is `false` and `aemet.error` explains why when the AEMET
OpenData API is unreachable or no key is configured. The `series` is still
returned with `aemet: null`. The UI must render that state honestly — never
substitute fabricated numbers.

### `GET /api/benchmark`

Per-city summary, no series.

```json
{
  "generated_at": "...",
  "aemet_configured": true,
  "cities": [
    { "city": "Madrid", "n": 24, "model": { "mae": 1.12, "rmse": 1.44, "bias": -0.08, "n": 24 },
      "aemet": { "mae": 1.31, "rmse": 1.70, "bias": 0.22, "n": 24 } }
  ]
}
```

## Models

### `GET /api/models`

MLflow/GridFS registry listing. `metrics` carries the honest-metrics block
(persistence/climatology baselines, skill score against persistence for
temperature and against the climatological base rate for rain, Brier,
prevalence, interval coverage): every key is nullable and `null` when the registry document does
not carry it — never invented. `split`, `interval` and `commit` are passed
through from the registry document (also nullable). `skill_reference` names the
forecast `skill_score` was computed against (`persistence_rmse` for
temperature/humidity, `climatology_brier` for rain) and is `null` on rows written
before the field existed, so a consumer must not assume a reference for those.

`?slim=1` is the registry table's payload: each model drops the
`diagnostics` block (its three slice arrays are 303 of the 362 kB a 75-artefact
listing weighs) and carries `drift_psi_max` instead — the largest non-null
`drift_psi`, which is the only diagnostic the table draws. The default response
is unchanged apart from that added maximum. The two shapes are cached under
separate keys, so a slim request can never serve a document that lost its
slices to a caller that asked for them.

```json
{
  "count": 2,
  "models": [
    { "name": "temp_prediction_1h_GradientBoostedTrees", "version": "20260923_020000",
      "target": "temperature", "horizon_hours": 1, "created_at": "2026-09-23T02:00:00Z",
      "metrics": { "rmse": 1.44, "mae": 1.12, "r2": 0.91,
                   "persistence_rmse": 3.05, "climatology_rmse": 3.41, "skill_score": 0.53,
                   "skill_reference": "persistence_rmse",
                   "brier": null, "persistence_brier": null, "prevalence": null,
                   "coverage": 0.79 },
      "stage": "production",
      "split": { "kind": "temporal", "train_end": "2026-09-16T00:00:00Z",
                 "val_end": "2026-09-19T00:00:00Z", "test_start": "2026-09-19T00:00:00Z" },
      "interval": { "level": 0.8, "lower_offset": -1.9, "upper_offset": 2.1 },
      "commit": "abc1234" }
  ]
}
```

## Analytics

Two cached read-only aggregates over `weather_features` (`diurnal` and
`wind-rose`, the only views the UI renders: the station page's climate dialog,
`ClimateViewsDialog`). Both: `Cache-Control: public, max-age=300`, `ETag`, `304`
on `If-None-Match`, key = the parameters below; computation is bounded by a
process-wide `asyncio.Semaphore(2)`. Every value is null-tolerant — a missing
observation is `null`, never a fabricated `0`; counts (`n`, `count`) default to
`0`. City names come from the registry; an unknown city returns an empty series,
not a `404`.

The other four Batch-4 routes — `daily`, `climatology`, `correlation`,
`error-by-hour` — were **deleted on 2026-11-11** together with their schemas,
repo methods and tests, when the Analítica tab went (audit finding 13). Do not
re-add them without a rendered consumer.

| Route | Parameters | Payload |
| --- | --- | --- |
| `GET /api/analytics/wind-rose` | `city` (required), `days` 7..365 (default 90) | `{ city, days, generated_at, sectors: [{ sector, count, mean_speed }] }` |
| `GET /api/analytics/diurnal` | `days` 7..365 (default 90) | `{ days, generated_at, cells: [{ city, hour, tmean, n }] }` |

```json
// GET /api/analytics/wind-rose?city=Madrid&days=90
{
  "city": "Madrid",
  "days": 90,
  "generated_at": "2026-09-25T12:00:00Z",
  "sectors": [
    { "sector": 0, "count": 41, "mean_speed": 9.7 },
    { "sector": 15, "count": 22, "mean_speed": 6.4 }
  ]
}
```

```json
// GET /api/analytics/diurnal?days=90
{
  "days": 90,
  "generated_at": "2026-09-25T12:00:00Z",
  "cells": [
    { "city": "Madrid", "hour": 15, "tmean": 24.6, "n": 90 }
  ]
}
```

The payload examples above are shape illustrations, not a live capture; the
`sectors` and `cells` arrays are truncated to two and one entries, while the
real responses carry 16 sectors per city and one cell per
`(city, local hour 0..23)`.

Semantics that are not visible in the shapes:

- `wind-rose`: `sector` 0..15, clockwise starting at N, `round(dir/22.5) % 16`;
  `mean_speed` in km/h.
- `diurnal`: one cell per `(city, local hour 0..23)`; `hour` is local, not UTC.

## Metrics (process-local, public)

### `GET /api/v1/metrics` (alias: `GET /api/metrics`)

Aggregates the JSON access log into the surface an availability/latency SLO is
read from: totals, per-route latency estimates and one verdict. JSON, not
Prometheus text, and no new dependency (no exporter, no scraper, no store): the
access line already carries these fields per request, this endpoint is the
aggregate. It is unauthenticated and public-safe by construction (see below),
and `Cache-Control: no-store` — no `ETag`, no `X-Data-Age-Seconds`, because a
replayed copy would report a stale verdict.

```json
{
  "started_at": "2026-10-31T11:22:24Z",
  "uptime_seconds": 14.865,
  "requests": {
    "total": 9,
    "by_status_class": { "2xx": 8, "4xx": 1 },
    "errors_5xx": 0,
    "cache_hits": 1,
    "cache_hit_rate": 0.1111
  },
  "routes": [
    {
      "method": "GET",
      "route": "/api/v1/weather/history/{city}",
      "count": 2,
      "error_count": 0,
      "cache_hit_rate": 0.0,
      "p50_ms": 100.0,
      "p95_ms": 250.0,
      "p99_ms": 250.0,
      "max_ms": 111.4
    }
  ],
  "slo": { "latency_p95_ms_target": 2000, "p95_ms": 250.0, "met": true },
  "database": { "indexes": { "ok": true, "error": null } }
}
```

- **These counters are per process and reset on every restart.** On the free
  Render tier the instance sleeps when idle, so they also restart from zero when
  it wakes. They describe the current instance's life only — **not** a 28-day
  window — and must never be reported as one. A durable window needs an exporter
  or a store; deliberately out of scope.
- `requests.total` equals the sum of `routes[].count`. `by_status_class` lists
  only the classes seen since start (`"2xx"`, `"4xx"`, …). `errors_5xx` and
  `routes[].error_count` count **5xx only**: a 4xx is a client error, not an
  availability failure. `cache_hit_rate` is `null` when its denominator is 0,
  otherwise rounded to 4 decimals.
- `routes` is keyed by `(method, route template)` — `GET` ×
  `/api/v1/weather/history/{city}` — and sorted by `count` descending (ties broken
  by route, then method). Neither column can carry client text: `route` is a
  template the app declares (never the served path, so no city name), and
  `method` is normalized to a fixed set — `GET`, `HEAD`, `POST`, `PUT`, `PATCH`,
  `DELETE`, `OPTIONS`. **Any other method token** (a lowercase `get`, `TRACE`, a
  crafted `M4711` that uvicorn happily accepts) is reported as `<other>` and is
  never echoed back; `GET`, `HEAD` and `POST` on one path stay separate rows.
  Query strings, request ids and client addresses are never recorded either, so
  the payload is safe to serve publicly. (The JSON access log keeps the raw
  `method` verbatim — it is a server-side log line, not a response body.)
- **The table holds at most 256 entries, whatever the client sends.** The cap
  covers the whole table — every `(method, route)` combination and the reserved
  labels included — and one slot is always kept free, so up to 255 real rows plus
  the single overflow row exist. Anything past the cap is folded into one
  `(method: "<other>", route: "<other>")` entry, so neither method cardinality
  nor path cardinality can grow the map and the body stays under ~52 KB
  (`256 × ~200 B`). A request the router never matched is `<unmatched>` — a 404
  raised before routing, and a CORS preflight (answered by the CORS middleware
  without reaching a route) — and it is subject to the cap like any other row. A
  *routed* failure keeps its template: a 405 on `/api/v1/health` is counted
  there, and a `history` 404 for a city with no rows stays
  `/api/v1/weather/history/{city}`. `/api/v1/...` and `/api/...` are separate
  entries because they are separate mounts.
- **Percentiles are bucket upper bounds (no interpolation).** Latency is counted
  into fixed buckets — 5/10/25/50/100/250/500/1000/2500/5000/10000 ms — so memory
  is O(routes × buckets) and cannot grow with traffic. A reported `p95_ms` of 250
  means "the 95th percentile is at most 250 ms": a 120 ms request is reported as
  250, so the estimate is never below the true value. A sample above the last
  bound reports that route's `max_ms`, which is the largest duration actually
  observed. A route only appears once it has a sample, so the percentiles in the
  payload are never `null`; `null` is what the maths returns for an empty set.
- `slo.met` is the process-wide `p95_ms <= 2000` (reported alongside it), and
  `true` while no request has been recorded — nothing has violated the target
  yet. The bucket convention keeps the verdict conservative: a p95 above 2 s is
  bucketed at 2500 ms or higher, so `met` flips to `false` instead of being
  rounded down.
- `/metrics` is counted like every other route. The request that reads the
  payload is counted once its own response is complete, so it shows up from the
  next call on — two consecutive calls never show their own count.
- **`database.indexes` is the one field that is not a counter.** It reports the
  outcome of the startup `ensure_indexes` call: `{"ok": true, "error": null}`
  once it succeeded, `{"ok": false, "error": "<ExcType>: <message>"}` (bounded to
  500 chars, no traceback) when it failed, and `{"ok": null, "error": null}`
  while the background task has not run yet or was disabled with
  `ENSURE_INDEXES_ON_START=false`. Deliberately here and not in
  `/health/ready`: a missing index makes reads slow, it does not stop the
  instance serving, and a readiness failure would have Render restart a working
  process.

## Shared types

```ts
type CurrentWeather = {
  city: string;
  latitude: number | null;
  longitude: number | null;
  temperature: number | null;        // °C
  apparent_temperature: number | null; // °C
  humidity: number | null;           // %
  pressure: number | null;           // hPa
  wind_speed: number | null;         // km/h
  wind_direction: number | null;     // degrees, 0 = N
  precipitation: number | null;      // mm
  cloud_cover: number | null;        // %
  weather_code: number | null;       // WMO code
  is_day: number | null;             // 1 = day, 0 = night, null when unknown
  observed_at: string;               // ISO-8601 UTC
};

type WeatherPoint = CurrentWeather;

type Prediction = {
  city: string;
  source_timestamp: string;
  prediction_timestamp: string;
  horizon_hours: number;
  predicted_temperature: number | null;
  predicted_rain: number | null;
  observed_temperature: number | null;
  temp_lower: number | null;         // predicted_temperature + lower_offset
  temp_upper: number | null;         // predicted_temperature + upper_offset
  interval_level: number | null;     // nominal level, 0.8 when present
  temp_model_name: string | null;
  temp_model_version: string | null;
  rain_model_name: string | null;
  rain_model_version: string | null;
};

type SeriesPoint = {
  timestamp: string;
  observed: number | null;
  model: number | null;
  aemet: number | null;
  residual_model: number | null;
  residual_aemet: number | null;
};

type Metrics = { mae: number | null; rmse: number | null; bias: number | null; n: number };
```

## Conventions

- Errors: every 4xx/5xx body is the stable envelope
  `{ "error": { "code": "snake_case", "message": "human readable", "request_id": "…" } }`.
  The only exception is `GET /health/ready` (503 `{ "status", "database" }`), an
  operational probe. Validation errors never echo the submitted value.
- CORS: allowed origins come from the `CORS_ORIGINS` env var (comma separated),
  default `http://localhost:5173`.
- No endpoint may return placeholder, synthetic or randomised values. If data
  is unavailable the field is `null` and the UI shows an explicit empty state.
- **Cached reads** answer through a process-local TTL cache with a strong
  `ETag`, `Cache-Control: public, max-age=<ttl>` and `304` on `If-None-Match`:
  `/cities` (60 s), `/weather/current`, `/weather/series`,
  `/predictions/latest` (30 s), `/weather/quality` and the `/analytics/*`
  views and `/models` (300 s), `/map/stations` (30 s) and
  `/map/aircraft` (60 s, per rounded bbox). The cache is
  LRU-bounded (256 entries) and `POST`/`DELETE` on `/cities` drop the
  `cities:list` entry after a successful write, so `/cities` itself is correct
  on the next request. The registry-derived monitors (`/weather/quality`, the
  `/analytics/*` views) read the registry *inside* their cached payload, so a
  registry change can take up to their own TTL (300 s) to show up there: the
  price of caching an aggregate, and far below the 6 h rebuild it describes.
- **Residual convention**: `residual_model` and `residual_aemet` are
  `prediction − observed`. Positive means the model ran warm, negative means it
  ran cold. `bias` follows the same sign.
- **Contract gates** (measured 2026-12-13, after the slim registry listing):
  `cd backend && ../.venv/bin/python -m pytest tests -q` → `342 passed`; root
  `.venv/bin/python -m pytest tests -q` → `523 passed, 6 skipped`; `cd frontend
  && npm run test` → 66 files, `542 passed`. Both sides change in the same PR: a
  payload shape that moves without this file is a bug, a test count that moves
  without one is not.
- **Generated contract** (roadmap F3): this document has an executable copy.
  `python backend/scripts/dump_openapi.py` writes `backend/openapi.json` from
  `app.openapi()` (settings pinned without an env file, keys sorted),
  `npm --prefix frontend run gen:api` derives `frontend/src/api/generated.ts`
  from that snapshot, and both files are committed. CI regenerates the pair and
  fails on any diff (`.github/workflows/ci.yml` → `contract-drift`), so a
  backend payload change cannot land with a stale client contract.
  `frontend/src/api/contract.test.ts` compares the zod schemas the client parses
  with against the snapshot (property sets, required-field coverage) for the
  models, predictions, series, cities, quality and benchmark payloads. A field
  the backend makes required and the client does not model fails `tsc`; a rename
  fails the test. `ModelMetrics` carries `auc_roc`/`auc_pr` (null on regression
  slots and on rows written before the trainer persisted them), so the registry
  expander's AUC rows are `—` only when the document has no value.

## Station registry (v2.2)

The Mongo collection `cities` is the station registry and the source of truth
for ingestion: producers read it, the API exposes and manages it.

Reads are public. **Writes are gated** by the `CITY_WRITES_TOKEN` env var: the
registry drives ingestion, so deleting a station silently stops its ingestion
and degrades the quality meter. The gate applies identically to `/api/cities`
and `/api/v1/cities`.

- `GET /api/cities` → array of
  `{ "name": string, "country": string, "latitude": number, "longitude": number }`
  (the old bare string array is superseded; seeded with the 14 default Spanish
  stations on startup when the collection is empty; Pasadena, the only US
  station, was removed from the registry on 2026-11-11). `country` is the
  upper-case ISO 3166-1 alpha-2 code. Unauthenticated, never gated.
- `POST /api/cities` body `{ "name", "country", "latitude", "longitude" }` → 201
  with the stored city (`country` is required, trimmed and upper-cased, and must
  be two letters). 409 only when the same `(name, country)` pair already exists
  (name case-insensitive): the same name in another country is a new station.
  400 for invalid coordinates, 422 for a malformed/missing country.
- `DELETE /api/cities/{name}?country=XX` → 204. Removes one station from the
  registry only; historical documents in `raw_weather`/`weather_data` are kept.
  `country` is optional while the name is unique; once the same name exists in
  more than one country it is required (409 otherwise, naming both options).
- Auth on both writes: `Authorization: Bearer <CITY_WRITES_TOKEN>`.
  - Token unset (also when the env var is empty) → **503**
    `city_writes_disabled`, message `City writes are disabled`.
  - Header missing, wrong scheme, or wrong token → **401** `unauthorized` with
    `WWW-Authenticate: Bearer`. The token is never echoed in the body or
    written to a log; the access log line carries no headers.
- `GET /api/geo/search?q={query}` → `{ "results": [ { "name", "latitude",
  "longitude", "country", "admin1" } ] }` proxied from the Open-Meteo
  geocoding API (no key, `language=es`, max 8). `admin1`/`country` may be
  null. Upstream failure → 502 `{ "detail" }`; empty query → `{ "results": [] }`.
