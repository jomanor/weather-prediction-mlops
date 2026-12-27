# Architecture

How the repository is organised, what each layer may import, and where a new piece of work
belongs. Every rule here that can be checked is enforced by an automated test; the test name
is listed so a failure points directly to the governing contract.

```text
                      ┌────────────────────────── GitHub Actions ──────────────────────────┐
  hourly / 6h / 24h ─►│ ingest (54) ─► backfill ─► features (compact) ─► train (temp||rain)│
                      │           ─► inference ─► verify (360 B) ─► drift ─► prune         │──► MongoDB Atlas
  weekly (Sun 04:15) ─►│ backup (collections + GridFS fs.files / fs.chunks + SHA-256)      │
                      └────────────────────────────────────────────────────────────────────┘
                                                                                                   │
                                                                                                   ▼
  browser ──► Netlify (static SPA + /api/* edge proxy) ──► Render (FastAPI /api/v1) ──► MongoDB Atlas
                                                                     ▲
                                            Open-Meteo (120 live), AEMET (54 INE) & OpenSky
```

## Top level

| Path | Owns | Never does |
| --- | --- | --- |
| `backend/app` | HTTP API (`/api/v1` + deprecated `/api` alias): routers, repositories, schemas, services, cross-cutting `core` | training, feature engineering, writing raw ingest |
| `pipeline/` | offline batch stages: `features`, `train`, `inference`, `verify`, `drift`, `artifacts`, `model_selection`, `mongo_retry` | serving HTTP, reading request state |
| `scripts/` | scheduled and operator CLIs (`spain_cities`, `ingest_weather`, `backfill_historical_data`, `promote_model`, `prune_models`, `backup_mongo`, `sync_to_atlas`, `pipeline_summary`, `dedupe_predictions`, `compare_train_windows`, `watchdog`) | importing anything from `backend.app` except `core` (thresholds, city registry) |
| `frontend/src` | React 19 + TypeScript SPA, 3D WebGL2 Weather Atlas, Spatial Desktop OS, `/sistema` MLOps Workbench | deriving data the API should serve or inventing missing readings |
| `tests/` (root) | pipeline, script, layout, storage-budget unit tests + real-Mongo integration tests | backend HTTP tests (those live in `backend/tests`) |
| `docs/` | architecture, API & lifecycle contracts, design specs, handoff, runbooks | being an unverified copy of a contract |
| `.github/workflows` | CI gates, split-lane ML pipeline crons, ingest, backfill, weekly backup, uptime/watchdog | inline business logic or raw `${{ inputs.* }}` interpolation in `run:` blocks |

`app.core` is the shared Python contract: thresholds and the canonical **54-station Spanish
city registry** (synced across `scripts/spain_cities.py`, `backend/app/core/cities.py`, and
54 AEMET 5-digit INE codes in `backend/app/services/aemet.py`) are read by both the API and
`pipeline/`/`scripts/`. The reverse direction is a defect: `tests/unit/test_layout.py` fails
if anything under `backend/app` imports `pipeline` or `scripts`, if an offline job reaches
past `app.core`, or if frontend code imports a Python module.

## Backend layers

```text
main.py         App factory, lifespan, middleware stack (outer -> inner):
                  CORSMiddleware -> SecurityHeadersMiddleware -> RequestContextMiddleware
                  -> UnhandledExceptionMiddleware (CORS-safe 500s) -> HeadToGet
routers/        HTTP shape: status codes, query/path validation (bounded CSV max_length),
                response_model, rate-limit Depends (no Mongo, no business arithmetic)
services/       External upstreams (SpainLiveService 120-city Open-Meteo with isolated
                single-slot 600s TTLCache, AEMET SSRF allowlist + CircuitBreaker + immediate
                429 cooldown, OpenSky 429 cooldown, geo) and valid-time Temp + Rain benchmarks
repositories/   Every Mongo read/write, one module per collection area; single-aggregation
                index-backed queries with max_time_ms returning typed Pydantic schemas
schemas/        Pydantic v2 contracts (ErrorEnvelope on 422/500, MetricsResponse, MLOps
                telemetry, SpainLiveCollection, RainBenchmarkResponse)
core/           config, logging (httpx at WARNING), metrics (JSON + Prometheus + 2000 ms
                p95 bucket), cache (single-encode cached_json + bounded core_cache &
                proxy_cache pools), http_cache (strong ETag, 304, HeadToGet), rate_limit
                (rightmost-hop SHA-256 TokenBucketLimiter), resilience (CircuitBreaker),
                security (headers, 500 middleware, SSRF URL guard), errors, units, coerce,
                thresholds, cities (54 stations)
db/             Motor client lifecycle (timeouts, maxPoolSize=10, maxTimeMS=10000), compound
                indexes, and OBSOLETE_INDEXES cleanup
```

Rules:

- **Canonical API surface**: all routes mount once via `_api_routes()` under `/api/v1` and a
  legacy `/api` alias emitting percent-encoded, route-gated RFC 8594 `Deprecation` and `Link`
  headers.
- **Key MLOps, map & benchmark endpoints**:
  - `GET /api/v1/models?slim=&stage=`: prioritized `production -> staging -> superseded` with
    constrained `?stage=` literal enum, `feature_importance`, `params`, `data_snapshot`,
    `lineage`, `promotion`, `calibration`, and `metrics.n_test`.
  - `GET /api/v1/models/verification?days=&horizon=&city=`: closed-loop accuracy, 80% interval
    coverage, rain Brier, and daily trend from `prediction_errors`.
  - `GET /api/v1/models/shadow?limit=`: live Champion vs Challenger A/B disagreements from
    `model_shadow`.
  - `GET /api/v1/models/drift`: merges latest `drift_reports` online telemetry (PSI, KS,
    Wasserstein) with active production models' `diagnostics.drift_psi`.
  - `GET /api/v1/map/stations?horizon=H`: 54-station GeoJSON joined in 1 bulk query with 11
    additive forecast/uncertainty fields (`pressure`, `cloud_cover`, `predicted_temperature`,
    `predicted_rain`, `temp_lower`, `temp_upper`, `prediction_delta`, `prediction_horizon`,
    `prediction_stale`, `model_name`, `model_version`) and `X-Data-Age-Seconds`.
  - `GET /api/v1/map/spain-live`: live Open-Meteo telemetry for 120 Spanish cities (every
    province and island), backed by `SpainLiveService.response_cache` (`TTLCache(max_entries=1)`,
    600 s TTL) isolated from `proxy_cache` eviction.
  - `GET /api/v1/benchmark?hours=&horizon=`, `/benchmark/{city}`, and `/benchmark/rain`:
    valid-time aligned (`source_timestamp + horizon_hours`) temperature (vs AEMET) and
    probabilistic rain (Brier, skill, hit rate) verification using bulk range queries.
  - `GET /api/v1/metrics`: JSON or Prometheus exposition (`text/plain; version=0.0.4`) with
    sanitized `database.indexes` status and exact `2000 ms` p95 latency bucket.
- **Cache isolation & bounded queries**: `core_cache` holds only bounded low-cardinality hot
  routes (`<= 114` max keys `< 128`); high-cardinality parameterized routes
  (`analytics:diurnal:{days}`, `models:verification`, `benchmark:summary`, `models:shadow`)
  route to `proxy_cache`, and `map:spain-live` owns a dedicated 1-slot cache. CSV query params
  enforce `max_length=2048` (`cities`), `max_length=256` (`fields`), and raw comma-part count
  `<= 60` before deduplication.
- **Index discipline**: every Mongo sort stays index-backed (`city`-prefixed on weather/feature/
  prediction collections; `{model_name: 1, timestamp: -1}` and `{stage: 1, timestamp: -1}` on
  `model_registry`; never a standalone global `{timestamp: -1}` index, enforced by
  `tests/integration/test_mongo_index_sort.py`). Redundant indexes (such as
  `prediction_errors.target_timestamp_-1`) are retired via `OBSOLETE_INDEXES`.
- **Router DI**: routers talk to repositories/services strictly through `Depends(...)` so all
  **479** backend tests stay 100% offline with fakes and `httpx.MockTransport`.

## Pipeline

```text
scripts/ingest_weather.py (54 stations, live) ──────┐
scripts/backfill_historical_data.py ────────────────┤
                                                    ▼
                    pipeline/features.py ─► weather_features (26 compact base fields; 9x smaller)
                    (merge_asof <=15m, on-the-fly physics & np.einsum upwind advection)
                                                    ▼
                    pipeline/train.py ─► model_registry + GridFS (joblib-v1 compress=3 + SHA-256)
                    (24h purge, parallel temp||rain, ResidualBlend CQR, Platt/isotonic rain calib)
                                                    │
                                                    ▼
                    pipeline/inference.py ◄─────────┘ (mixed-tail materialization + 54-city coverage)
                             ├─► weather_predictions (Champions)
                             └─► model_shadow (Challenger A/B)
                                           │
           ┌───────────────────────────────┴───────────────────────────────┐
           ▼                                                               ▼
pipeline/verify.py ─► prediction_errors (360 B)                pipeline/drift.py ─► drift_reports
(<=15m live match, excl. ERA5, temp + rain)                    (quantile PSI, KS, 1D Wasserstein)
```

- `pipeline/settings.py` owns collection names (`raw_weather`, `weather_features`,
  `weather_predictions`, `prediction_errors`, `drift_reports`, `model_registry`, `cities`),
  retention (`RETENTION_DAYS = 180`), `ARTIFACT_FORMAT = "joblib-v1"`, and model grids.
- `pipeline/features.py` writes compact 26-field base telemetry documents to `weather_features`
  and materializes derived lags, rolling windows, physics (`q`, `(u, v)`, dew-point depression,
  wind shear, 3h/6h tendencies, solar geometry), and vectorized `np.einsum` upwind spatial
  advection (Canarias pairwise-isolated from Iberia) on the fly via `materialize_ml_features()`.
  Row-wise target/feature fill handles mixed legacy-wide and compact collections.
- `pipeline/train.py` enforces 24 h purged temporal splits (`train -> val -> test`), parallel
  `temp || rain` threads, stationary residual temperature blending (`ResidualBlendRegressor`)
  with out-of-sample 80% CQR intervals, and calibrated rain probabilities (`ece`, `log_loss`,
  `brier_uncalibrated`, 10-bin `reliability_bins`).
- `pipeline/inference.py` verifies SHA-256 digests (`pipeline/artifacts.py`) prior to unpickling,
  materializes derived features whenever any requested column is missing or `NaN` on newest
  rows, and tracks full 54-station coverage (`expected_cities`).
- `pipeline/verify.py` writes compact 17-key / ~360 B `prediction_errors` documents; `pipeline/drift.py`
  writes bounded quantile PSI / KS / Wasserstein reports to `drift_reports`.
- `scripts/promote_model.py`, `scripts/prune_models.py` (`KEEP_SUPERSEDED = 2`), and
  `scripts/backup_mongo.py` (including GridFS `fs.files`/`fs.chunks`) enforce lifecycle safety.
  `tests/unit/test_storage_budget.py` verifies 54-city Atlas M0 steady state at `~356.0 MiB`
  primary (`69.5%`) / `~373.1 MiB` worst-case (`72.9%` < `90%` guard).

## Frontend layers

```text
app/            router, ErrorBoundary, preferences (3 desktop nav layouts), AppShell, feature registry, queryClient
features/<x>/   one product area:
                  overview/   full-bleed 3D Atlas + draggable/resizable StationTable (5 cols)
                  station/    CurrentConditions, unified HistoryChart, co-equal Temp/Rain LatestPrediction
                  dashboard/  /panel (10 widgets, 4 templates, AddWidgetDialog gallery, pointer drag + FLIP)
                  system/     /sistema (3 tabs: Modelos + ModelDiffArena, Observabilidad + 7-node DAG, Temp+Rain Benchmark)
                  settings/   /ajustes (units, theme, 3 accents, density, navLayout, spatial reset, tables)
components/     presentational and reusable:
                  ui/         Panel, Button, Segmented, Feedback, TableControls, DraggableTableHeader
                  spatial/    SpatialWorkspaceProvider, useFloatingWindow, FloatingWindow, DraggableDialog (portaled), KeyboardShortcutsWindow
                  charts/     HistoryChart, TimeSeriesChart, BenchmarkChart, ResidualChart, ClimateViewsDialog (8 views),
                              MeteogramChart, WindRose, DiurnalHeatmap, ComfortChart, BarometerGauge, SolarClock,
                              RangeCompareChart, ModelAccuracyWidget
                  benchmark/  MetricsCompare, AemetNotice
                  shell/      StationSearch (Global Command Palette), ThemeToggle
                  map/        StationMap + 3D WebGL2 Atlas engines:
                                wind-advection.ts, wind-gl-layer.ts, urban-wind-grid.ts,
                                clouds-gl-layer.ts, weather-gl-layer.ts, weather-field.ts,
                                spatial-field.ts, contour-engine.ts, scalar-gl-layer.ts,
                                spain-live.ts, terminator.ts, ml-data.ts,
                                MapStudioDock.tsx, MapScaleBar.tsx, StationPopup.tsx,
                                MlHorizonControls.tsx, AtmosphericProbe.tsx, MobileMapLayers.tsx,
                                radar-engine.ts, aircraft-extrapolator.ts, weather-icons.ts,
                                layer-catalog.ts (16 togglable + stations), layer-engine.ts, use-layer-prefs.ts
api/            /api/v1 fetch client (ErrorEnvelope-aware), generated.ts, Zod schemas, cache.ts, contract.test.ts
lib/            pure helpers & physics: format (PRECISION), weather, ramps, spring.ts, spatial.ts,
                meteogram.ts, solar.ts, barometer.ts, meteo-comfort.ts, chart-theme.ts, models.ts, table-columns.ts
hooks/          generic React hooks (useDraggableColumns, useTableColumns, useFreshness, useStationSelection, useCoarsePointer, ...)
```

Boundary rules (enforced by `frontend/src/test/architecture.test.ts`):

| Rule | Why |
| --- | --- |
| `components/**` must not import `@/features/**` | shared components stay reusable across routes |
| `lib/**` must not import `@/components/**` or `@/features/**` | domain math and spring/spatial physics stay pure and testable without React |
| `hooks/**` must not import `@/features/**` | hooks stay generic or live inside their owning feature |
| `features/<x>/**` must not import `features/<y>/**` | prevents cross-feature coupling; promote shared code down a layer |
| only `src/app/**` composes features | the router and feature registry own route composition |

Design & bundle rules (enforced by `frontend/src/test/design-system.test.ts` and CI):

- Scans `components/{ui,spatial,charts,shell,benchmark,map}` and `features/` for banned
  utilities (gradients, `backdrop-blur`, glows, extra shadows outside `--shadow`/`--shadow-sheet`/`--shadow-window`,
  oversized radii/text above the 32 px display ceiling, `transition-all`, `animate-pulse`) and
  ad-hoc display formatting (`.toFixed()`, inline `new Intl.*`, local precision literals outside
  `PRECISION`).
- Enforces typography (`Bricolage Grotesque` + `Source Sans 3` + `IBM Plex Mono`, self-hosted
  WOFF2, only Source Sans 3 preloaded), `viewport-fit=cover`, cell-level `tr.row-hover > td`
  with fine-pointer hover guard (banning `.row-hover::before`), and WCAG 2.2 AA `>= 4.5:1`
  contrast for `--fg`/`--fg-2`/`--fg-3` and all 3 accents (`cielo`, `oceano`, `teja`) in light
  and dark themes.
- Code splitting: `vite.config.ts` routes immutable `react` (`263.52 kB` / `83.66 kB` gz) and
  `data` (`54.23 kB` / `12.36 kB` gz) vendor chunks; `StationMap` (`224.37 kB` / `68.16 kB` gz),
  `maplibre`, `TimeSeriesChart`, and `/sistema` heavy tabs (`ObservabilityPanel`, `BenchmarkPanel`)
  are lazy-loaded. CI verifies `<= 2` `modulepreload` links in `dist/index.html` (`2`) and entry
  `index.js <= 320 kB` (`165.88 kB` raw / `52.51 kB` gz).

## Contracts and their owners

| Contract | Document | Enforced by |
| --- | --- | --- |
| API JSON & OpenAPI types | `docs/api-contract.md`, `backend/openapi.json` | `backend/app/schemas/` + `make contract` + `frontend/src/api/contract.test.ts` |
| Model artifact & SHA-256 integrity | `docs/model-lifecycle.md` | `pipeline/artifacts.py`, `tests/unit/test_artifacts.py` |
| Online covariate drift | `pipeline/drift.py` | `tests/unit/test_drift.py`, `backend/tests/test_mlops_and_map.py` |
| Closed-loop live verification | `pipeline/verify.py` | `tests/unit/test_verify.py`, `backend/tests/test_mlops_and_map.py` |
| 54-city Atlas M0 storage budget | `docs/runbook-storage-retention.md` | `tests/unit/test_storage_budget.py` |
| Repository layer boundaries | `docs/architecture.md` | `tests/unit/test_layout.py`, `frontend/src/test/architecture.test.ts` |
| Design tokens, WCAG AA & motion | `DESIGN.md`, `docs/design/{ui-v2,map-v3}.md` | `frontend/src/test/design-system.test.ts` |
| Quality meter semantics | `weather_repo._city_quality` | `backend/tests/test_weather_repo.py` |
| Deploy budget & caching | `netlify.toml`, `render.yaml` | path-scoped `ignore` / `buildFilter`, verified locally |

## Adding things

- **Endpoint**: `backend/app/schemas/<area>.py` -> `repositories/<area>_repo.py` ->
  `routers/<area>.py` (`response_model`, `cached_json` + rate limit if public write/proxy) ->
  `backend/tests/` -> `make contract` -> `frontend/src/api/schemas.ts` & `contract.test.ts`.
- **Page / feature**: `frontend/src/features/<area>/<Area>Page.tsx` + `queries.ts` (cadences
  from `api/cache.ts`), lazy route in `app/routes.tsx`, entry in `app/registry.ts`.
- **Primitive, spatial window or chart**: `components/{ui,spatial,charts}`, token-only styling
  using `PRECISION` and `var(--...)`, Vitest coverage + `design-system.test.ts` pass.
- **Map layer**: declare once in `components/map/layer-catalog.ts`, wire renderer in
  `layer-engine.ts` / `StationMap.tsx`, add pure engine unit tests under `components/map/`.
- **Pipeline stage**: a `pipeline/<stage>.py` module with `main()`, retry-wrapped Mongo I/O via
  `pipeline/mongo_retry.py`, unit tests in `tests/unit/test_<stage>.py`, invoked via
  `.github/workflows/ml-pipeline.yml` and surfaced in `scripts/pipeline_summary.py`.
