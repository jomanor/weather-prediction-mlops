# MeteoML: Weather Prediction & MLOps Platform

Meteorological forecasting, 3D WebGL2 spatial map, and MLOps platform covering
ingestion across **54 official Spanish weather stations** (all 50 provincial
capitals, Ceuta, Melilla, El Ejido, and Paterna) plus a **120-city live Spain
network**, time-aligned atmospheric feature engineering with vectorized upwind
advection, multi-horizon residual and probabilistic modeling (`+1h` to `+24h`),
closed-loop temperature and rain verification, a FastAPI serving tier, and a
React interface benchmarking production champions against official AEMET
forecasts.

Core invariant: **the UI never invents data.** Every figure on screen comes from
MongoDB, Open-Meteo, AEMET OpenData, OpenSky/RainViewer, or an explicit
physical/statistical formula. When an upstream or horizon is missing, the field
stays `null` and the interface reports that state directly.

---

## Verified Quality Snapshot

| Verification Gate | Result | Scope |
| --- | --- | --- |
| Automated test suite | **2,040 passing** | `479` backend pytest + `689` pipeline/ops/integration pytest (`6` live-Mongo skips offline) + `872` frontend Vitest (`121` files) |
| Static analysis & formatting | **0 errors, 0 warnings** | `ruff`, `black --check` (`135` files), `mypy` (`51` backend files), `tsc -b --noEmit` / `tsc --noEmit`, `oxlint` (`285` files, `99` rules) |
| API contract verification | **Compile-time proven** | `backend/openapi.json` (`179,471` B, `48` paths, `69` schemas) synced to `frontend/src/api/generated.ts` + Zod `contract.test.ts` (`17/17`) |
| Frontend entry bundle | **168.68 kB** (`53.42 kB` gzip) | CI cap `320 kB`; `2` `modulepreload` chunks (`react` + `data`); `index.css` `79.37 kB` (`15.16 kB` gz, `0` `transition-all`); built in `6.41s` |
| Atlas 3D Map lazy chunk | **240.65 kB** (`73.94 kB` gzip) | 4 native WebGL2 custom layers (`WindGlLayer` 3D, `CloudsGlLayer`, `WeatherFxGlLayer`, `ScalarGlLayer`) with shared `256x256` pre-baked periodic FBM texture & `MapAnimationPacer` + `MapStudioDock` + `MapScaleBar` |
| Atlas M0 storage budget | **356.0 MiB primary** (`69.5%`) | 54-city steady-state (`373.1 MiB` / `72.9%` worst-case < `90%` guard) via 9x `weather_features` compaction |

---

## System Components

### 1. MLOps Pipeline, 54-City Scale & Modeling

- **Compact wall-clock temporal features & upwind advection (`pipeline/features.py`)**:
  replaces row-offset shifts with `pd.merge_asof` (`<= 15 min` tolerance); stores
  compact 26-field `weather_features` documents (9x smaller on Atlas M0) and
  materializes derived physics on the fly (`materialize_ml_features`, including
  row-wise mixed legacy/compact target and feature fill): Bolton specific
  humidity `q`, Cartesian wind `(u, v)`, dew-point depression, 80m-10m wind shear,
  3h/6h pressure/temperature tendencies, CAPE, elevation, cyclical `hour`/`dow`/`doy`,
  and vectorized `np.einsum` upwind spatial advection (with Canarias isolated from
  Iberia).
- **Leak-free residual & probabilistic training (`pipeline/train.py`)**:
  enforces 24 h purged temporal splits (`train -> val -> test`), train-only feature
  presence filtering, and parallel `temp || rain` execution. Temperature champions
  use `ResidualBlendRegressor` (`delta_T = T(t+h) - T(t)`, `compress=3`) with
  out-of-sample **Conformalized Quantile Regression (CQR)** producing honest 80%
  heteroscedastic intervals (`[temp_lower, temp_upper]`). Rain models calibrate
  probabilities via `CalibratedClassifierCV(FrozenEstimator(...))` Platt/isotonic
  recording ECE, log-loss, Brier score, and 10-bin reliability curves.
- **Closed-loop verification & online drift (`pipeline/verify.py`, `pipeline/drift.py`)**:
  scores served predictions against nearest live observations (`<= 15 min`,
  excluding ERA5 reanalysis) for both temperature and rain into compact 360 B
  `prediction_errors` docs, tracks full 54-city registry coverage in
  `pipeline/inference.py`, and monitors online covariate drift via quantile PSI,
  two-sample KS, and 1D Wasserstein distance in `drift_reports`.
- **Governance, integrity & backups**: evidence-gated Champion-Challenger
  promotion (`scripts/promote_model.py --all`), live shadow A/B tracking
  (`model_shadow`), SHA-256 pre-unpickle artifact verification
  (`pipeline/artifacts.py`, `joblib-v1`), 2-deep rollback pruning
  (`scripts/prune_models.py`), and weekly GridFS-inclusive MongoDB backups
  (`scripts/backup_mongo.py`, `.github/workflows/backup.yml`).

### 2. 3D WebGL2 Weather Map

- **Full-bleed canvas & floating controls (`StationMap.tsx`, `MapStudioDock.tsx`, `MapScaleBar.tsx`)**:
  edge-to-edge `.map-workspace` (`100%` width on desktop and mobile) with a floating
  3-tab `MapStudioDock` (`Capas` 2-col cards with `exclusiveGroup: 'surface'`,
  `Escena` 2D/3D + basemaps + weather preview + camera presets, `Orden` drag Z-order
  and opacity), GPU cursor pip in `MapScaleBar` (with imperial MAE conversion), and
  ResizeObserver viewport re-clamping across floating panels.
- **Four native MapLibre WebGL2 Custom Layers (60 FPS architecture)**:
  - **`WindGlLayer` 3D (`wind-advection.ts`, `wind-gl-layer.ts`, `urban-wind-grid.ts`)**:
    zero-allocation SoA RK2 midpoint engine (`550` desktop / `320` coarse or low-core
    ribbons, `10`-step trails, `STREAM_DRAW` VBO orphaning, frozen advection while
    `map.isMoving()` for zero-CPU Mercator-locked pan/zoom) with debounced urban
    building aerodynamic deflection at zoom 13+, `visibilitychange` recovery, and
    static streamlines (`0` rAF) under reduced motion.
  - **`CloudsGlLayer` & `WeatherFxGlLayer` (`noise-texture.ts`, `clouds-gl-layer.ts`, `weather-gl-layer.ts`, `weather-field.ts`)**:
    volumetric clouds and live rain, storm, mist, snow, and sun effects driven by a
    shared session-cached `256x256` RGBA8 pre-baked periodic FBM noise texture (`GL_REPEAT`
    + mipmaps) and `< 4 KB` station textures with immediate inactive-fragment `discard`
    and dual-phase flow-map advection.
  - **Coordinated `MapAnimationPacer` & Retina budget (`map-animation-pacer.ts`, `StationMap.tsx`)**:
    replaces per-layer repaint loops with a single EMA-adaptive rAF pacer (60 Hz
    target, 30 Hz under load or pitched 3D urban views, 24 Hz clouds-only, 0 extra
    repaints during `map.isMoving()` or `document.hidden`) and capped `pixelRatio`
    (`<= 1.5` desktop / `<= 1.25` coarse or low-core).
  - **`ScalarGlLayer` + Barnes contours (`spatial-field.ts`, `contour-engine.ts`, `scalar-gl-layer.ts`)**:
    Barnes objective analysis across Iberia, Baleares, and Canarias with ocean
    `smoothstep` feathering, 220 ms horizon crossfade, Marching Squares + Chaikin
    vector Isobars (`2 hPa`, `A`/`B` centres) and Isotherms (`2 degC`), covering
    `thermal`, `apparent`, `humidity`, `barometric`, `ml-skill` (Delta T / MAE +
    80% conformal rings), and `ml-rain`.
- **120-city Spain Live & telemetry overlays**: `GET /api/v1/map/spain-live`
  (Open-Meteo batched with isolated 600s TTL cache), NOAA solar day/night
  `terminator`, `AtmosphericProbe` (rAF refs, 0 React commits), crossfading
  RainViewer radar (`radar-engine.ts`), and 30 fps dead-reckoning OpenSky aircraft
  kinematics (`aircraft-extrapolator.ts`). Basemap switches use `{ diff: false }` +
  `styleReadyRef` to preserve every WebGL2 and station layer.

### 3. FastAPI Backend & SRE

- **Unified caching, GZip compression, DoS isolation & HTTP contract**: canonical `/api/v1` surface
  (route-gated, percent-encoded RFC 8594 `Deprecation`/`Link` headers on `/api`),
  `GZipMiddleware(minimum_size=500, compresslevel=5)` inside `HeadToGet` preserving
  `HEAD`/`GET` parity and proxy-suffixed `-gzip` ETags, single-encode `cached_json`
  with `stale-while-revalidate` on aggregate routes + strong ETag/304 + memory-lean
  single-flight `TTLCache` (`slots=True`, expired-entry sweep, dropping redundant
  Pydantic object graphs) split into bounded `core_cache`, `proxy_cache` (`64`),
  and a dedicated single-slot `SpainLiveService.response_cache` protecting
  Open-Meteo's quota. Spanish diacritic-insensitive city sorting (`Ávila` under `A`),
  bounded CSV query lengths (`max_length=2048` on `cities`, `max_length=256` on
  `fields`, raw comma-part cap `<= 60`), index-backed sorts with `max_time_ms`,
  and non-mutating `HeadToGet` ASGI middleware.
- **Defense in depth**: inner `UnhandledExceptionMiddleware` inside
  `CORSMiddleware` (CORS-safe 500s + typed `ErrorEnvelope`), `SecurityHeadersMiddleware`,
  LRU-bounded SHA-256 `TokenBucketLimiter` on rightmost trusted `X-Forwarded-For`
  hop, AEMET `*.aemet.es` SSRF allowlist + `CircuitBreaker` (immediate 429 cooldown
  without extra retries or cooldown overwrite), sanitized `/metrics` index status,
  and `httpx` logger silenced to `WARNING`.
- **Observability & Rain/Temp Benchmarks**: `GET /api/v1/metrics` (JSON and
  Prometheus exposition with `2000 ms` p95 bucket), `/api/v1/models/{verification,shadow,drift}`,
  horizon-scoped valid-time `/api/v1/benchmark?horizon=H`, and dedicated
  `GET /api/v1/benchmark/rain` evaluating calibrated rain models on Brier score,
  skill, and hit rate.

### 4. Frontend Workspace, Charts & MLOps Panel

- **Navigation & floating windows (`components/spatial/`, `components/shell/`, `app/AppShell.tsx`)**:
  5 primary routes (`Resumen`, `Estación`, `Sistema`, `Mi panel`, `Ajustes`),
  3 desktop navigation layouts (`Barra lateral` `w-60`, `Barra superior`, `Barra
  compacta` `w-16`), global `Cmd/Ctrl+K` & `/` command palette (`StationSearch`
  with microtask-deferred cache subscriptions and `exclusiveGroup: 'surface'` layer
  toggles), portaled `DraggableDialog`, `FloatingWindow`, `?` `KeyboardShortcutsWindow`,
  cooperative topmost-first `Escape` dismissal, and direct table column drag-reorder
  and border resize (`useDraggableColumns`). Units (`°C / °F`) live exclusively in
  `/ajustes`.
- **Station view & meteorological views (`/estaciones`, `/panel`)**:
  unified Temp + 80% CI + Rain mm + ML Rain % `HistoryChart`, Temp & Rain ML
  forecast blocks in `LatestPrediction` (dynamic champion names, 50% threshold
  meter, collapsible lineage), draggable 8-view `ClimateViewsDialog` with WAI-ARIA
  tablist arrow navigation (`MeteogramChart` with peak-prioritized `>= 30 px` rain
  label spacing, `WindRose`, `DiurnalHeatmap`, `ComfortChart`, `BarometerGauge`,
  `SolarClock`, `RangeCompareChart`, `ModelAccuracyWidget`), and `/panel` with a
  draggable `AddWidgetDialog` gallery, 4 starter templates, direct pointer
  drag-and-drop card reordering (with FLIP cleanup & `pointercancel` safety),
  and `1x`/`2x` span toggles.
- **MLOps Workbench (`/sistema`)**: 3 tabs: `Modelos` (2x5 `ChampionMatrix`,
  sortable/resizable registry, dockable/floating Champion vs Challenger
  `ModelDiffArena` with 6 promotion gates), `Observabilidad` (interactive 7-node
  `PipelineDag`, 10-bin `CalibrationReliabilityChart`, `ConformalCoverageCard`,
  Spanish-labeled `FeatureDriftChart`, 54-station `DataQualityMeter`, live
  `ServiceSloPanel`), and `Benchmark` (`Ambos` / `Temperatura` / `Lluvia` with
  diverging `ResidualChart` and `RainBenchmarkSection`).
- **Automated guardrails**: `frontend/src/test/design-system.test.ts` (compact
  32 px display ceiling, WCAG 2.2 AA `>= 4.5:1` across light/dark and 3 accents,
  3-token shadow triad, cell-level `tr.row-hover > td`), `architecture.test.ts`,
  and `tests/unit/test_layout.py`.

---

## Architecture

```mermaid
flowchart TD
    OM["Open-Meteo API (54 stations + 120 Spain Live)"] --> ING["scripts/ingest_weather.py & backfill (GitHub Actions)"]
    ING --> RAW["MongoDB Atlas: raw_weather"]
    RAW --> FEAT["pipeline/features.py (merge_asof, 26-field compaction, upwind advection)"]
    FEAT --> FCOL["MongoDB: weather_features"]
    FCOL --> TRAIN["pipeline/train.py (24h purge, parallel temp||rain, ResidualBlend CQR, calib)"]
    TRAIN --> REG["MongoDB: model_registry & GridFS (SHA-256 joblib-v1 compress=3)"]
    FCOL --> INF["pipeline/inference.py (Champions + Shadow A/B + 54-city coverage)"]
    REG --> INF
    INF --> PRED["MongoDB: weather_predictions & model_shadow"]
    PRED --> VER["pipeline/verify.py & pipeline/drift.py"]
    RAW --> VER
    VER --> OBS["MongoDB: prediction_errors (360 B) & drift_reports"]

    RAW --> API["FastAPI Backend (/api/v1, cached_json, isolated caches, Prometheus)"]
    FCOL --> API
    REG --> API
    PRED --> API
    OBS --> API
    OM --> API
    AEMET["AEMET OpenData (54 INE codes, SSRF allowlist & circuit breaker)"] --> API
    OSKY["OpenSky Network (rate-limited proxy)"] --> API

    API --> EDGE["Netlify Edge Proxy (/api/*) & Unprivileged Nginx"]
    EDGE --> SPA["React 19 + TypeScript SPA (3D WebGL2 Weather Atlas & Spatial OS)"]
    RV["RainViewer Radar & CARTO Basemaps"] --> SPA
```

---

## Repository Layout

```text
weather-prediction-mlops/
├── backend/                        # FastAPI service (/api/v1 + deprecated /api)
│   ├── app/
│   │   ├── main.py                 # App factory, middleware stack, lifespan
│   │   ├── core/                   # cache, http_cache, metrics, rate_limit, resilience, security, errors, cities (54)
│   │   ├── db/                     # Motor client lifecycle, timeouts, compound indexes
│   │   ├── schemas/                # Pydantic v2 contracts (metrics, MLOps telemetry, rain benchmark, spain-live)
│   │   ├── repositories/           # Indexed MongoDB queries & aggregations per collection
│   │   ├── services/               # AEMET client (54 INE), SpainLiveService (120 cities), benchmark maths, OpenSky, geo
│   │   └── routers/                # health, cities, weather, map, predictions, benchmark, models, analytics, metrics
│   ├── openapi.json                # Generated OpenAPI schema (48 paths, 69 schemas; synced via `make contract`)
│   ├── requirements-runtime.txt    # Minimal production container dependencies
│   ├── tests/                      # 479 offline pytest tests (fakes + httpx.MockTransport)
│   └── Dockerfile                  # Non-root python:3.13-slim image
├── frontend/                       # React 19 + TypeScript + Tailwind v4 (Vite)
│   ├── public/fonts/               # Self-hosted WOFF2 (Bricolage Grotesque, Source Sans 3, IBM Plex Mono)
│   ├── src/
│   │   ├── api/                    # /api/v1 client, generated OpenAPI types, Zod schemas, contract tests (17)
│   │   ├── app/                    # AppShell (3 desktop layouts), ErrorBoundary, feature registry, preferences, routes
│   │   ├── components/             # ui/, spatial/, charts/ (8 meteorological views), benchmark/, shell/, map/ (3D WebGL2)
│   │   ├── features/               # overview, station, dashboard (/panel), system (/sistema), settings (/ajustes)
│   │   ├── hooks/                  # useDraggableColumns, useTableColumns, useFreshness, useCoarsePointer, ...
│   │   ├── lib/                    # format (PRECISION), weather, ramps, spring, spatial, meteogram, solar, barometer
│   │   └── test/                   # design-system.test.ts, architecture.test.ts, query-cache.test.tsx
│   ├── nginx.conf                  # Non-root :8080 SPA fallback, security headers, /api proxy
│   └── Dockerfile                  # nginxinc/nginx-unprivileged:1.27-alpine
├── pipeline/                       # pandas + scikit-learn stages
│   ├── features.py                 # Wall-clock merge_asof, 26-field compaction, on-the-fly physics & upwind advection
│   ├── train.py                    # 24h purged splits, parallel temp||rain, ResidualBlend CQR, rain calibration
│   ├── inference.py                # SHA-256 verified scoring, mixed-tail materialization, 54-city coverage & shadow A/B
│   ├── verify.py                   # Closed-loop live temperature & rain verification (360 B prediction_errors)
│   ├── drift.py                    # Online covariate drift (PSI, KS, Wasserstein)
│   └── artifacts.py                # joblib-v1 (compress=3) payload & SHA-256 integrity contract
├── scripts/                        # spain_cities (54), ingest, backfill, promote_model, prune_models, backup_mongo, sync_to_atlas, pipeline_summary, watchdog
├── tests/                          # 689 root pipeline/scripts/integration pytest tests
├── docs/                           # architecture.md, api-contract.md, model-lifecycle.md, handoff.md, design/, runbooks
├── .github/workflows/              # ci, ml-pipeline, ingest, backfill, backup, retention-check, uptime, watchdog, loadtest
├── docker-compose.yml              # Local stack (MongoDB, FastAPI, Nginx; optional `--profile mlops` MLflow)
├── netlify.toml                    # Path-scoped frontend deploy + edge /api proxy
├── render.yaml                     # Render blueprint for FastAPI backend
├── DESIGN.md                       # Design system specification & tokens
└── Makefile                        # Bootstrap, dev servers, tests, lint, coverage, OpenAPI sync
```

---

## Live Benchmark vs AEMET

The validation surface compares observed and predicted series aligned strictly on
forecast **valid time** (`source_timestamp + horizon_hours`) across horizons
`+1h` to `+24h` for both **Temperature** and **Rain**:

| Series | Source |
| --- | --- |
| Observado | Live Open-Meteo observations stored in MongoDB (`raw_weather`) |
| Modelo | Active production champion per `(target, horizon)` served from `weather_predictions` |
| AEMET | AEMET OpenData hourly municipal forecast across all 54 INE codes (SSRF-allowlisted, circuit-broken, cached) |

`GET /api/v1/benchmark/{city}?hours=24&horizon=1`,
`GET /api/v1/benchmark?hours=24&horizon=1`, and
`GET /api/v1/benchmark/rain?hours=72&horizon=1` return aligned series, MAE, RMSE,
bias, signed residuals (`Predicción − observado`), rain Brier/Skill/hit-rate, and
national win-rate counts. If AEMET is unreachable or `AEMET_API_KEY` is unset,
`aemet.available` is `false` with an explicit diagnostic reason and no synthetic
stand-in curve.

---

## Quick Start

### Local Development

```bash
make install                  # bootstrap .venv (Python 3.13) + backend/pipeline/scripts deps + frontend npm ci

make dev-api                  # FastAPI on http://127.0.0.1:8000 (auto-reload)
make dev-web                  # Vite on http://127.0.0.1:5173 (proxies /api -> :8000)
```

### Full Stack (Docker Compose)

```bash
cp .env.example .env          # set MONGO_USERNAME, MONGO_PASSWORD, MONGO_URI, optional AEMET_API_KEY
make up                       # MongoDB (healthchecked) + FastAPI (:8000) + unprivileged Nginx (:8080)

# Optional MLflow tracking side-channel:
docker compose --profile mlops up -d
```

| Service | URL | Notes |
| --- | --- | --- |
| Frontend (Nginx) | `http://localhost:8080` | Unprivileged container, proxies `/api` to FastAPI |
| API | `http://127.0.0.1:8000` | Canonical prefix `/api/v1` |
| OpenAPI docs | `http://127.0.0.1:8000/docs` | Swagger UI |
| Metrics (JSON / Prometheus) | `http://127.0.0.1:8000/api/v1/metrics` | Append `?format=prometheus` for text exposition |
| MLflow (opt-in) | `http://127.0.0.1:5000` | Started only with `--profile mlops` |

---

## Configuration

`.env` at the repo root is the single gitignored local environment file (tracked
template: `.env.example`). Never `source .env` directly if passwords contain
special characters such as `&`.

| Variable | Used by | Default | Notes |
| --- | --- | --- | --- |
| `MONGO_URI` | backend, pipeline, scripts | `mongodb://localhost:27017` | `MONGO_URL` accepted for compatibility |
| `MONGO_DB` | backend, scripts, compose | `weather_db` | Database name |
| `MONGO_USERNAME` / `MONGO_PASSWORD` | docker-compose, sync | none | Required for local Mongo container; no hardcoded fallback |
| `CORS_ORIGINS` | backend | `http://localhost:5173` | Comma-separated allowlist (`allow_credentials=False`) |
| `AEMET_API_KEY` | backend | unset | Required for live AEMET benchmark comparison |
| `CITY_WRITES_TOKEN` | backend | unset | Bearer token enabling `POST`/`DELETE /api/v1/cities` (unset = `503`) |
| `AIR_TRAFFIC_ENABLED` | backend | `true` | Enables `/api/v1/map/aircraft` proxy |
| `AIR_TRAFFIC_PROVIDER` | backend | `auto` | Aircraft upstream: `auto` (adsbfi→adsblol via Netlify edge), `adsbfi`, `adsblol`, or `opensky` |
| `MLFLOW_TRACKING_URI` | pipeline (opt-in) | unset | Optional lazy side-channel; GridFS + `model_registry` are canonical |
| `VITE_API_BASE_URL` | frontend | `/api/v1` | Override only when pointing outside the same-origin proxy |

---

## Testing, Linting & Contract Sync

```bash
make test          # backend (479) + pipeline unit/ops (689) + frontend Vitest (872)
make lint          # ruff + black --check (backend scripts pipeline tests) + tsc + oxlint
make coverage      # backend + pipeline/scripts pytest coverage reports
make contract      # regenerate backend/openapi.json and frontend/src/api/generated.ts

# Individual suites (bare root pytest is scoped to `tests/` via pyproject.toml):
.venv/bin/python -m pytest backend/tests -q
.venv/bin/python -m pytest -q
.venv/bin/python -m mypy backend/app
cd frontend && npm test && npm run build
```

Backend tests run completely offline via dependency-overridden fakes and
`httpx.MockTransport` (including real ISO-8859-15 AEMET fixtures). Pipeline unit
and `mongomock` tests run offline; 6 integration tests run automatically when
`MONGO_URI` points to a live MongoDB instance (such as CI's `mongo:6` service).

---

## Deployment & Operations

- **Frontend (Netlify)**: `netlify.toml` builds `frontend/` on Node 22 and
  publishes `frontend/dist`. Path-scoped `ignore` skips builds automatically
  when commits do not touch `frontend/` or `netlify.toml`. `/api/*` proxies at
  the edge to the Render FastAPI service; `/assets/*` and `/fonts/*` are served
  with immutable 1-year caching, `/` and `/index.html` with `no-cache`, plus
  HSTS, `X-DNS-Prefetch-Control: on`, and `preconnect`/`dns-prefetch` hints for
  map tile CDNs. The SPA survives Render free-tier cold starts via a `28 s`
  request timeout, 3-attempt exponential transient backoff (`2 s / 4 s / 8 s`,
  skipping deterministic 4xx), Zod-validated `localStorage` warm snapshots
  (`meteoml.snap.v1.*`, `meteoml.spain-live.v1`), and non-blocking `<StationMap>`
  first paint.
- **Backend (Render)**: `render.yaml` deploys `backend/Dockerfile`
  (`python:3.13-slim`, non-root user, `MALLOC_ARENA_MAX=2`, single-worker Uvicorn
  with `--limit-concurrency 64 --no-access-log`, `TRUSTED_PROXY_HOPS=2`, minimal
  `requirements-runtime.txt`), probing `GET /api/v1/health`, rebuilding only when
  `backend/**` or `render.yaml` change, and kept warm by 12-min offset compressed
  `/api/v1/*` probes in `.github/workflows/uptime.yml`.
- **Data & MLOps Automation (GitHub Actions + MongoDB Atlas)**:
  `ml-pipeline.yml` separates serving (`ml-pipeline-serving`: hourly ingest,
  incremental compact features, inference, verification) from retraining
  (`ml-pipeline-train`: nightly parallel `temp || rain` retrain + prune, weekly
  `--full` feature rebuild). Weekly `.github/workflows/backup.yml` archives
  collections and GridFS model chunks with SHA-256 manifest verification.
  Operational runbooks and architecture rules live in
  [`docs/architecture.md`](docs/architecture.md) and
  [`docs/handoff.md`](docs/handoff.md).
