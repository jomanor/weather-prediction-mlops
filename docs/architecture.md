# Architecture

How the repository is organised, what each layer may import, and where a new piece of work
belongs. Every rule here that can be checked is checked by a test; the test name is listed so a
failure tells you which document to read.

```
                 ┌────────────── GitHub Actions ──────────────┐
  hourly  ─────► │ ingest ─► backfill ─► features ─► train ─► inference ─► prune │ ─────► MongoDB Atlas
  events         └──────────────────────────────────────────┘            │
                                                                         ▼
  browser ──► Netlify (static SPA + /api edge proxy) ──► Render (FastAPI) ──► Atlas
                                        │                    ▲
                                        └──── Netlify Blobs (AEMET benchmark cache)
```

## Top level

| Path | Owns | Never does |
| --- | --- | --- |
| `backend/app` | the HTTP API: routers, repositories, schemas, cross-cutting `core` | training, feature engineering, touching Open-Meteo |
| `pipeline/` | the offline jobs: `features`, `train`, `inference`, artifact/registry contract | serving HTTP, reading request state |
| `scripts/` | one-shot and scheduled entry points (ingest, backfill, promote, prune, watchdog, summary) | importing anything from `backend.app` except `core` (thresholds, city registry) |
| `frontend/src` | the SPA | deriving data the API could send |
| `tests/` (root) | pipeline unit + integration tests against real Mongo | backend HTTP tests (those live in `backend/tests`) |
| `docs/` | decisions, contracts, handoff | being the only copy of a contract |
| `.github/workflows` | scheduling and gates | business logic (commands call `scripts/`, `pipeline/`, `backend`) |

`app.core` is the shared contract: thresholds and the city registry are read by the API *and* by
`pipeline/`/`scripts/`. The reverse direction is a defect — `tests/unit/test_layout.py` fails if
anything under `backend/app` imports `pipeline` or `scripts`, if an offline job reaches past
`app.core`, or if frontend code imports a Python module.

## Backend layers

```
routers/        HTTP shape: status codes, query params, response_model   (max ~240 lines each)
   │            no Mongo, no business arithmetic
repositories/   every Mongo read/write, one module per collection area
   │            returns schemas, never raw cursors to the router
schemas/        pydantic contracts — the only source of the JSON shape
core/           cross-cutting: config, logging, metrics, cache, http_cache,
                errors, units, coerce, thresholds, cities
db/             the client and its lifecycle
```

Rules:

- A router talks to exactly one repository through `Depends(...)`; swapping it in a test means
  overriding the dependency, not patching pymongo.
- Aggregations belong in the repository (`analytics_repo.diurnal` is one `$group`, not 30k rows
  in Python).
- Anything served twice goes through `core/cache.py` (TTL + single-flight) and
  `core/http_cache.py` (strong ETag, 304). A new expensive GET gets both, or a comment saying why
  not.
- Field-name discipline: response schemas are flattened to what the UI reads; the API never
  returns an internal field "just in case".

## Pipeline

```
scripts/ingest_weather.py ─► raw_weather ─┐
scripts/backfill_historical_data.py ──────┤
                                          ▼
                       pipeline/features.py ─► weather_features ─┐
                                                                  ▼
                        pipeline/train.py ─► model_registry + GridFS artifact
                                                                  │
                        pipeline/inference.py ◄───────────────────┘
                                 └─► weather_predictions ─► API
```

- `pipeline/settings.py` holds the windows (48 h backfill, 72 h incremental rewrite, 168 h
  context) as named constants with tests pinning the relationships.
- The artifact contract is `pipeline/artifacts.py` + `model_selection.py`: joblib pipeline,
  `joblib-v1` format tag, rain stored as a **probability**, target/horizon in the document. A
  changed contract bumps the tag; inference refuses unknown tags.
- Candidates are searched with a single validation fold (`PredefinedSplit`), fitted on the
  joblib thread pool with `threadpool_limits` pinning each worker, and the winner is refitted
  once on train+val.

## Frontend layers

```
app/            router, providers, shell, nav, queryClient      (may import everything below)
features/<x>/   one product area: page, components, queries
components/     presentational and reusable: ui/ (primitives),
                charts/ (recharts wrappers), benchmark/, map/, shell/
api/            fetch + zod schemas + query hooks + cache windows
lib/            pure helpers and domain rules (models, format, weather, units, chart-theme)
hooks/          generic React hooks (no feature knowledge)
```

Rules — `frontend/src/test/architecture.test.ts` fails the build on a violation:

| Rule | Why |
| --- | --- |
| `components/**` must not import `@/features/**` | a shared component that knows a product area cannot be reused |
| `lib/**` must not import `@/components/**` or `@/features/**` | domain rules stay testable without React |
| `hooks/**` must not import `@/features/**` | hooks are generic or belong to the feature |
| `features/<x>/**` must not import `features/<y>/**` | cross-feature imports are how a feature graph becomes a ball of mud; move the shared part down a layer |
| only `src/app/**` composes features | the router is the one place that knows which pages exist |

Design rules — `frontend/src/test/design-system.test.ts` fails the build on a violation:

- `components/ui` and `components/charts` use the type scale tokens (`text-label`, `text-title`,
  …), never arbitrary `text-[11px]`; colours come from `var(--…)`/the palette helper, never a
  literal hex; no `!important` and no `style={{}}` for colour.
- One form per idea: a chart for shape, a table for comparison. The same numbers are never
  both.

Data rules:

- Every query names its cadence in `api/cache.ts` (`ingest`, `series`, `pipeline`, …) and uses
  that constant for `staleTime`; `refetchInterval` is reserved for data that must stay live.
- A chart's y axis is required unless the value is repeated next to it; axes must be direct
  children of the chart (Recharts 2 drops axes nested in a Fragment — see
  `HistoryChart.axes.test.tsx`).

## Contracts and their owners

| Contract | Document | Enforced by |
| --- | --- | --- |
| API JSON | `docs/api-contract.md` | backend `schemas/` + frontend `api/schemas.ts` (zod) |
| Model artifact | `docs/model-lifecycle.md` | `pipeline/artifacts.py`, `test_artifacts.py` |
| Quality meter semantics | this file, `weather_repo._city_quality` | `test_weather_repo.py` |
| Deploy budget | `netlify.toml` `ignore` | proven locally; one deploy per UI tranche |

## Adding things

- **Endpoint**: `schemas/<area>.py` → `repositories/<area>_repo.py` → `routers/<area>.py`
  (response_model, cache + ETag if it reads Mongo heavily) → `backend/tests/test_routers.py`.
- **Page**: `features/<area>/<Area>Page.tsx` + `queries.ts` (cadences from `api/cache.ts`),
  lazy route in `app/`, link in `app/nav.ts`.
- **Primitive or chart**: `components/ui` or `components/charts`, token-based styling, a test
  for the behaviour that can break silently.
- **Pipeline step**: a `pipeline/*.py` module with a `main()`, called from
  `.github/workflows/ml-pipeline.yml` with `set -euo pipefail`, plus a line in
  `scripts/pipeline_summary.py` so the Actions summary shows what happened.
