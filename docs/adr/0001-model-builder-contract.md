# ADR 0001 — Model builder contract (UI-08)

Status: **proposed** (needs owner approval before code). Supersedes nothing.

## Context

`notes.md` UI-08 asks for a "custom model builder". The roadmap blocks it on a contract because it
adds a write surface that spends CI minutes, writes `model_registry`/GridFS, and touches model
lineage. Today training is a fixed grid in `pipeline/train.py` run by `ml-pipeline.yml`.

## Decision proposal

**Scope v1: one parameterised retrain of the existing pipeline. No new job system.**

| Knob | Allowed values | Default |
| --- | --- | --- |
| `target` | `temperature` \| `rain` | required |
| `horizon` | `1,3,6,12,24` | required |
| `family` | `gradient_boosted_trees` \| `random_forest` \| `linear` | required |
| `window_days` | 30–180 | 180 |

Families are exactly the three the trainer already searches (`TEMPERATURE_CANDIDATES` /
`RAIN_CANDIDATES` in `pipeline/train.py`): `HistGradientBoosting*`, `RandomForest*`, `ElasticNet`.
There is no `LinearRegression`/`Ridge` candidate — the ADR's first draft advertised them wrongly.

Forbidden in v1: raw hyperparameters, custom features, custom metrics, uploads, per-city scope
(promotion operates on global target/horizon families, so a city-scoped experiment could not be
promoted without a new selection path).

## Surfaces

- `POST /api/models/experiments` — bearer `X-EXPERIMENT-TOKEN`; without a matching token the route
  is `404` (it must not advertise itself). Body = the four knobs. Returns `202 {run_url}`.
- The route dispatches the **existing** `ml-pipeline.yml` with the knobs as `workflow_dispatch`
  inputs; `pipeline.train` already accepts the window through `PIPELINE_TRAIN_WINDOW_DAYS`
  (`pipeline/settings.py`). No second workflow, no experiment collection, no status poller:
  the run's own URL is the status, and the artifacts land in `model_registry` as ordinary
  `staging` rows.
- Comparison and promotion stay on existing surfaces: `GET /api/models`,
  `scripts/promote_model.py`. The UI adds one form in `/sistema?tab=modelos` and a "ver run" link.
- Token is entered once and kept in `sessionStorage` (never a URL, never `localStorage`).

## Consequences

- Write surface exists but is inert without the token; unset token ⇒ route 404s, the form hides.
- Cost is bounded by the workflow's own concurrency (one pipeline run at a time) and by the
  existing `train` job duration (~4 min measured); no extra quota machinery.
- Lineage is unchanged: every run already records `data_snapshot`, `commit` and metrics.
- A failed experiment is visible where every other pipeline failure is visible: Actions.

## Alternatives rejected

- **Experiment ledger + separate workflow + scratch namespaces**: a job system for a single-owner
  deployment; the staging rows already are the ledger.
- **Arbitrary notebook execution**: unbounded surface and cost, no reproducible contract.
- **Client-side training (Pyodide)**: cannot reach Mongo, 30+ MB payload, duplicates the pandas path.
- **Anonymous retrains**: unreviewed registry writes and cost abuse.
- **Localhost-only**: unusable on the deployed app, which is the point of the feature.

## Open items for the owner

1. Accept the four knobs (or name what you want instead).
2. Bearer token in `sessionStorage` now, or wait for real accounts (PLAT-02)?
3. Confirm that "one run at a time, no per-day quota" is enough abuse protection for a
   single-user deployment.
