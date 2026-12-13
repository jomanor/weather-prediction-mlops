# Runbook — storage retention: compare 180 vs 120 training days

The 180-day feature retention (`RETENTION_DAYS` in `pipeline/settings.py`) is a
modelling decision as much as a storage one. Cutting it to 120 days saves a
third of `weather_features` (and the `raw_weather` TTL that feeds it), but only
if the models trained on 120 days are as good as the ones trained on 180.

This runbook measures that **without deleting anything**. The training read
window is a filter, not a prune:

- `PIPELINE_TRAIN_WINDOW_DAYS` (`pipeline/settings.py`) bounds the read of
  `weather_features` and is exposed as `train_window_days` on the
  `ML pipeline` dispatch form.
- `scripts/compare_train_windows.py` loads the features **once**, then trains
  every horizon in-process for each requested window and scores both on the
  same test rows. It never calls `save_model`: no GridFS artifact and no
  `model_registry` document is written, so production is untouched.

The comparison job is `.github/workflows/retention-check.yml`. It is
`workflow_dispatch`-only: there is no schedule, and it does not backfill,
rebuild features, train-and-publish, or infer.

## What the measurement does

1. Reads the whole of `weather_features` (the script disables any
   `PIPELINE_TRAIN_WINDOW_DAYS` at load time so the full timeline is visible).
2. Fixes the test slice to the **last 20 % of the full timeline**, before any
   window is applied.
3. For each window (`180` and `120` days by default), filters to the newest
   `N` days and runs the real `pipeline/train.py` trainers for every horizon
   (1, 3, 6, 12, 24 h). Train/validation move with the window; the test rows do
   not. A window that would move the test period aborts the run.
4. Prints one markdown row per `(window, horizon)`.

Columns:

| Column | Meaning |
| --- | --- |
| Window (d) | Training read window; `all` for `0` (whole table). |
| Horizon (h) | Prediction horizon of the pair of models. |
| Rows / Train / Val / Test rows | Label-complete rows per split. Test rows must match across windows. |
| Seconds | Wall time to fit and score both the temperature and rain models for that horizon (tuning included). |
| Temp RMSE / MAE | Temperature regression error on the shared test slice. Lower is better. |
| Temp skill | `1 - RMSE / persistence_rmse` (persistence = "temperature stays where it is"). Higher is better; negative means worse than persistence. |
| Rain AUC-ROC / AUC-PR | Rain classification quality on the shared test slice. Higher is better; AUC-PR is the useful one for a rare event. |
| Rain Brier | Mean squared probability error. Lower is better. |

## How to run it

Once the branch is on `main` and the repository secret `MONGO_URI` exists
(Settings → Secrets and variables → Actions), either:

**GitHub UI** — Actions → *Retention check* → *Run workflow*, leave
`windows` at `180,120`.

**GitHub CLI**

```bash
git push origin main
gh workflow run retention-check.yml --ref main -f windows=180,120
```

The table is appended to the run's job summary; the full training output is in
the step log. A run fits 5 horizons × 2 windows × 2 models, so expect tens of
minutes — the job's timeout is 300 minutes.

To run it locally against the same database (read-only):

```bash
source .venv/bin/activate
read -r -s -p "MONGO_URI: " MONGO_URI; echo; export MONGO_URI
python scripts/compare_train_windows.py --windows 180,120
```

Do not paste `MONGO_URI` into a shell history or an issue.

## Reading the result

Compare the 120-day row with the 180-day row **per horizon**; never compare
horizons with each other (they have different targets and baselines).

Relative change for a metric `m`:

```
change = (m_120 - m_180) / abs(m_180)
```

A **regression** is:

- higher temperature RMSE or MAE,
- lower temperature skill,
- lower rain AUC-ROC or AUC-PR,
- higher rain Brier.

## Accept / reject rule

Accept the cut to 120 days when **both** hold:

1. Aggregate temperature RMSE and rain AUC-PR move by **less than 2 %** (the
   absolute relative change is `< 0.02`), and
2. **no horizon regresses by more than 2 %** on any reported metric.

Otherwise reject the cut (keep 180 days) or re-run with a longer window. If a
single horizon fails only narrowly and the aggregate is flat, prefer keeping
180 days: the rule is a guardrail, not a tuning target, and the retention cut
also changes what the features table can serve to inference.

Record the run URL, the commit SHA, and the two rows that decided the outcome in
the issue that tracks the retention change. If the cut is accepted, the actual
change (TTL and `RETENTION_DAYS`) is a separate, reversible change; nothing in
this measurement deletes data.
