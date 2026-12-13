# Runbook — model rollback (PLAT-01)

Rolling back a production model means **promoting a superseded `model_registry`
document back to `production`**. Nothing is deleted, `weather_predictions` is
never rewritten, and the rollback does not wait for inference: the next hourly
run picks the restored document up.

Source of truth: `scripts/promote_model.py` and
`pipeline/model_selection.py`. The operator-facing contract is also summarised in
`docs/model-lifecycle.md`.

- **Always `--dry-run` first.** It prints the planned `stage_before ->
  stage_after` transitions and writes nothing; it still refuses a dead GridFS
  artifact.
- A promote/rollback affects **one slot**: `(target, horizon)` =
  `{temp,rain}_prediction_{1,3,6,12,24}h_`, algorithm-agnostic.
- `MONGO_URI` is the only required environment variable (or `--mongo-uri`); the
  database defaults to `weather_db` (`--db`).
- Never paste `MONGO_URI` into a shell history or an issue. Read it from the
  secret store without echoing it.

```bash
cd /path/to/weather-prediction-mlops
source .venv/bin/activate
read -r -s -p "MONGO_URI: " MONGO_URI; echo; export MONGO_URI
```

---

## 1. Identify the current production artifact per (target, horizon)

There is exactly one `stage="production"` document per slot. This uses the same
selector inference uses (`model_selection.production_entry`), so it cannot
disagree with what is being served:

```bash
python - <<'PY'
import os
from pymongo import MongoClient
from pipeline import model_selection as ms

db = MongoClient(os.environ["MONGO_URI"])[os.environ.get("MONGO_DB", "weather_db")]
for family in ("temp", "rain"):
    for horizon in (1, 3, 6, 12, 24):
        prefix = f"{family}_prediction_{horizon}h_"
        doc = ms.production_entry(db, prefix)
        if doc is None:
            print(f"{prefix:<22} MISSING (inference falls back to staging)")
        else:
            print(f"{prefix:<22} {doc['model_name']} version={doc.get('version')} "
                  f"id={doc['_id']} promoted_at={doc.get('promoted_at')} by={doc.get('promoted_by')}")
PY
```

`MISSING` is not automatically an incident: inference falls back to the newest
`staging` document for that prefix and logs a warning. It does mean there is no
production row to displace (a rollback can still restore a superseded document),
and if the slot has no staging row either, inference skips that horizon.

Capture the exact id before changing anything — it is how you undo a rollback:

```bash
PREFIX=temp_prediction_1h_
CURRENT_ID=$(PREFIX="$PREFIX" python - <<'PY'
import os
from pymongo import MongoClient
from pipeline import model_selection as ms

db = MongoClient(os.environ["MONGO_URI"])[os.environ.get("MONGO_DB", "weather_db")]
doc = ms.production_entry(db, os.environ["PREFIX"])
print(doc["_id"] if doc else "")
PY
)
echo "current production id: $CURRENT_ID"
```

## 2. Preview the change (always)

Promotion selects the **newest staging** document in the selector, refusing to
move backwards over a newer incumbent:

```bash
# Newest staging model for temperature horizon 1.
python scripts/promote_model.py --model-name temp_prediction_ --horizon 1 --dry-run

# One exact document (this is the only way to deliberately pin an older model).
MODEL_ID=6512ab0c0ffee5a1b2c3d4e5        # an ObjectId from section 1
python scripts/promote_model.py --id "$MODEL_ID" --dry-run

# Restore the newest superseded document in a slot.
python scripts/promote_model.py --model-name temp_prediction_1h_ --rollback --dry-run
```

A dry run prints one row per affected document; e.g.:

```text
promote (dry run) by alice
model_name                           version          stage_before  stage_after
-----------------------------------  ---------------  ------------  -----------
temp_prediction_1h_HistGradientBoosting 20261213_023112 staging     production
temp_prediction_1h_ElasticNet            20261213_060731 production  superseded
```

Exit codes: `0` = plan (or no-op, "already production"), `1` = refused (no
candidate, dead artifact, invalid id), `2` = bad CLI usage.

## 3. Rollback procedure

A rollback restores the **most recently superseded document that a promote
displaced** and supersedes the current production document in the same slot.
Documents that were superseded *by a rollback* are deliberately not eligible, so
retries cannot oscillate production between two models.

**Step 1 — record the current production id (section 1) and pick the candidate.**

List the candidates the prefix rollback would consider, newest first:

```bash
PREFIX=temp_prediction_1h_
PREFIX="$PREFIX" python - <<'PY'
import os
from pymongo import MongoClient
from pipeline import model_selection as ms

db = MongoClient(os.environ["MONGO_URI"])[os.environ.get("MONGO_DB", "weather_db")]
query = ms.prefix_query(os.environ["PREFIX"], ms.STAGE_SUPERSEDED)
query["superseded_via"] = {"$ne": "rollback"}   # mirrors the script's selector
for d in db.model_registry.find(query).sort([("superseded_at", -1), ("timestamp", -1)]).limit(5):
    print(d["_id"], d["model_name"], d["version"],
          "superseded_at=", d.get("superseded_at"), "via=", d.get("superseded_via"))
PY
```

Rows written before `superseded_via` existed have no field and stay eligible.

**Step 2 — dry-run the rollback and confirm the restored version is the one you expect.**

```bash
python scripts/promote_model.py --model-name temp_prediction_1h_ --rollback --dry-run
```

If the newest superseded row is not the desired one, pin the exact document
instead (it must currently be `stage="superseded"`):

```bash
CANDIDATE_ID=6512ab0c0ffee5a1b2c3d4e5        # the ObjectId printed above
python scripts/promote_model.py --id "$CANDIDATE_ID" --dry-run
python scripts/promote_model.py --id "$CANDIDATE_ID"        # promotes it
```

**Step 3 — execute.**

```bash
python scripts/promote_model.py --model-name temp_prediction_1h_ --rollback
```

The script demotes the current production document **before** promoting the
target, so a crash midway leaves zero production (inference falls back to
staging) instead of two production documents. Re-running is safe: the target
keeps its original `promoted_at`/`promoted_by` only when it is already
production; the command is otherwise idempotent.

**Step 4 — verify with section 4.** Repeat per family/horizon as needed:
`temp_prediction_{1,3,6,12,24}h_`, `rain_prediction_{1,3,6,12,24}h_`.

## 4. Checks after a rollback

### 4.1 Registry shows the restored document

Re-run the section 1 query. The slot must show the restored `version` and `id`
with `promoted_at` set; the previously-production document must be `superseded`
(and rollback-displaced rows carry `superseded_via="rollback"`).

### 4.2 Inference wrote with the restored version

Rollback does **not** trigger inference. The hourly job runs at `05 * * * *`
(`.github/workflows/ml-pipeline.yml`); wait for the next run, or dispatch it:

```bash
gh workflow run ml-pipeline.yml -f job=inference
gh run list --workflow=ml-pipeline.yml --limit 1
```

Then check that rows for the slot carry the restored version and a timestamp
newer than the rollback:

```bash
TARGET=temp HORIZON=1 python - <<'PY'
import os
from pymongo import MongoClient

db = MongoClient(os.environ["MONGO_URI"])[os.environ.get("MONGO_DB", "weather_db")]
target = os.environ["TARGET"]          # temp | rain
horizon = int(os.environ["HORIZON"])   # 1 | 3 | 6 | 12 | 24
field = "temp_model_name" if target == "temp" else "rain_model_name"
version_field = "temp_model_version" if target == "temp" else "rain_model_version"
match = {"horizon_hours": horizon, field: {"$regex": f"^{target}_prediction_{horizon}h_"}}
latest = db.weather_predictions.find_one(match, sort=[("source_timestamp", -1)])
print("rows:", db.weather_predictions.count_documents(match))
if latest is None:
    print("NO predictions for this slot yet — check the hourly ML pipeline run")
else:
    print("latest source_timestamp:", latest["source_timestamp"])
    print("model:", latest[field], "version:", latest[version_field])
PY
```

The rollback is live when `version` equals the restored registry `version` and
`count > 0`. Rows for the same observation are replaced in place (deterministic `_id`);
older observations remain as history.

### 4.3 Coverage tripwire

Inference logs `Scored N/M cities` on every run and prints a GitHub annotation
`::warning title=Prediction coverage` when fewer than 90 % of the available
cities were scored or the oldest scored source trails the newest by more than
12 h (`pipeline/inference.py`, thresholds imported from
`backend/app/core/thresholds.py`). Read the latest inference run:

```bash
gh run list --workflow=ml-pipeline.yml --limit 1
RUN_ID=49075731258        # the id printed by the previous command
gh run view "$RUN_ID" --log | grep -E "Scored [0-9]+/[0-9]+ cities|Prediction coverage"
```

The write is never blocked by the tripwire; a warning means the restored model
scored only part of the population (for example a feature/transform mismatch),
which is a reason to roll forward again or retrain. The watchdog issue
(`scripts/watchdog.py`) is a separate pipeline-health signal; a green API does
not clear a coverage warning.

### 4.4 `/api/models` shows the reverted artifact

```bash
curl -sS --max-time 30 -H 'Cache-Control: no-cache' \
  'https://weather-prediction-mlops.onrender.com/api/models?slim=1' |
python -c '
import json, sys
d = json.load(sys.stdin)
for m in d["models"]:
    if m["name"].startswith(("temp_prediction_1h_", "rain_prediction_1h_")):
        print(m["name"], m["version"], "stage=" + str(m["stage"]))
'
```

Expect the restored `version` with `stage=production` and the displaced version
with `stage=superseded`. `stage` is the registry field, passed through by the
API; the listing also re-derives `target`/`horizon_hours` from the name for
legacy rows that lack them.

### 4.5 Cache TTL (do not redeploy for this)

- The backend caches the listing in-process for `MODELS_TTL_SECONDS = 300`
  (`backend/app/routers/models.py`) under two keys: `models:list` and
  `models:list:slim`. A direct API read can therefore show the pre-rollback
  artifact for up to **5 minutes**.
- Responses carry `Cache-Control: public, max-age=300,
  stale-while-revalidate=300`; a browser or intermediary may hold the old body
  for another window. `Cache-Control: no-cache` forces revalidation against the
  ETag, but a 304 can still be served from the server-side 300 s cache.
- The React app sets `staleTime = FRESHNESS.pipeline` (60 min) for `/models`
  (`frontend/src/features/system/queries.ts`), so the Models page may show the
  old artifact for up to **an hour** even after the server is fresh. Verify with
  the curl command above, not the page; do not restart or redeploy the API.

MongoDB is the source of truth: if the registry query and the API disagree for
more than ~5 minutes, inspect the instance clocks/replica and the API logs
rather than rolling back again.

## 5. Undo a rollback (roll forward)

The document that was production before the rollback is now `superseded` with
`superseded_via="rollback"`. Promote it by id:

```bash
python scripts/promote_model.py --id "$CURRENT_ID" --dry-run   # id captured in section 1
python scripts/promote_model.py --id "$CURRENT_ID"
```

If the old id was not recorded, find rollback-displaced rows (newest first):

```bash
PREFIX=temp_prediction_1h_
PREFIX="$PREFIX" python - <<'PY'
import os
from pymongo import MongoClient
from pipeline import model_selection as ms

db = MongoClient(os.environ["MONGO_URI"])[os.environ.get("MONGO_DB", "weather_db")]
query = ms.prefix_query(os.environ["PREFIX"], ms.STAGE_SUPERSEDED)
query["superseded_via"] = "rollback"
for d in db.model_registry.find(query).sort([("superseded_at", -1), ("timestamp", -1)]).limit(5):
    print(d["_id"], d["model_name"], d["version"], "superseded_at=", d.get("superseded_at"))
PY
```

Do **not** use `--rollback` to undo a rollback: it skips rollback-displaced rows
and would walk further back through promote history (see failure mode 2).

## 6. Failure modes and recovery

### 6.1 Target has no `gridfs_file_id`, or the GridFS artifact is gone

Exact errors (exit 1, no writes; `--dry-run` refuses too):

```text
error: model_registry doc <id> ('<model_name>') has no gridfs_file_id; refusing to put an unloadable model in production.
error: model_registry doc <id> ('<model_name>') points at GridFS file <file_id> that does not exist; refusing to promote a dead artifact.
```

Check every document in the slot before choosing one:

```bash
PREFIX=temp_prediction_1h_
PREFIX="$PREFIX" python - <<'PY'
import os
from gridfs import GridFS
from pymongo import MongoClient
from pipeline import model_selection as ms

db = MongoClient(os.environ["MONGO_URI"])[os.environ.get("MONGO_DB", "weather_db")]
fs = GridFS(db)
prefix = os.environ["PREFIX"]
for d in db.model_registry.find(ms.prefix_query(prefix)).sort("timestamp", -1):
    file_id = d.get("gridfs_file_id")
    artifact = "ok" if file_id is not None and fs.exists(file_id) else "MISSING/DEAD"
    print(d["version"], f"stage={d.get('stage')}", f"artifact={artifact}")
PY
```

Recovery: promote an older document whose artifact is `ok`, or retrain and
promote the resulting staging document. **Never** set `stage="production"`
directly — an unloadable model makes the next hourly inference abort on
`NoFile`. `prune_models.py` protects production and superseded artifacts, so a
dead id usually means a manual delete or a failed prune; treat it as data loss
and retrain rather than repairing the pointer.

### 6.2 "Superseded rows" — the selector is not what you expect

- Prefix rollback orders by `superseded_at` descending, then `timestamp`
  descending, and **excludes** `superseded_via="rollback"`. A second
  `--rollback` therefore walks to an older promote-displaced row instead of
  toggling back. When the promote history is exhausted it refuses:
  `error: No superseded model matches prefix '<prefix>'; nothing to roll back to.`
- A repeated rollback can silently go **one step too far** (it is a valid
  transition, not an error). Pin the intended row with `--id` whenever the
  history has more than one candidate.
- `--id` is strict: if the document is not currently `superseded`, the rollback
  refuses with `is stage='production', not 'superseded'; nothing to roll back to.`
- Selection is by `timestamp`, not `version`; verify the version in the dry-run
  table. `--horizon` is ignored when the prefix already contains a horizon
  (`temp_prediction_1h_`).

### 6.3 Stale cache TTL

See 4.5. The registry is correct immediately; `/api/models` can lag up to 300 s
in-process plus HTTP/client windows (up to 60 min in the React app). A repeated
rollback "because the API still shows the old version" is the classic mistake.

### 6.4 No production document in the slot

A crash between the peer-demote and target-promote writes leaves zero
production. Inference logs `no production model for <prefix>; falling back to
the newest staging model` — traffic continues on staging. Re-run the promote (or
rollback) dry-run and then for real; both are safe to retry.

### 6.5 Concurrent promote/rollback

The script does not take a distributed lock. Two operators (or a promote and a
rollback) racing on the same slot resolve last-writer-wins and can leave
unexpected stage fields. Serialize changes per slot; inference only reads
production, so it is not a writer.

### 6.6 Legacy documents without `target`/`horizon_hours`

A prefix promote (`--model-name …`) filters peers by the selector prefix, so it
stays inside the family/horizon even for legacy rows. `--id` passes **no**
prefix: if the pinned document also lacks `target` and `horizon_hours`, the peer
query cannot build a slot and supersedes **every production document that also
lacks `horizon_hours`**, across families. On a legacy clone, pinning a
temperature row also superseded the rain production row.

Mitigation: always read the dry-run table (it lists every peer that would be
superseded). Prefer a prefix promote, or retrain so the document carries
`target`/`horizon_hours`, before pinning with `--id`. Legacy rows with no
`stage` are neither production nor eligible for rollback until a promote writes
the stage fields; hourly inference ignores them.

---

## 7. Local drill (no production access)

The repo's scratch Mongo (`mongodb://127.0.0.1:27018`) holds a copy. Rehearse on
a **named temporary database**, never against `weather_db`, and never point
`MONGO_URI` at Atlas for a drill:

```bash
export MONGO_URI=mongodb://127.0.0.1:27018

# Clone the scratch registry + artifacts into a disposable database, staging
# the newest row per full model name as production and the one before it as
# superseded (a rollback target).
python - <<'PY'
from pymongo import MongoClient

c = MongoClient("mongodb://127.0.0.1:27018")
src, dst = c["weather_db"], c["runbook_verify"]
c.drop_database("runbook_verify")
for name in ("model_registry", "fs.files", "fs.chunks"):
    docs = list(src[name].find({}))
    if docs:
        dst[name].insert_many(docs)

for prefix in ("temp_prediction_1h_", "rain_prediction_1h_"):
    docs = list(dst.model_registry.find({"model_name": {"$regex": "^" + prefix}}).sort("timestamp", 1))
    for index, doc in enumerate(docs):
        stage = "production" if index == len(docs) - 1 else (
            "superseded" if index == len(docs) - 2 else "staging")
        fields = {"stage": stage}
        if stage == "superseded":
            fields.update(superseded_at=doc["timestamp"], superseded_via="promote")
        dst.model_registry.update_one({"_id": doc["_id"]}, {"$set": fields})
print("cloned into runbook_verify")
PY

# Dry-run and execute against the temporary database only. The newest row is
# already production, so the promote is a clean no-op; the rollback restores
# the superseded row.
python scripts/promote_model.py --model-name temp_prediction_ --horizon 1 --dry-run --db runbook_verify
python scripts/promote_model.py --model-name temp_prediction_ --horizon 1 --db runbook_verify
python scripts/promote_model.py --model-name temp_prediction_1h_ --rollback --dry-run --db runbook_verify
python scripts/promote_model.py --model-name temp_prediction_1h_ --rollback --db runbook_verify
```

Drop `runbook_verify` when done. Never run these commands with `--db
weather_db` against the scratch copy, and never point the drill at Atlas.

## 8. Incident record

Keep these facts in the incident/issue so the next shift can act:

```text
slot:                temp_prediction_1h_
pre-rollback prod:   <id> / <model_name> / <version>
rollback target:     <id> / <model_name> / <version> / superseded_at
command + actor:     promote_model.py --rollback … by <who> at <UTC>
post-check:          inference run <id>, predictions version, coverage warning y/n
```
