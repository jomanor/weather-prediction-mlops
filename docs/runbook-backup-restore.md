# Backup and restore runbook

PLAT-04. Two layers, on purpose:

1. **Atlas cloud backup** is the disaster-recovery story for production. It is an
   owner action in the Atlas UI (see below) because this repository holds no
   Atlas admin credentials and must not perform restores against the live cluster.
2. **`scripts/backup_mongo.py`** is the offline, credential-free copy used for
   drills and for exporting the small collections when cloud backup is not
   available. It is what proves the restore path actually works.

## What is in the dump

| Collection | Dumped | Why |
| --- | --- | --- |
| `model_registry` | every document | which model is served, its GridFS artifact id and rollback history |
| `weather_predictions` | every document | what inference said; not rebuildable after the fact |
| `prediction_errors` | every document | scored audit trail consumed by the quality meter |
| `weather_features` | metadata only | 262 MiB in production and rebuildable from `raw_weather`; only the doc count and index names are recorded |

The dump is one Extended-JSON document per line (BSON `ObjectId`/`datetime`
round-trip) plus `manifest.json` with the per-collection document count, file
size, sha256 and a redacted `MONGO_URI` (scheme and database name only; the
credentials and host are never written). Backing up only reads Mongo. A restore
verifies every sha256 and line count before writing anything, and refuses a
`--target-db` equal to the source database, a system database, or any name
without `--yes`.

## Local backup

```bash
MONGO_URI="mongodb://127.0.0.1:27018" \
  .venv/bin/python scripts/backup_mongo.py --out /tmp/weather-backup-drill --yes
```

The source database is the path component of `MONGO_URI`, else `MONGO_DB`
(default `weather_db`). `--collections model_registry,weather_predictions`
narrows the dump; `weather_features` stays metadata-only in every case.

## Local restore drill (executed 2026-12-13)

Restore into a throwaway database:

```bash
MONGO_URI="mongodb://127.0.0.1:27018" \
  .venv/bin/python scripts/backup_mongo.py \
    --restore /tmp/weather-backup-drill --target-db weather_db_restore_drill --yes
```

Real output against the scratch copy at `mongodb://127.0.0.1:27018`:

```
model_registry: 6 doc(s), sha256 45e765b99b047df9e9f762b9f0ed32a051214a71e0c776268ee90ffd8d873b06
weather_predictions: 0 doc(s), sha256 e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855
prediction_errors: 0 doc(s), sha256 e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855
weather_features: metadata only, 12278 doc(s)
manifest: /tmp/weather-backup-drill/manifest.json
...
model_registry: restored 6 doc(s) into weather_db_restore_drill
prediction_errors: restored 0 doc(s) into weather_db_restore_drill
weather_predictions: restored 0 doc(s) into weather_db_restore_drill
restored 6 doc(s) into database weather_db_restore_drill
```

Counts and sampled equality (the drill's assertion):

```
restored collections: ['model_registry', 'prediction_errors', 'weather_predictions']
model_registry: source=6 restored=6 equal=True
weather_predictions: source=0 restored=0 equal=True
prediction_errors: source=0 restored=0 equal=True
weather_features: source=12278 restored=0  # metadata only: no feature documents copied
same registry _id set: True
registry documents identical for 6 rows
sample registry _id: 690a6fede569a96d974190a4 | model: temp_prediction_1h_LinearRegression |
  timestamp: 2025-11-04 21:28:13.545000
```

The scratch copy has no prediction rows. To exercise the prediction path, the
same drill was repeated against a one-document seed database:

```
model_registry: 1 doc(s), sha256 fc5e98562d0ea9a8cefcce61fb48b1148ba492e5ed56843df67c5f94e8c249a9
weather_predictions: 1 doc(s), sha256 60b23770df49b089def019b2c5e2fa0683c8a59f75fcdb41e1b77bed0055abc6
prediction_errors: 1 doc(s), sha256 8fed0813e49fb0b94bd1dfed4e980e86c0059896d1eab96e4e839b17d3dc7cba
weather_features: metadata only, 1 doc(s)

model_registry: source=1 restored=1 equal=True
weather_predictions: source=1 restored=1 equal=True
prediction_errors: source=1 restored=1 equal=True
weather_features restored rows: 0
model_registry: sampled _id=ObjectId('690a6fede569a96d974190a4') identical (types preserved)
weather_predictions: sampled _id='Madrid_1781618400_1h' identical (types preserved)
prediction_errors: sampled _id='Madrid_1781618400_1h' identical (types preserved)
```

Safety checks, also real CLI runs:

```
$ ... --restore /tmp/weather-backup-drill --target-db weather_db_restore_drill
refusing to run without --yes ...                                         # exit 2

$ ... --restore /tmp/weather-backup-drill --target-db weather_db --yes
error: refusing to restore into the source database 'weather_db'; ...     # exit 1

$ ... --restore /tmp/weather-backup-corrupt --target-db weather_db_corrupt_drill --yes
error: model_registry: sha256 mismatch ...                                # exit 1, no DB created
```

Cleanup after a drill:

```bash
python - <<'PY'
from pymongo import MongoClient
client = MongoClient("mongodb://127.0.0.1:27018")
for name in ("weather_db_restore_drill", "weather_db_backup_drill_src",
             "weather_db_backup_drill_restore"):
    client.drop_database(name)
PY
rm -rf /tmp/weather-backup-drill /tmp/weather-backup-seeded
```

## Atlas production backup — OWNER ACTION

These steps need the Atlas organization owner. Do them in the Atlas UI, not
from this repository.

> **Tier caveat:** the project runs on an **M0 free cluster, which has no cloud
> backups at all** (neither continuous nor snapshots). Continuous backup is a
> dedicated-tier feature (M10+). Either upgrade the cluster before relying on
> this section, or keep taking `scripts/backup_mongo.py` dumps on a schedule
> and accept the loss window.

1. **OWNER ACTION — enable continuous backup.**
   Atlas → your project → **Database** → cluster → **Backup** tab → enable
   **Continuous Cloud Backup** (dedicated tier). Confirm the retention window
   is long enough for the worst incident you plan for (default 7 days). For a
   snapshot-only policy, schedule daily snapshots instead and note that the
   recovery point objective is up to 24 h.

2. **OWNER ACTION — restore into a new cluster (never over the source).**
   Atlas → **Backup** → **Restore** → choose the point in time → **Restore to
   a new cluster** (not "restore in place"). Give it a distinct name such as
   `weather-restore-YYYYMMDD`. Atlas provisions it and replays the oplog into
   a new `weather_db`. Wait for the cluster state to become **Idle**.

3. **OWNER ACTION — verify before switching traffic.**
   Connect with `mongosh` using the new cluster's temporary connection string
   and compare the manifest counts you expect (for example, the 6
   `model_registry` documents from the local drill). At minimum:

   ```javascript
   use weather_db
   db.model_registry.countDocuments()
   db.weather_predictions.countDocuments()
   db.prediction_errors.countDocuments()
   db.model_registry.findOne({}, {model_name: 1, version: 1, stage: 1})
   ```

   Also confirm the GridFS artifacts referenced by `model_registry` exist in
   `fs.files` (`gridfs_file_id`), otherwise inference cannot load a model.

4. **OWNER ACTION — point the app at the restored cluster.**
   - Render dashboard → the API service → **Environment** → replace
     `MONGO_URI` with the restored cluster's `mongodb+srv://…/weather_db`
     string (include the database name; `MONGO_DB` stays `weather_db`).
   - GitHub repository → **Settings → Secrets and variables → Actions** →
     update the `MONGO_URI` secret so ingest/train/inference write to the same
     cluster.
   - Redeploy/restart the Render service so the new URI is picked up, then
     check `GET /health` and one read endpoint.
   - Keep the old cluster intact until the restored one has served a full
     ingest/train/inference cycle; rolling back is restoring the old value of
     `MONGO_URI` and restarting.

Do not run `scripts/backup_mongo.py --restore` against Atlas production. The
script's restore path is for scratch databases only; production recovery goes
through Atlas so the oplog and GridFS stay consistent.
