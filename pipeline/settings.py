"""Configuration and collection names for the pandas pipeline.

One module replaces ``spark/config/spark_config.py`` (Batch E drops Spark): the
three stages are plain ``python -m pipeline.<stage>`` programs, so the stage
paths below are imported, never put on ``PYTHONPATH``.

The numbers are the ones the Spark stack shipped and the trained models were
selected with; changing them is a modelling decision, not a cleanup.
"""

from __future__ import annotations

import os

DB_NAME = "weather_db"
RAW_COLLECTION = "raw_weather"
FEATURES_COLLECTION = "weather_features"
PREDICTIONS_COLLECTION = "weather_predictions"
PREDICTION_ERRORS_COLLECTION = "prediction_errors"
REGISTRY_COLLECTION = "model_registry"
CITIES_COLLECTION = "cities"

#: Feature rows older than this are pruned after a successful rebuild, aligned
#: with ``raw_weather``'s 120-day TTL (``backend/app/db/mongo.py``). Chosen for
#: the Atlas M0 storage budget, measured at ~424 MiB of the 512 MiB cap with
#: ``weather_features`` alone at 262 MiB; against the prior 180 days the cut
#: removes ~79 MiB of features and ~32 MiB of raw rows (~117 MiB in total at
#: the 14-station, 1362 B/row and 3856 B/row measured sizes).
RETENTION_DAYS = 120

#: How many days of ``weather_features`` training reads. ``0``/unset means the
#: whole collection (retention then decides the horizon). Set it to measure a
#: shorter window -- e.g. the 120-vs-180-day retention question -- without
#: pruning anything: the read is filtered, nothing is deleted.
TRAIN_WINDOW_DAYS = int(os.getenv("PIPELINE_TRAIN_WINDOW_DAYS", "0")) or None

#: Marker stored on every registry document whose artifact is a joblib payload.
#: Inference refuses anything else: the old artifacts are zipped Spark
#: ``PipelineModel`` directories and cannot be loaded without pyspark.
ARTIFACT_FORMAT = "joblib-v1"

#: GridFS filename suffix for a joblib artifact.
ARTIFACT_SUFFIX = ".joblib"

FEATURES_CONFIG = {
    "window_sizes": [6, 12, 24],  # hours, rolling windows
    "lag_periods": [1, 2, 3, 6, 12],  # hours, lag features
    "target_horizons": [1, 3, 6, 12, 24],  # one model per horizon
}

ML_CONFIG = {
    #: Horizons >= this use a reduced grid (first value of each list) so the
    #: nightly train stays inside the runner budget.
    "long_horizon_from": 12,
    "data_split": {
        "kind": "temporal",
        "train": 0.6,
        "validation": 0.2,
        "test": 0.2,
        "seed": 42,
    },
    #: Seed for the estimators and for the sampled permutation importance.
    "search": {"seed": 42},
    #: sklearn grids. Names are keyed by algorithm family; ``train.py`` maps them
    #: onto the estimator's own parameter names. There is no inner CV loop: every
    #: combination is fitted once on train and scored on the validation split,
    #: which is the number that ranks candidates anyway (a 2-fold GridSearchCV
    #: fitted each combination twice for a score nothing read).
    "gradient_boosted_trees": {
        "max_depth": [5, 7],
        "max_iter": [200],
        "learning_rate": [0.1],
    },
    #: ``max_features="sqrt"``: a regression forest considers every feature at
    #: every split by default, which made it 138 s of the 12-minute train at
    #: ~45k rows x 60 features. sqrt(60) ~ 8 features per split keeps the family
    #: (the grid still ranks it against the other candidates) and cuts the fit
    #: several-fold. It is also sklearn's default for a classifier forest.
    "random_forest": {
        "n_estimators": [40, 80],
        "max_depth": [5, 8],
        "min_samples_leaf": [1],
        "max_features": ["sqrt"],
    },
    "linear": {"alpha": [0.01, 0.1], "l1_ratio": [0.0, 0.5, 1.0]},
    #: Speculative fit-time guard only: rows are never sampled silently.
    "max_rows": int(os.getenv("PIPELINE_MAX_ROWS", "0")) or None,
}


def mongo_uri() -> str | None:
    return os.getenv("MONGO_URI") or os.getenv("MONGO_URL")
