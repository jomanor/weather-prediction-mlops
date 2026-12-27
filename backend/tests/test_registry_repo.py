"""Registry/prediction document mapping for the Batch 3 additive fields.

These fields are written by the pipeline stages; the API only passes them through.
The tests pin the two failure modes: inventing a value for a key the document
does not carry, and dropping the value when it is a stringly-typed number.
"""

from datetime import datetime, timedelta, timezone

from app.repositories.city_repo import CityRepository, city_from_doc
from app.repositories.model_repo import SLIM_PROJECTION, ModelRepository, model_from_doc
from app.repositories.prediction_repo import PredictionRepository, prediction_from_doc
from tests.fakes import FakeMongoCollection, FakeMongoDb

UTC = timezone.utc
SEEN_AT = datetime(2026, 9, 23, 13, tzinfo=UTC)


def _doc(**overrides) -> dict:
    doc = {"city": "Madrid", "source_timestamp": SEEN_AT}
    doc.update(overrides)
    return doc


def test_prediction_maps_interval_fields_and_coerces_numbers():
    prediction = prediction_from_doc(
        _doc(
            predicted_temperature=23.6,
            temp_lower="21.7",
            temp_upper=25.7,
            interval_level="0.8",
        )
    )

    assert prediction is not None
    assert (prediction.temp_lower, prediction.temp_upper) == (21.7, 25.7)
    assert prediction.interval_level == 0.8


def test_prediction_legacy_doc_keeps_interval_fields_null():
    prediction = prediction_from_doc(_doc(predicted_temperature=23.6))

    assert prediction is not None
    assert prediction.temp_lower is None
    assert prediction.temp_upper is None
    assert prediction.interval_level is None


def test_prediction_without_source_timestamp_is_dropped():
    assert prediction_from_doc({"city": "Madrid"}) is None


def test_model_exposes_honest_metrics_and_registry_blocks():
    model = model_from_doc(
        {
            "model_name": "temp_prediction_1h_GradientBoostedTrees",
            "timestamp": SEEN_AT,
            "metrics": {
                "rmse": 1.44,
                "mae": 1.12,
                "r2": 0.91,
                "persistence_rmse": 3.05,
                "climatology_rmse": 3.41,
                "skill_score": "0.53",
                "skill_reference": "persistence_rmse",
                "brier": None,
                "persistence_brier": 0.14,
                "prevalence": 0.18,
                "coverage": 0.79,
            },
            "split": {"kind": "temporal", "test_start": "2026-09-19T00:00:00Z"},
            "interval": {"level": 0.8, "lower_offset": -1.9, "upper_offset": 2.1},
            "commit": "abc1234",
        }
    )

    assert model is not None and model.metrics is not None
    assert model.metrics.persistence_rmse == 3.05
    assert model.metrics.climatology_rmse == 3.41
    assert model.metrics.skill_score == 0.53
    assert model.metrics.skill_reference == "persistence_rmse"
    assert model.metrics.brier is None
    assert model.metrics.persistence_brier == 0.14
    assert model.metrics.prevalence == 0.18
    assert model.metrics.coverage == 0.79
    assert model.split == {"kind": "temporal", "test_start": "2026-09-19T00:00:00Z"}
    assert model.interval == {"level": 0.8, "lower_offset": -1.9, "upper_offset": 2.1}
    assert model.commit == "abc1234"


def test_model_legacy_doc_keeps_skill_reference_null():
    """A row trained under the old (unstated) definition: the score is kept and
    the reference stays null rather than being assumed."""
    model = model_from_doc(
        {
            "model_name": "rain_prediction_1h_RandomForest",
            "metrics": {"brier": 0.0168, "prevalence": 0.18, "skill_score": 0.075},
        }
    )

    assert model is not None and model.metrics is not None
    assert model.metrics.skill_score == 0.075
    assert model.metrics.skill_reference is None


def test_model_legacy_doc_keeps_auc_metrics_null():
    """Regression slots have no AUC, and rows written before the trainer
    persisted it must not grow a fabricated value."""
    model = model_from_doc(
        {
            "model_name": "temp_prediction_1h_GradientBoostedTrees",
            "metrics": {"rmse": 1.44, "mae": 1.12, "r2": 0.91},
        }
    )

    assert model is not None and model.metrics is not None
    assert model.metrics.auc_roc is None
    assert model.metrics.auc_pr is None


def test_model_missing_blocks_stay_none_never_invented():
    model = model_from_doc({"model_name": "rain_prediction_1h_RandomForest"})

    assert model is not None
    assert model.metrics is None
    assert model.split is None
    assert model.interval is None
    assert model.commit is None


def test_model_non_dict_blocks_and_non_string_commit_are_dropped():
    model = model_from_doc(
        {
            "model_name": "rain_prediction_1h_RandomForest",
            "split": "temporal",
            "interval": 0.8,
            "commit": 42,
        }
    )

    assert model is not None
    assert model.split is None
    assert model.interval is None
    assert model.commit is None


async def test_list_models_slim_drops_slice_arrays_and_keeps_their_max():
    registry = FakeMongoCollection(
        [
            {
                "model_name": "temp_prediction_1h_GradientBoostedTrees",
                "timestamp": SEEN_AT,
                "diagnostics": {
                    "by_city": [{"label": "Madrid", "n": 24, "rmse": 1.2}],
                    "by_hour_of_day": [{"label": "0", "n": 10, "rmse": 1.3}],
                    "by_rain_bucket": [{"label": "dry", "n": 40, "brier": 0.12}],
                    "drift_psi": {"temperature": 0.08, "humidity": 0.31, "pressure": None},
                },
            }
        ]
    )
    db = FakeMongoDb(model_registry=registry)

    models = await ModelRepository(db).list_models(slim=True)

    # The slice arrays never leave Atlas for a list request; ``drift_psi`` does,
    # because the badge needs its maximum.
    assert registry.find_calls[0][1] == SLIM_PROJECTION
    assert [model.name for model in models] == ["temp_prediction_1h_GradientBoostedTrees"]
    assert models[0].diagnostics is None
    assert models[0].drift_psi_max == 0.31


async def test_list_models_full_keeps_slices_and_also_reports_the_max():
    registry = FakeMongoCollection(
        [
            {
                "model_name": "temp_prediction_1h_GradientBoostedTrees",
                "timestamp": SEEN_AT,
                "diagnostics": {
                    "by_city": [{"label": "Madrid", "n": 24, "rmse": 1.2}],
                    "drift_psi": {"temperature": None},
                },
            }
        ]
    )
    db = FakeMongoDb(model_registry=registry)

    models = await ModelRepository(db).list_models()

    assert registry.find_calls[0][1] is None
    assert models[0].diagnostics is not None
    assert models[0].diagnostics.drift_psi == {"temperature": None}
    # All-null PSI is an absent state, not a zero.
    assert models[0].drift_psi_max is None


def test_model_from_doc_slim_keeps_the_max_and_drops_the_block():
    model = model_from_doc(
        {
            "model_name": "temp_prediction_1h_GradientBoostedTrees",
            "diagnostics": {
                "by_city": [{"label": "Madrid", "n": 24, "rmse": 1.2}],
                "drift_psi": {"temperature": "0.08", "humidity": 0.31},
            },
        },
        slim=True,
    )

    assert model is not None
    assert model.diagnostics is None
    assert model.drift_psi_max == 0.31


async def test_list_models_sorts_by_stage_then_recency_then_name():
    registry = FakeMongoCollection(
        [
            {"model_name": "b_model", "timestamp": SEEN_AT},
            {"model_name": "a_model", "timestamp": SEEN_AT},
        ]
    )
    db = FakeMongoDb(model_registry=registry)

    models = await ModelRepository(db).list_models()

    assert registry.cursors[0].sort_spec == [("timestamp", -1), ("model_name", 1)]
    assert [model.name for model in models] == ["a_model", "b_model"]


# ---------------------------------------------------------------------------
# Batch 4, Contract 3: additive diagnostics mapping
# ---------------------------------------------------------------------------


def test_model_maps_diagnostics_slices_and_drift():
    model = model_from_doc(
        {
            "model_name": "temp_prediction_1h_GradientBoostedTrees",
            "diagnostics": {
                "by_city": [
                    {
                        "label": "Madrid",
                        "n": 24,
                        "rmse": "1.2",
                        "mae": 1.0,
                        "bias": -0.1,
                        "brier": None,
                    }
                ],
                "by_hour_of_day": [
                    {"label": "0", "n": 10, "rmse": 1.3, "mae": 1.1, "bias": 0.0, "brier": None}
                ],
                "by_rain_bucket": [{"label": "dry", "n": 40, "brier": "0.12"}],
                "drift_psi": {"temperature": "0.08", "humidity": None},
            },
        }
    )

    assert model is not None and model.diagnostics is not None
    diagnostics = model.diagnostics
    assert diagnostics.by_city[0].label == "Madrid"
    assert diagnostics.by_city[0].n == 24
    assert diagnostics.by_city[0].rmse == 1.2  # stringly-typed number coerced
    assert diagnostics.by_city[0].brier is None
    assert diagnostics.by_hour_of_day[0].label == "0"
    assert diagnostics.by_rain_bucket[0].brier == 0.12
    assert diagnostics.by_rain_bucket[0].rmse is None
    assert diagnostics.drift_psi == {"temperature": 0.08, "humidity": None}


def test_model_without_diagnostics_is_none_never_invented():
    model = model_from_doc({"model_name": "rain_prediction_1h_RandomForest"})

    assert model is not None
    assert model.diagnostics is None


def test_model_non_dict_diagnostics_is_dropped():
    model = model_from_doc({"model_name": "rain_prediction_1h_RandomForest", "diagnostics": []})

    assert model is not None
    assert model.diagnostics is None


def test_model_diagnostics_skips_malformed_slices():
    model = model_from_doc(
        {
            "model_name": "rain_prediction_1h_RandomForest",
            "diagnostics": {"by_city": ["nope", {"n": 5}], "drift_psi": "x"},
        }
    )

    assert model is not None and model.diagnostics is not None
    assert model.diagnostics.by_city == []
    assert model.diagnostics.by_hour_of_day == []
    assert model.diagnostics.by_rain_bucket == []
    assert model.diagnostics.drift_psi == {}


# ---------------------------------------------------------------------------
# Batch 4, Contract 2: latest_per_city groups by (city, horizon_hours)
# ---------------------------------------------------------------------------

_PREDICTION_DOCS = [
    {
        "city": "Madrid",
        "source_timestamp": SEEN_AT,
        "horizon_hours": 1,
        "prediction_timestamp": SEEN_AT,
        "predicted_temperature": 21.5,
    },
    {
        "city": "Madrid",
        "source_timestamp": SEEN_AT - timedelta(hours=2),
        "horizon_hours": 1,
        "prediction_timestamp": SEEN_AT - timedelta(hours=2),
        "predicted_temperature": 20.0,
    },
    {
        "city": "Madrid",
        "source_timestamp": SEEN_AT,
        "horizon_hours": 3,
        "prediction_timestamp": SEEN_AT,
        "predicted_temperature": 22.0,
    },
]


async def test_latest_per_city_groups_per_horizon_with_index_backed_sort():
    predictions = FakeMongoCollection(_PREDICTION_DOCS)
    repo = PredictionRepository(FakeMongoDb(weather_predictions=predictions))

    result = await repo.latest_per_city()

    call = predictions.aggregate_calls[0]
    assert call["allowDiskUse"] is True
    # First stage filters to active registry cities; inner sort matches the
    # ``{city: 1, horizon_hours: 1, prediction_timestamp: -1}`` index.
    assert "city" in call["pipeline"][0]["$match"]
    assert call["pipeline"][1]["$sort"] == {
        "city": 1,
        "horizon_hours": 1,
        "prediction_timestamp": -1,
    }
    assert call["pipeline"][-1]["$sort"] == {"city": 1, "horizon_hours": 1}
    # One row per (city, horizon): the older h1 doc is grouped away.
    assert [(p.horizon_hours, p.predicted_temperature) for p in result] == [(1, 21.5), (3, 22.0)]


async def test_latest_per_city_filters_horizon():
    predictions = FakeMongoCollection(_PREDICTION_DOCS)
    repo = PredictionRepository(FakeMongoDb(weather_predictions=predictions))

    result = await repo.latest_per_city(horizon=3)

    pipeline = predictions.aggregate_calls[0]["pipeline"]
    assert pipeline[0]["$match"]["horizon_hours"] == 3
    assert "city" in pipeline[0]["$match"]
    assert [p.horizon_hours for p in result] == [3]


async def test_for_city_filters_by_horizon():
    predictions = FakeMongoCollection(_PREDICTION_DOCS)
    repo = PredictionRepository(FakeMongoDb(weather_predictions=predictions))

    result = await repo.for_city("Madrid", horizon=3)

    assert predictions.find_calls[0][0] == {"city": "Madrid", "horizon_hours": 3}
    assert [p.horizon_hours for p in result] == [3]


def test_city_from_doc_recovers_the_seed_country_of_a_pre_migration_row():
    """A registry row written before `(name, country)` must still be served.

    Rejecting it made `/api/cities` answer `[]` between a backend deploy and the
    migration, which the UI shows as "no stations registered" even though the
    map still had observations.
    """
    mapped = city_from_doc({"name": "Madrid", "latitude": 40.4168, "longitude": -3.7038})

    assert mapped is not None
    assert mapped.country == "ES"


def test_city_from_doc_still_refuses_an_unknown_name_without_a_country():
    """Refusing an unknown row beats guessing a country and colliding two stations."""
    assert city_from_doc({"name": "Nowhere", "latitude": 1.0, "longitude": 2.0}) is None


class _Cities:
    """Minimal Motor double for the registry identity rules."""

    def __init__(self, documents):
        self.documents = list(documents)

    async def find_one(self, query):
        for document in self.documents:
            if all(document.get(key) == value for key, value in query.items()):
                return document
        return None

    async def replace_one(self, query, document, upsert=False):
        for index, existing in enumerate(self.documents):
            if all(existing.get(key) == value for key, value in query.items()):
                self.documents[index] = document
                return
        if upsert:
            self.documents.append(document)


class _Db:
    def __init__(self, cities):
        self.cities = cities

    def __getitem__(self, name):
        assert name == "cities"
        return self.cities


async def test_get_sees_a_pre_migration_row_so_upsert_does_not_duplicate_it():
    """A legacy row without `country` must still be the same station.

    Otherwise POSTing an existing seeded city inserted a second document, and the
    read fallback then served both as the same station.
    """
    cities = _Cities(
        [{"name": "Madrid", "name_key": "madrid", "latitude": 40.4, "longitude": -3.7}]
    )
    repo = CityRepository(_Db(cities))

    found = await repo.get("Madrid", "ES")

    assert found is not None
    assert found.country == "ES"


async def test_get_still_rejects_a_legacy_row_from_another_country():
    cities = _Cities(
        [{"name": "Pasadena", "name_key": "pasadena", "latitude": 1.0, "longitude": 2.0}]
    )
    repo = CityRepository(_Db(cities))

    assert await repo.get("Nowhere", "ES") is None
