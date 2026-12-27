"""TTL reconciliation: a changed retention window must actually apply.

`create_index` with a different `expireAfterSeconds` is not an upsert — Mongo
raises `IndexOptionsConflict` (85) and keeps the old window, which is how a
retention cut could ship and never take effect while logging an error on every
boot. `collMod` is the only in-place edit; these tests pin that behaviour.
"""

from app.core.config import Settings
from app.db.mongo import TTL_INDEXES, _ensure_ttl, ensure_indexes, ttl_indexes_for


class _FakeCollection:
    def __init__(self, existing: dict | None = None):
        self.name = "raw_weather"
        self._existing = existing or {}
        self.created: list[dict] = []
        self.commands: list[dict] = []
        self.database = self

    async def index_information(self):
        return self._existing

    async def create_index(self, keys, **kwargs):
        self.created.append({"keys": keys, **kwargs})
        return "created"

    async def command(self, cmd):
        self.commands.append(cmd)
        return {"ok": 1}


async def test_creates_the_ttl_index_when_absent():
    collection = _FakeCollection()

    await _ensure_ttl(collection, "timestamp", 180 * 86400)

    assert collection.created == [{"keys": [("timestamp", 1)], "expireAfterSeconds": 15552000}]
    assert collection.commands == []


async def test_moves_an_existing_window_with_collmod():
    collection = _FakeCollection({"timestamp_1": {"expireAfterSeconds": 15552000}})

    await _ensure_ttl(collection, "timestamp", 120 * 86400)

    assert collection.created == [], "a change must not re-run create_index (it raises)"
    assert collection.commands == [
        {
            "collMod": "raw_weather",
            "index": {"name": "timestamp_1", "expireAfterSeconds": 10368000},
        }
    ]


async def test_leaves_a_matching_window_untouched():
    collection = _FakeCollection({"timestamp_1": {"expireAfterSeconds": 15552000}})

    await _ensure_ttl(collection, "timestamp", 180 * 86400)

    assert collection.created == []
    assert collection.commands == []


def test_retention_stays_at_the_approved_window():
    """Atlas M0 54-city retention defaults: raw 30d, features 180d, pred 14d, errors 30d."""
    assert TTL_INDEXES["raw_weather"] == [("timestamp", 30 * 86400)]
    assert TTL_INDEXES["weather_features"] == [("timestamp", 180 * 86400)]
    assert TTL_INDEXES["weather_predictions"] == [("prediction_timestamp", 14 * 86400)]
    assert TTL_INDEXES["prediction_errors"] == [("target_timestamp", 30 * 86400)]
    assert TTL_INDEXES["weather_data"] == [("timestamp", 30 * 86400)]


def test_ttl_windows_remain_env_configurable(monkeypatch):
    monkeypatch.setenv("TTL_RAW_WEATHER_DAYS", "45")
    monkeypatch.setenv("TTL_WEATHER_FEATURES_DAYS", "120")
    monkeypatch.setenv("TTL_WEATHER_PREDICTIONS_DAYS", "21")
    monkeypatch.setenv("TTL_PREDICTION_ERRORS_DAYS", "60")
    settings = Settings(_env_file=None)

    resolved = ttl_indexes_for(settings)
    assert resolved["raw_weather"] == [("timestamp", 45 * 86400)]
    assert resolved["weather_features"] == [("timestamp", 120 * 86400)]
    assert resolved["weather_predictions"] == [("prediction_timestamp", 21 * 86400)]
    assert resolved["prediction_errors"] == [("target_timestamp", 60 * 86400)]


async def test_ensure_indexes_applies_settings_ttl_overrides():
    class _Db:
        def __init__(self) -> None:
            self.collections: dict[str, _FakeCollection] = {}

        def __getitem__(self, name: str) -> _FakeCollection:
            if name not in self.collections:
                coll = _FakeCollection()
                coll.name = name
                self.collections[name] = coll
            return self.collections[name]

    db = _Db()
    custom = Settings(
        _env_file=None,
        ttl_raw_weather_days=20,
        ttl_weather_features_days=150,
        ttl_weather_predictions_days=10,
        ttl_prediction_errors_days=25,
    )
    await ensure_indexes(db, settings=custom)  # type: ignore[arg-type]

    assert {"keys": [("timestamp", 1)], "expireAfterSeconds": 20 * 86400} in db[
        "raw_weather"
    ].created
    assert {"keys": [("timestamp", 1)], "expireAfterSeconds": 150 * 86400} in db[
        "weather_features"
    ].created
    assert {"keys": [("prediction_timestamp", 1)], "expireAfterSeconds": 10 * 86400} in db[
        "weather_predictions"
    ].created
    assert {"keys": [("target_timestamp", 1)], "expireAfterSeconds": 25 * 86400} in db[
        "prediction_errors"
    ].created
