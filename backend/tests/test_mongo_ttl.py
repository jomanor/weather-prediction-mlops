"""TTL reconciliation: a changed retention window must actually apply.

`create_index` with a different `expireAfterSeconds` is not an upsert — Mongo
raises `IndexOptionsConflict` (85) and keeps the old window, which is how a
retention cut could ship and never take effect while logging an error on every
boot. `collMod` is the only in-place edit; these tests pin that behaviour.
"""

from app.db.mongo import TTL_INDEXES, _ensure_ttl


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
    """180 days is the approved policy; a cut deletes history and needs sign-off."""
    assert TTL_INDEXES["raw_weather"] == [("timestamp", 180 * 86400)]
