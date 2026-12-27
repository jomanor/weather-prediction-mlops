"""Unit tests for ``scripts/spain_cities.py`` and ``scripts/sync_cities.py``."""

from __future__ import annotations

import re
import sys
from typing import Any

import mongomock
import pytest
from pymongo.errors import BulkWriteError

from tests.conftest import REPO_ROOT, eval_python_constant

SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import spain_cities as sc  # noqa: E402
import sync_cities as sy  # noqa: E402

BACKEND_CITIES_SOURCE = REPO_ROOT / "backend" / "app" / "core" / "cities.py"


class _CommandDbProxy:
    """Wrap a mongomock DB so ``db.command('dbStats' / 'collStats')`` returns scripted stats."""

    def __init__(
        self,
        db,
        *,
        db_stats: dict[str, Any] | Exception | None = None,
        coll_stats: dict[str, Any] | Exception | None = None,
    ):
        self._db = db
        self._db_stats = db_stats
        self._coll_stats = coll_stats

    def __getitem__(self, name: str):
        return self._db[name]

    def command(self, name: str, *args, **kwargs):
        if name == "dbStats":
            if isinstance(self._db_stats, Exception):
                raise self._db_stats
            return self._db_stats if self._db_stats is not None else {}
        if name == "collStats":
            if isinstance(self._coll_stats, Exception):
                raise self._coll_stats
            return self._coll_stats if self._coll_stats is not None else {}
        return self._db.command(name, *args, **kwargs)


class _FakeClient:
    def __init__(self, db):
        self._db = db
        self.closed = False

    def __getitem__(self, name: str):
        return self._db

    def close(self):
        self.closed = True


# ---------------------------------------------------------------------------
# 54-city catalog integrity
# ---------------------------------------------------------------------------


class TestSpainCitiesCatalog:
    def test_exact_54_station_breakdown(self):
        assert len(sc.SPAIN_CITIES) == 54
        capitals = [c for c in sc.SPAIN_CITIES if c.kind == "capital"]
        autonomous = [c for c in sc.SPAIN_CITIES if c.kind == "autonomous_city"]
        legacy = [c for c in sc.SPAIN_CITIES if c.kind == "legacy"]
        assert len(capitals) == 50
        assert len(autonomous) == 2
        assert len(legacy) == 2
        assert sc.AUTONOMOUS_CITY_NAMES == frozenset({"Ceuta", "Melilla"})
        assert sc.LEGACY_CITY_NAMES == frozenset({"El Ejido", "Paterna"})

    def test_covers_all_52_ine_provinces_01_through_52(self):
        provinces = {c.ine_province for c in sc.SPAIN_CITIES}
        expected = {f"{code:02d}" for code in range(1, 53)}
        assert provinces == expected

    def test_unique_names_name_keys_and_5_digit_aemet_codes(self):
        names = [c.name for c in sc.SPAIN_CITIES]
        keys = [c.name_key for c in sc.SPAIN_CITIES]
        codes = [c.aemet_code for c in sc.SPAIN_CITIES]
        assert len(names) == len(set(names)) == 54
        assert len(keys) == len(set(keys)) == 54
        assert len(codes) == len(set(codes)) == 54
        assert all(re.fullmatch(r"\d{5}", code) for code in codes)

    def test_preserves_malaga_byte_exact_and_verified_ine_codes(self):
        assert "Malaga" in sc.SPAIN_CITIES_BY_NAME
        assert "Málaga" not in sc.SPAIN_CITIES_BY_NAME
        assert sc.SPAIN_AEMET_INE_CODES["Malaga"] == "29067"
        assert sc.SPAIN_AEMET_INE_CODES["Madrid"] == "28079"
        assert sc.SPAIN_AEMET_INE_CODES["Las Palmas de Gran Canaria"] == "35016"
        assert sc.SPAIN_AEMET_INE_CODES["Santa Cruz de Tenerife"] == "38038"
        assert sc.SPAIN_AEMET_INE_CODES["Huelva"] == "21041"
        assert sc.SPAIN_AEMET_INE_CODES["Ceuta"] == "51001"
        assert sc.SPAIN_AEMET_INE_CODES["Melilla"] == "52001"
        assert sc.SPAIN_AEMET_INE_CODES["El Ejido"] == "04079"
        assert sc.SPAIN_AEMET_INE_CODES["Paterna"] == "46190"

    def test_all_backend_default_cities_are_preserved_with_exact_coordinates(self):
        backend_defaults = eval_python_constant(BACKEND_CITIES_SOURCE, "DEFAULT_CITIES")
        for name, lat, lon, country in backend_defaults:
            assert name in sc.SPAIN_CITIES_BY_NAME, f"missing legacy city {name!r}"
            city = sc.SPAIN_CITIES_BY_NAME[name]
            assert city.latitude == pytest.approx(lat)
            assert city.longitude == pytest.approx(lon)
            assert city.country == country == "ES"

    def test_coordinates_elevation_and_metadata_are_valid_for_spain(self):
        for city in sc.SPAIN_CITIES:
            assert city.country == "ES"
            assert city.province and city.autonomous_community and city.region
            assert 0 <= city.elevation <= 2000
            if city.autonomous_community == "Canarias":
                assert 27.5 <= city.latitude <= 29.5
                assert -18.2 <= city.longitude <= -13.3
            else:
                assert 35.0 <= city.latitude <= 44.0
                assert -9.5 <= city.longitude <= 4.5

            doc = city.to_mongo_document()
            assert doc["name"] == city.name
            assert doc["name_key"] == city.name.strip().casefold()
            assert doc["country"] == "ES"
            assert doc["aemet_code"] == city.aemet_code
            assert doc["elevation"] == city.elevation
            assert doc["autonomous_community"] == city.autonomous_community
            assert doc["region"] == city.region

    def test_derived_default_cities_tuple_matches_catalog(self):
        assert len(sc.SPAIN_DEFAULT_CITIES) == 54
        assert sc.SPAIN_DEFAULT_CITIES[0] == ("Madrid", 40.4168, -3.7038, "ES")


# ---------------------------------------------------------------------------
# Atlas M0 pre-flight checks
# ---------------------------------------------------------------------------


class TestAtlasM0Preflight:
    def test_healthy_cluster_produces_no_warnings(self):
        raw_db = mongomock.MongoClient()["weather_db"]
        db = _CommandDbProxy(
            raw_db,
            db_stats={"dataSize": 120 * sy.MB, "indexSize": 20 * sy.MB},
            coll_stats={"count": 50_000, "avgObjSize": 493},
        )

        report = sy.check_atlas_m0_preflight(db)

        assert report.available is True
        assert report.total_mb == pytest.approx(140.0)
        assert report.near_limit is False
        assert report.over_block_threshold is False
        assert report.warnings == []

    def test_near_limit_and_uncompacted_features_emit_warnings(self):
        raw_db = mongomock.MongoClient()["weather_db"]
        db = _CommandDbProxy(
            raw_db,
            db_stats={"dataSize": 395 * sy.MB, "indexSize": 29 * sy.MB},  # 424 MiB (82.8%)
            coll_stats={"count": 65_800, "avgObjSize": 4185},
        )

        report = sy.check_atlas_m0_preflight(db)

        assert report.available is True
        assert report.near_limit is True
        assert report.over_block_threshold is False
        assert len(report.warnings) == 2
        assert "424.0 MiB / 512 MiB" in report.warnings[0]
        assert "pipeline.features --full" in report.warnings[0]
        assert "avgObjSize is 4185 B" in report.warnings[1]

    def test_unavailable_dbstats_degrades_gracefully(self):
        raw_db = mongomock.MongoClient()["weather_db"]
        db = _CommandDbProxy(raw_db, db_stats=RuntimeError("not authorized"))

        report = sy.check_atlas_m0_preflight(db)

        assert report.available is False
        assert report.error is not None
        assert "not authorized" in report.error
        assert report.warnings == []


# ---------------------------------------------------------------------------
# Idempotent sync behavior
# ---------------------------------------------------------------------------


class TestSyncCities:
    def test_dry_run_does_not_write_any_documents(self):
        raw_db = mongomock.MongoClient()["weather_db"]
        db = _CommandDbProxy(
            raw_db,
            db_stats={"dataSize": 80 * sy.MB, "indexSize": 10 * sy.MB},
        )

        plan, blocked = sy.sync_cities(db, apply=False)

        assert blocked is False
        assert plan.catalog_total == 54
        assert len(plan.to_insert) == 54
        assert raw_db["cities"].count_documents({}) == 0

    def test_apply_inserts_54_cities_and_is_idempotent_on_rerun(self):
        raw_db = mongomock.MongoClient()["weather_db"]
        db = _CommandDbProxy(
            raw_db,
            db_stats={"dataSize": 100 * sy.MB, "indexSize": 10 * sy.MB},
        )

        first_plan, blocked_first = sy.sync_cities(db, apply=True)
        assert blocked_first is False
        assert first_plan.inserted == 54
        assert first_plan.skipped == 0
        assert raw_db["cities"].count_documents({}) == 54
        assert first_plan.index_present is True

        # Mutate a sentinel field on an existing station to prove re-run never overwrites it.
        raw_db["cities"].update_one({"name": "Madrid"}, {"$set": {"custom_note": "keep-me"}})

        second_plan, blocked_second = sy.sync_cities(db, apply=True)
        assert blocked_second is False
        assert second_plan.inserted == 0
        assert second_plan.skipped == 54
        assert len(second_plan.to_insert) == 0
        assert raw_db["cities"].count_documents({}) == 54
        assert raw_db["cities"].find_one({"name": "Madrid"})["custom_note"] == "keep-me"

    def test_preserves_existing_14_stations_legacy_docs_and_custom_stations(self):
        raw_db = mongomock.MongoClient()["weather_db"]
        # Seed 13 existing stations with country="ES", 1 pre-migration legacy doc
        # without country ("Malaga"), and 1 custom operator station ("Faro", "PT").
        for city in sc.SPAIN_CITIES[:13]:
            raw_db["cities"].insert_one(
                {
                    "name": city.name,
                    "name_key": city.name_key,
                    "country": "ES",
                    "latitude": city.latitude,
                    "longitude": city.longitude,
                    "operator_tag": "original",
                }
            )
        paterna = sc.SPAIN_CITIES[13]
        raw_db["cities"].insert_one(
            {
                "name": paterna.name,
                "name_key": paterna.name_key,
                "latitude": paterna.latitude,
                "longitude": paterna.longitude,
            }
        )
        raw_db["cities"].insert_one(
            {
                "name": "Faro",
                "name_key": "faro",
                "country": "PT",
                "latitude": 37.0194,
                "longitude": -7.9322,
            }
        )

        db = _CommandDbProxy(
            raw_db,
            db_stats={"dataSize": 100 * sy.MB, "indexSize": 10 * sy.MB},
        )
        plan, blocked = sy.sync_cities(db, apply=True)

        assert blocked is False
        assert len(plan.already_present) == 13
        assert plan.legacy_matched == ["Paterna"]
        assert plan.extra_preserved == ["Faro"]
        assert plan.inserted == 40
        assert plan.skipped == 14
        # 14 original + 1 custom + 40 new = 55 total; nothing wiped or duplicated.
        assert raw_db["cities"].count_documents({}) == 55
        assert raw_db["cities"].find_one({"name": "Madrid"})["operator_tag"] == "original"
        assert raw_db["cities"].find_one({"name": "Faro", "country": "PT"}) is not None

    def test_blocks_unforced_apply_above_critical_atlas_m0_threshold(self):
        raw_db = mongomock.MongoClient()["weather_db"]
        db = _CommandDbProxy(
            raw_db,
            db_stats={"dataSize": 420 * sy.MB, "indexSize": 30 * sy.MB},  # 450 MiB (87.9%)
        )

        plan, blocked = sy.sync_cities(db, apply=True, force=False)
        assert blocked is True
        assert raw_db["cities"].count_documents({}) == 0

        forced_plan, forced_blocked = sy.sync_cities(db, apply=True, force=True)
        assert forced_blocked is False
        assert forced_plan.inserted == 54
        assert raw_db["cities"].count_documents({}) == 54

        # Once all 54 stations are present, re-running --apply does not block (0 pending).
        noop_plan, noop_blocked = sy.sync_cities(db, apply=True, force=False)
        assert noop_blocked is False
        assert noop_plan.inserted == 0

    def test_apply_handles_duplicate_key_bulk_error_and_raises_on_real_error(self):
        class _DupColl:
            def index_information(self):
                return {"_id_": {"key": [("_id", 1)]}}

            def create_index(self, *args, **kwargs):
                return sy.UNIQUE_INDEX_NAME

            def bulk_write(self, ops, ordered=False):
                raise BulkWriteError(
                    {
                        "writeErrors": [{"code": 11000, "errmsg": "dup"}],
                        "nUpserted": len(ops) - 1,
                    }
                )

        class _ErrColl(_DupColl):
            def bulk_write(self, ops, ordered=False):
                raise BulkWriteError({"writeErrors": [{"code": 8000, "errmsg": "quota exceeded"}]})

        plan = sy.SyncPlan(catalog_total=2, to_insert=list(sc.SPAIN_CITIES[:2]))
        result = sy.apply_sync({"cities": _DupColl()}, plan)
        assert result.inserted == 1
        assert result.skipped == 1

        plan2 = sy.SyncPlan(catalog_total=2, to_insert=list(sc.SPAIN_CITIES[:2]))
        with pytest.raises(RuntimeError, match="non-duplicate"):
            sy.apply_sync({"cities": _ErrColl()}, plan2)

    def test_apply_uses_single_unordered_bulk_write_with_set_on_insert(self):
        class _BulkResult:
            def __init__(self, upserted_count: int):
                self.upserted_count = upserted_count

        class _BulkRecordingColl:
            def __init__(self):
                self.batches: list[tuple[list, bool]] = []

            def index_information(self):
                return {
                    "_id_": {"key": [("_id", 1)]},
                    "name_key_1_country_1": {
                        "key": [("name_key", 1), ("country", 1)],
                        "unique": True,
                    },
                }

            def find(self, *args, **kwargs):
                return []

            def bulk_write(self, ops, ordered=True):
                ops_list = list(ops)
                self.batches.append((ops_list, ordered))
                return _BulkResult(len(ops_list))

        coll = _BulkRecordingColl()
        db = _CommandDbProxy(
            {"cities": coll},
            db_stats={"dataSize": 50 * sy.MB, "indexSize": 5 * sy.MB},
        )
        plan, blocked = sy.sync_cities(db, apply=True)

        assert blocked is False
        assert plan.inserted == 54
        assert len(coll.batches) == 1
        ops, ordered = coll.batches[0]
        assert ordered is False
        assert len(ops) == 54
        assert all("$setOnInsert" in op._doc and op._upsert is True for op in ops)
        assert ops[0]._filter == {"name_key": "madrid", "country": "ES"}


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


class TestSyncCitiesCli:
    def test_offline_dry_run_without_mongo_uri_exits_0(self, monkeypatch, capsys):
        monkeypatch.delenv("MONGO_URI", raising=False)
        monkeypatch.delenv("MONGO_URL", raising=False)

        rc = sy.main(["--dry-run"])

        assert rc == 0
        out = capsys.readouterr().out
        assert "Catalog stations   : 54" in out
        assert "[DRY RUN]" in out

    def test_apply_without_mongo_uri_exits_1(self, monkeypatch, capsys):
        monkeypatch.delenv("MONGO_URI", raising=False)
        monkeypatch.delenv("MONGO_URL", raising=False)

        rc = sy.main(["--apply"])

        assert rc == 1
        assert "MONGO_URI" in capsys.readouterr().err

    def test_cli_apply_warns_near_limit_and_refuses_when_blocked(self, monkeypatch, capsys):
        raw_db = mongomock.MongoClient()["weather_db"]
        blocked_db = _CommandDbProxy(
            raw_db,
            db_stats={"dataSize": 430 * sy.MB, "indexSize": 25 * sy.MB},  # 455 MiB (88.9%)
        )
        fake_client = _FakeClient(blocked_db)
        monkeypatch.setattr(sy, "MongoClient", lambda *a, **k: fake_client)

        rc_blocked = sy.main(["--apply", "--mongo-url", "mongodb://fake"])
        assert rc_blocked == 1
        assert fake_client.closed is True
        err = capsys.readouterr().err
        assert "[WARN]" in err
        assert "Refusing to insert 54 new station(s)" in err

        # With --force, CLI succeeds and writes all 54 stations.
        fake_client2 = _FakeClient(blocked_db)
        monkeypatch.setattr(sy, "MongoClient", lambda *a, **k: fake_client2)
        rc_forced = sy.main(["--apply", "--force", "--mongo-url", "mongodb://fake"])
        assert rc_forced == 0
        assert raw_db["cities"].count_documents({}) == 54
        assert "Inserted           : 54" in capsys.readouterr().out
