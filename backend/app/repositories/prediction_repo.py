"""MongoDB access for ``weather_predictions`` (written by ``pipeline/inference.py``)."""

from datetime import datetime
from typing import Any

from fastapi import Depends
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.core.coerce import as_utc, to_float, to_int
from app.db.mongo import DEFAULT_QUERY_MAX_TIME_MS, get_db
from app.repositories.city_repo import registry_names
from app.schemas.predictions import Prediction

#: Hard upper bound on bulk prediction range scans.
MAX_BULK_PREDICTIONS = 20_000


def prediction_from_doc(doc: dict[str, Any]) -> Prediction | None:
    """``weather_predictions`` document -> Prediction."""
    source_timestamp = as_utc(doc.get("source_timestamp"))
    if source_timestamp is None:
        return None

    return Prediction(
        city=doc.get("city", "unknown"),
        source_timestamp=source_timestamp,
        prediction_timestamp=as_utc(doc.get("prediction_timestamp")) or source_timestamp,
        horizon_hours=to_int(doc.get("horizon_hours")) or 1,
        predicted_temperature=to_float(doc.get("predicted_temperature")),
        predicted_rain=to_float(doc.get("predicted_rain")),
        observed_temperature=to_float(doc.get("observed_temperature")),
        temp_lower=to_float(doc.get("temp_lower")),
        temp_upper=to_float(doc.get("temp_upper")),
        interval_level=to_float(doc.get("interval_level")),
        temp_model_name=doc.get("temp_model_name"),
        temp_model_version=doc.get("temp_model_version"),
        rain_model_name=doc.get("rain_model_name"),
        rain_model_version=doc.get("rain_model_version"),
    )


def _map_all(docs: list[dict[str, Any]]) -> list[Prediction]:
    return [pred for pred in (prediction_from_doc(doc) for doc in docs) if pred is not None]


class PredictionRepository:
    def __init__(self, db: AsyncIOMotorDatabase) -> None:
        self._db = db

    @property
    def _collection(self):
        return self._db["weather_predictions"]

    async def latest_per_city(self, horizon: int | None = None) -> list[Prediction]:
        # One row per ``(city, horizon_hours)`` filtered to the active station
        # registry so deleted stations never linger. With ``horizon`` set, the
        # ``$match`` pairs with ``{horizon_hours: 1, city: 1, prediction_timestamp: -1}``;
        # without it, ``{city: 1, horizon_hours: 1, prediction_timestamp: -1}``
        # feeds the sort directly.
        names = await registry_names(self._db)
        match_filter: dict[str, Any] = {"city": {"$in": names}}
        if horizon is not None:
            match_filter["horizon_hours"] = horizon

        pipeline: list[dict[str, Any]] = [
            {"$match": match_filter},
            {"$sort": {"city": 1, "horizon_hours": 1, "prediction_timestamp": -1}},
            {
                "$group": {
                    "_id": {"city": "$city", "horizon_hours": "$horizon_hours"},
                    "latest": {"$first": "$$ROOT"},
                }
            },
            {"$replaceRoot": {"newRoot": "$latest"}},
            {"$sort": {"city": 1, "horizon_hours": 1}},
        ]
        docs = [
            doc
            async for doc in self._collection.aggregate(
                pipeline, allowDiskUse=True, maxTimeMS=DEFAULT_QUERY_MAX_TIME_MS
            )
        ]
        return _map_all(docs)

    async def for_city(
        self, city: str, limit: int = 48, horizon: int | None = None
    ) -> list[Prediction]:
        query: dict[str, Any] = {"city": city}
        if horizon is not None:
            query["horizon_hours"] = horizon
        cursor = self._collection.find(query).sort("prediction_timestamp", -1).limit(limit)
        return _map_all([doc async for doc in cursor])

    async def find_range(
        self,
        city: str,
        start: datetime,
        end: datetime,
        *,
        horizon: int | None = None,
        limit: int = 2000,
    ) -> list[Prediction]:
        """Predictions for one city with ``source_timestamp`` in ``[start, end]``."""
        query: dict[str, Any] = {
            "city": city,
            "source_timestamp": {"$gte": start, "$lte": end},
        }
        if horizon is not None:
            query["horizon_hours"] = horizon
            sort_spec: list[tuple[str, int]] = [
                ("city", 1),
                ("horizon_hours", 1),
                ("source_timestamp", 1),
            ]
        else:
            sort_spec = [("city", 1), ("source_timestamp", 1)]
        cursor = self._collection.find(query).sort(sort_spec).limit(limit)
        return _map_all([doc async for doc in cursor])

    async def find_many_in_range(
        self,
        cities: list[str],
        start: datetime,
        end: datetime,
        *,
        horizon: int | None = None,
        limit: int = MAX_BULK_PREDICTIONS,
    ) -> list[Prediction]:
        """Bulk range read for multiple cities, index-backed on (city, horizon, source_ts)."""
        requested = list(dict.fromkeys(city for city in cities if city))
        if not requested:
            return []
        query: dict[str, Any] = {
            "city": {"$in": requested},
            "source_timestamp": {"$gte": start, "$lte": end},
        }
        if horizon is not None:
            query["horizon_hours"] = horizon
        sort_spec: list[tuple[str, int]] = [
            ("city", 1),
            ("horizon_hours", 1),
            ("source_timestamp", -1),
        ]
        cursor = self._collection.find(query).sort(sort_spec).limit(limit)
        predictions = _map_all([doc async for doc in cursor])
        predictions.sort(key=lambda item: (item.city, item.horizon_hours, item.source_timestamp))
        return predictions


def get_prediction_repo(db: AsyncIOMotorDatabase = Depends(get_db)) -> PredictionRepository:
    return PredictionRepository(db)
