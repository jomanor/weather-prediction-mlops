"""In-memory stand-ins for the repositories and the AEMET service.

Used through FastAPI dependency overrides, so the whole suite runs offline.
"""

import copy
from datetime import datetime

from app.repositories.city_repo import AmbiguousCityError
from app.repositories.model_repo import max_drift_psi
from app.repositories.weather_repo import _downsample_by_step
from app.schemas.city import City, GeoResult
from app.schemas.models import ModelInfo
from app.schemas.predictions import Prediction
from app.schemas.quality import CityQuality
from app.schemas.weather import CurrentWeather
from app.services.aemet import AemetForecast
from app.services.geo import GeocodingError


class FakeMongoCursor:
    """Async cursor double that honours ``sort()``, ``limit()`` and ``projection``.

    A cursor that ignores these hides the two failure modes this suite exists to
    catch: a sort direction that does not match the index, and a projection that
    drops a field the mapper needs.
    """

    def __init__(self, documents: list[dict], projection: dict | None = None) -> None:
        self._documents = documents
        self._projection = projection
        self._sort: list[tuple[str, int]] = []
        self._limit: int | None = None
        #: Recorded so tests can assert the requested sort/index direction.
        self.sort_spec: list[tuple[str, int]] = []

    def sort(self, spec, direction: int | None = None):
        self._sort = [(spec, direction)] if direction is not None else list(spec)
        self.sort_spec = list(self._sort)
        return self

    def limit(self, count: int):
        self._limit = count
        return self

    def _resolved(self) -> list[dict]:
        documents = list(self._documents)
        # Stable multi-key sort: apply keys least-significant first.
        for key, direction in reversed(self._sort):
            documents.sort(key=lambda doc, k=key: doc.get(k), reverse=direction < 0)
        if self._limit is not None:
            documents = documents[: self._limit]
        return [_apply_projection(doc, self._projection) for doc in documents]

    def __aiter__(self):
        self._iterator = iter(self._resolved())
        return self

    async def __anext__(self):
        try:
            return next(self._iterator)
        except StopIteration:
            raise StopAsyncIteration from None


def _apply_projection(document: dict, projection: dict | None) -> dict:
    """Apply a Mongo projection: inclusion (any truthy value) or exclusion (all 0).

    Mongo forbids mixing the two shapes in one projection, so "every value is
    falsy" identifies an exclusion projection unambiguously.
    """
    if not projection:
        return document
    if not any(projection.values()):
        projected = copy.deepcopy(document)
        for path in projection:
            *parents, leaf = path.split(".")
            target: object = projected
            for part in parents:
                target = target.get(part) if isinstance(target, dict) else None
            if isinstance(target, dict):
                target.pop(leaf, None)
        return projected
    projected: dict = {}
    for path, include in projection.items():
        if not include:
            continue
        value: object = document
        for part in path.split("."):
            if isinstance(value, dict) and part in value:
                value = value[part]
            else:
                value = None
                break
        if value is None:
            continue
        target = projected
        parts = path.split(".")
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        target[parts[-1]] = value
    return projected


class _ReplaceResult:
    """Minimal ``UpdateResult`` stand-in for ``replace_one``."""

    def __init__(self, matched: bool, upserted_id) -> None:
        self.matched_count = 1 if matched else 0
        self.modified_count = 1 if matched else 0
        self.upserted_id = None if matched else upserted_id


def _matches(document: dict, query: dict) -> bool:
    for key, expected in query.items():
        actual = document.get(key)
        if isinstance(expected, dict):
            if "$in" in expected and actual not in expected["$in"]:
                return False
            if "$gte" in expected and not (actual is not None and actual >= expected["$gte"]):
                return False
            if "$gt" in expected and not (actual is not None and actual > expected["$gt"]):
                return False
            if "$lte" in expected and not (actual is not None and actual <= expected["$lte"]):
                return False
        elif actual != expected:
            return False
    return True


def _resolve(expression, document: dict):
    """Evaluate the small expression subset the repo's pipelines use."""
    if isinstance(expression, str) and expression.startswith("$"):
        return document.get(expression[1:])
    if isinstance(expression, dict):
        if "$cond" in expression:
            condition, then, otherwise = expression["$cond"]
            return (
                _resolve(then, document)
                if _resolve(condition, document)
                else _resolve(otherwise, document)
            )
        if "$ne" in expression:
            left, right = expression["$ne"]
            return _resolve(left, document) != _resolve(right, document)
        raise AssertionError(f"FakeMongoCollection: unsupported expression {expression}")
    return expression


def _group_id_value(spec, document: dict):
    if isinstance(spec, str) and spec.startswith("$"):
        return document.get(spec[1:])
    if isinstance(spec, dict):
        return {
            key: _resolve(value, document) if isinstance(value, str) else value
            for key, value in spec.items()
        }
    return spec


def _group_key(spec, document: dict):
    value = _group_id_value(spec, document)
    return tuple(sorted(value.items())) if isinstance(value, dict) else value


def _group(documents: list[dict], spec: dict) -> list[dict]:
    """``$group`` with ``$first``, ``$avg``, ``$sum`` and ``$cond``/``$ne``.

    That is exactly what the repositories' pipelines use; anything else raises so
    a new pipeline cannot pass here while failing against a real server.
    """
    groups: dict = {}
    order: list = []
    state: dict = {}
    for document in documents:
        key = _group_key(spec.get("_id"), document)
        if key not in groups:
            groups[key] = {"_id": _group_id_value(spec.get("_id"), document)}
            state[key] = {}
            order.append(key)
        for name, accumulator in spec.items():
            if name == "_id":
                continue
            if not isinstance(accumulator, dict):
                raise AssertionError(f"FakeMongoCollection: unsupported accumulator {accumulator}")
            bucket = state[key].setdefault(name, {})
            if "$first" in accumulator:
                bucket.setdefault("value", document)
            elif "$avg" in accumulator:
                value = _resolve(accumulator["$avg"], document)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    bucket.setdefault("values", []).append(value)
            elif "$sum" in accumulator:
                bucket["sum"] = bucket.get("sum", 0) + _resolve(accumulator["$sum"], document)
            else:
                raise AssertionError(f"FakeMongoCollection: unsupported accumulator {accumulator}")

    for key in order:
        for name, bucket in state[key].items():
            if "value" in bucket:
                groups[key][name] = bucket["value"]
            elif "values" in bucket:
                values = bucket["values"]
                groups[key][name] = sum(values) / len(values) if values else None
            else:
                groups[key][name] = bucket.get("sum", 0)
    return [groups[key] for key in order]


class FakeMongoCollection:
    """Collection double: filters, then hands a cursor that sorts/projects."""

    def __init__(self, documents: list[dict] | None = None) -> None:
        self.documents = list(documents or [])
        self.find_calls: list[tuple[dict, dict | None]] = []
        self.cursors: list[FakeMongoCursor] = []
        #: Recorded aggregate requests so tests can pin the pipeline shape
        #: (index-backed sort, ``allowDiskUse``).
        self.aggregate_calls: list[dict] = []
        #: Recorded ``replace_one`` calls: (query, document, upsert).
        self.replace_calls: list[tuple[dict, dict, bool]] = []

    async def replace_one(self, query, document, upsert=False):
        self.replace_calls.append((query, document, upsert))
        for index, existing in enumerate(self.documents):
            if _matches(existing, query):
                self.documents[index] = document
                return _ReplaceResult(True, document.get("_id"))
        if upsert:
            self.documents.append(document)
            return _ReplaceResult(False, document.get("_id"))
        return _ReplaceResult(False, None)

    def find(self, query, projection=None):
        self.find_calls.append((query, projection))
        cursor = FakeMongoCursor(
            [doc for doc in self.documents if _matches(doc, query)], projection
        )
        self.cursors.append(cursor)
        return cursor

    def aggregate(self, pipeline, allowDiskUse=False, **kwargs):
        self.aggregate_calls.append(
            {"pipeline": list(pipeline), "allowDiskUse": allowDiskUse, **kwargs}
        )
        documents = list(self.documents)
        for stage in pipeline:
            if "$match" in stage:
                documents = [doc for doc in documents if _matches(doc, stage["$match"])]
            elif "$sort" in stage:
                for key, direction in reversed(list(stage["$sort"].items())):
                    documents.sort(key=lambda doc, k=key: doc.get(k), reverse=direction < 0)
            elif "$group" in stage:
                documents = _group(documents, stage["$group"])
            elif "$replaceRoot" in stage:
                path = stage["$replaceRoot"]["newRoot"].lstrip("$")
                documents = [doc.get(path) for doc in documents]
        return FakeMongoCursor(documents)

    async def find_one(self, query, sort=None):
        """First match, honouring ``sort`` like Motor's ``find_one``.

        Without it a read-order test could not tell ``latest_for_city``'s two
        collection lookups apart.
        """
        self.find_calls.append((query, None))
        cursor = FakeMongoCursor([doc for doc in self.documents if _matches(doc, query)])
        if sort:
            cursor.sort(sort)
        resolved = cursor._resolved()
        return resolved[0] if resolved else None

    async def distinct(self, key):
        seen: list = []
        for doc in self.documents:
            value = doc.get(key)
            if value is not None and value not in seen:
                seen.append(value)
        return seen


class FakeMongoDb:
    """Minimal Motor database double for repository-level tests."""

    def __init__(
        self,
        weather_data: FakeMongoCollection | None = None,
        raw_weather: FakeMongoCollection | None = None,
        weather_features: FakeMongoCollection | None = None,
        model_registry: FakeMongoCollection | None = None,
        weather_predictions: FakeMongoCollection | None = None,
        cities: FakeMongoCollection | None = None,
    ) -> None:
        self._collections = {
            "weather_data": weather_data or FakeMongoCollection(),
            "raw_weather": raw_weather or FakeMongoCollection(),
            "weather_features": weather_features or FakeMongoCollection(),
            #: The station registry. Empty means "not seeded": the repositories
            #: fall back to ``DEFAULT_CITIES`` (the seed list), as production
            #: does on a brand-new database.
            "cities": cities or FakeMongoCollection(),
        }
        if model_registry is not None:
            self._collections["model_registry"] = model_registry
        if weather_predictions is not None:
            self._collections["weather_predictions"] = weather_predictions

    def __getitem__(self, name):
        return self._collections[name]


class FakeWeatherRepository:
    def __init__(
        self,
        points: list[CurrentWeather] | None = None,
        quality: list[CityQuality] | None = None,
    ) -> None:
        self.points = list(points or [])
        self.quality = list(quality or [])
        #: Method names in call order, so tests can prove a cache hit skipped Mongo.
        self.calls: list[str] = []
        #: Last ``step_hours`` a bulk read was asked for, to prove query wiring.
        self.last_step_hours = 1
        #: Last ``(days, now)`` the quality meter was asked for.
        self.last_quality_window: tuple[int, datetime] | None = None

    async def list_cities(self) -> list[str]:
        self.calls.append("list_cities")
        return sorted({point.city for point in self.points})

    async def latest_for_city(self, city: str) -> CurrentWeather | None:
        self.calls.append("latest_for_city")
        matches = [point for point in self.points if point.city == city]
        return max(matches, key=lambda point: point.observed_at) if matches else None

    async def latest_per_city(self) -> list[CurrentWeather]:
        self.calls.append("latest_per_city")
        latest: dict[str, CurrentWeather] = {}
        for point in self.points:
            current = latest.get(point.city)
            if current is None or point.observed_at > current.observed_at:
                latest[point.city] = point
        return [latest[city] for city in sorted(latest)]

    async def find_range(
        self,
        city: str,
        start: datetime,
        end: datetime,
        limit: int = 1000,
        newest_first: bool = True,
    ) -> list[CurrentWeather]:
        self.calls.append("find_range")
        matches = [
            point
            for point in self.points
            if point.city == city and start <= point.observed_at <= end
        ]
        matches.sort(key=lambda point: point.observed_at, reverse=newest_first)
        return matches[:limit]

    async def find_many_in_range(
        self,
        cities: list[str],
        start: datetime,
        end: datetime,
        fields: list[str] | None = None,
        step_hours: int = 1,
    ) -> list[CurrentWeather]:
        self.calls.append("find_many_in_range")
        self.last_step_hours = step_hours
        wanted = set(cities)
        matches = [
            point
            for point in self.points
            if point.city in wanted and start <= point.observed_at <= end
        ]
        matches.sort(key=lambda point: (point.city, point.observed_at))
        return _downsample_by_step(matches, step_hours)

    async def quality_report(self, days: int, now: datetime) -> list[CityQuality]:
        self.calls.append("quality_report")
        self.last_quality_window = (days, now)
        return list(self.quality)


class FakePredictionRepository:
    def __init__(self, predictions: list[Prediction] | None = None) -> None:
        self.predictions = list(predictions or [])
        #: Method names in call order, so tests can prove a cache hit skipped Mongo.
        self.calls: list[str] = []

    async def latest_per_city(self, horizon: int | None = None) -> list[Prediction]:
        self.calls.append("latest_per_city")
        latest: dict[tuple[str, int], Prediction] = {}
        for prediction in self.predictions:
            if horizon is not None and prediction.horizon_hours != horizon:
                continue
            key = (prediction.city, prediction.horizon_hours)
            current = latest.get(key)
            if current is None or prediction.prediction_timestamp > current.prediction_timestamp:
                latest[key] = prediction
        return [latest[key] for key in sorted(latest)]

    async def for_city(
        self, city: str, limit: int = 48, horizon: int | None = None
    ) -> list[Prediction]:
        self.calls.append("for_city")
        matches = [
            p
            for p in self.predictions
            if p.city == city and (horizon is None or p.horizon_hours == horizon)
        ]
        matches.sort(key=lambda p: p.prediction_timestamp, reverse=True)
        return matches[:limit]

    async def find_range(self, city: str, start: datetime, end: datetime) -> list[Prediction]:
        matches = [
            p for p in self.predictions if p.city == city and start <= p.source_timestamp <= end
        ]
        matches.sort(key=lambda p: p.source_timestamp)
        return matches


class FakeModelRepository:
    def __init__(self, models: list[ModelInfo] | None = None) -> None:
        self.models = list(models or [])

    async def list_models(self, limit: int = 100, *, slim: bool = False) -> list[ModelInfo]:
        # Same mapping the repository applies from the document: the drift max
        # is derived once, then the slice block is dropped when the caller asked
        # for the list view.
        models = [
            model.model_copy(update={"drift_psi_max": max_drift_psi(model.diagnostics)})
            for model in self.models[:limit]
        ]
        if not slim:
            return models
        return [model.model_copy(update={"diagnostics": None}) for model in models]


class FakeAemetService:
    """Same surface as ``AemetService`` but never touches the network."""

    def __init__(
        self,
        temps: dict[datetime, float] | None = None,
        error: str | None = None,
        issued_at: datetime | None = None,
        configured: bool = True,
    ) -> None:
        self.temps = dict(temps or {})
        self.error = error
        self.issued_at = issued_at
        self.configured = configured
        self.calls: list[str] = []

    async def forecast(self, city: str) -> AemetForecast:
        self.calls.append(city)
        if self.error is not None or not self.configured:
            return AemetForecast(
                available=False,
                error=self.error or "AEMET_API_KEY is not configured",
            )
        return AemetForecast(available=True, issued_at=self.issued_at, temps=dict(self.temps))

    async def aclose(self) -> None:
        return None


class FakeCityRepository:
    """In-memory station registry with the same surface as ``CityRepository``."""

    def __init__(self, cities: list[City] | None = None) -> None:
        self.cities = list(cities or [])
        #: One entry per registry operation, so a test can assert a rejected
        #: write never reached the repository.
        self.calls: list[str] = []

    def _matching(self, name: str) -> list[City]:
        key = name.strip().casefold()
        return [city for city in self.cities if city.name.strip().casefold() == key]

    async def list(self) -> list[City]:
        self.calls.append("list")
        return sorted(self.cities, key=lambda city: (city.name, city.country))

    async def _find(self, name: str, country: str) -> City | None:
        country_key = country.strip().upper()
        for city in self._matching(name):
            if city.country.strip().upper() == country_key:
                return city
        return None

    async def get(self, name: str, country: str) -> City | None:
        self.calls.append("get")
        return await self._find(name, country)

    async def upsert(self, city: City) -> City:
        self.calls.append("upsert")
        existing = await self._find(city.name, city.country)
        if existing is not None:
            self.cities.remove(existing)
        self.cities.append(city)
        return city

    async def delete(self, name: str, country: str | None = None) -> bool:
        self.calls.append("delete")
        matches = self._matching(name)
        if country is not None:
            country_key = country.strip().upper()
            matches = [city for city in matches if city.country.strip().upper() == country_key]
        elif len(matches) > 1:
            raise AmbiguousCityError(name)
        if not matches:
            return False
        self.cities.remove(matches[0])
        return True


class FakeDatabase:
    """Minimal Motor database stand-in for the readiness probe."""

    def __init__(self, name: str = "weather_db", error: Exception | None = None) -> None:
        self.name = name
        self.error = error
        self.commands: list[dict] = []

    async def command(self, command: str, **kwargs) -> dict:
        self.commands.append({"command": command, **kwargs})
        if self.error is not None:
            raise self.error
        return {"ok": 1}


class FakeGeocodingService:
    """Same surface as ``GeocodingService`` but never touches the network."""

    def __init__(
        self,
        results: list[GeoResult] | None = None,
        error: str | None = None,
    ) -> None:
        self.results = list(results or [])
        self.error = error
        self.queries: list[str] = []

    async def search(self, query: str) -> list[GeoResult]:
        self.queries.append(query)
        if self.error is not None:
            raise GeocodingError(self.error)
        if not query.strip():
            return []
        return list(self.results)

    async def aclose(self) -> None:
        return None
