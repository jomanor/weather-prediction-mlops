"""Unit tests for ``pipeline/features.py`` — the pandas feature stage.

No MongoDB and no Spark: every transform runs on a small hand-built frame, and
the write / prune / index path runs against an in-memory stand-in for a pymongo
collection (a real client is never opened).
"""

from __future__ import annotations

import logging
import math
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from bson import BSON

from pipeline import features, settings

#: A fixed "now" for the retention assertions: after the frame's newest row, so
#: nothing is pruned unless a test says so.
NOW = datetime(2025, 6, 16, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# Fixtures / builders
# ---------------------------------------------------------------------------


def _current(temperature: float, **overrides) -> dict:
    """A complete ``payload.current`` block written by the live ingest script."""
    current = {
        "temperature_2m": temperature,
        "apparent_temperature": temperature - 1.0,
        "relative_humidity_2m": 55.0,
        "surface_pressure": 1013.0,
        "pressure_msl": 1015.0,
        "dew_point_2m": 13.5,
        "wind_speed_10m": 5.2,
        "wind_direction_10m": 270.0,
        "wind_gusts_10m": 8.1,
        "wind_speed_80m": 7.3,
        "wind_direction_80m": 265.0,
        "cloud_cover": 20.0,
        "precipitation": 0.0,
        "rain": 0.0,
        "snowfall": 0.0,
        "visibility": 24140.0,
        "shortwave_radiation": 350.0,
        "cape": 0.0,
        "weather_code": 1.0,
    }
    current.update(overrides)
    return current


def raw_document(
    city: str,
    timestamp: datetime,
    temperature: float = 20.0,
    longitude: float = -3.7038,
    utc_offset_seconds: int | None = 3600,
    **current,
) -> dict:
    """One ``raw_weather`` document in the shape the feature stage reads."""
    return {
        "city": city,
        "timestamp": timestamp,
        "payload": {
            "latitude": 40.4168,
            "longitude": longitude,
            "utc_offset_seconds": utc_offset_seconds,
            "current": _current(temperature, **current),
        },
    }


def raw_documents(
    city: str = "Madrid",
    count: int = 8,
    start: datetime = datetime(2025, 6, 15),
    **document_kwargs,
) -> list[dict]:
    """*count* hourly observations of one city, temperature rising by 1 °C/h."""
    return [
        raw_document(
            city,
            start + timedelta(hours=index),
            temperature=20.0 + index,
            **document_kwargs,
        )
        for index in range(count)
    ]


@pytest.fixture()
def sample_frame() -> pd.DataFrame:
    """Flattened raw frame: two cities, eight hourly observations each."""
    return features.flatten_raw_documents(
        raw_documents("Madrid") + raw_documents("Pasadena", longitude=-118.15)
    )


@pytest.fixture()
def atmospheric_frame(sample_frame: pd.DataFrame) -> pd.DataFrame:
    """The flattened frame plus the derived atmospheric features."""
    return features.add_atmospheric_features(sample_frame)


@pytest.fixture()
def feature_frame(sample_frame: pd.DataFrame) -> pd.DataFrame:
    """The full feature frame the stage would write."""
    frame = features.add_atmospheric_features(sample_frame)
    frame = features.create_time_features(frame)
    frame = features.create_lag_features(frame, [1, 2])
    frame = features.create_rolling_features(frame, [6, 12])
    frame = features.create_precipitation_rolling_sum(frame)
    frame = features.create_rate_of_change_features(frame)
    return features.create_target_variable(frame, [1, 3])


@pytest.fixture()
def gappy_frame() -> pd.DataFrame:
    """Madrid at 00:00/01:00 then 08:00 and 15:00, plus a one-observation city.

    The ~7 h gaps are the production cadence: the 08:00 and 15:00 rows have a
    single observation in their 6 h window.
    """
    base = datetime(2026, 10, 30)
    documents = [
        raw_document(
            "Madrid",
            base + timedelta(hours=hour),
            temperature=temperature,
            relative_humidity_2m=50.0 + hour,
            surface_pressure=1000.0 + hour,
            wind_speed_10m=1.0 + hour,
            shortwave_radiation=float(hour),
        )
        for hour, temperature in [(0, 10.0), (1, 14.0), (8, 22.0), (15, 18.0)]
    ]
    documents.append(raw_document("Lonely", base + timedelta(hours=9), temperature=5.0))
    return features.add_atmospheric_features(features.flatten_raw_documents(documents))


# ---------------------------------------------------------------------------
# Fakes: pymongo collection surfaces, without a server
# ---------------------------------------------------------------------------


def _naive_utc(value: datetime) -> datetime:
    """BSON datetimes carry no zone; normalise the cutoffs the way Mongo does."""
    if value.tzinfo is not None:
        return value.astimezone(timezone.utc).replace(tzinfo=None)
    return value


class FakeCollection:
    """In-memory stand-in for a pymongo ``Collection`` (write/prune/index)."""

    def __init__(self, fail_on=()):
        self.documents: dict[str, dict] = {}
        self.calls: list[str] = []
        self.bulk_writes: list[int] = []
        self.delete_filters: list[dict] = []
        self.indexes: list[list[tuple[str, int]]] = []
        self.fail_on = set(fail_on)

    def bulk_write(self, operations, ordered=False):
        assert ordered is False, "an unordered batch keeps one bad doc from blocking the rest"
        self.calls.append("write")
        self.bulk_writes.append(len(operations))
        for operation in operations:
            # pymongo exposes a replace op's payload only through these two
            # attributes — the same pair MongoDB receives.
            self.documents[operation._filter["_id"]] = operation._doc

    def delete_many(self, query):
        self.calls.append("prune")
        if "prune" in self.fail_on:
            raise RuntimeError("not authorized on weather_features to execute command delete")
        self.delete_filters.append(query)
        cutoff = _naive_utc(query["timestamp"]["$lt"])
        doomed = [key for key, doc in self.documents.items() if doc["timestamp"] < cutoff]
        for key in doomed:
            del self.documents[key]
        return SimpleNamespace(deleted_count=len(doomed))

    def create_index(self, keys):
        self.calls.append("index")
        if "index" in self.fail_on:
            raise RuntimeError(
                "not authorized on weather_features to execute command createIndexes"
            )
        self.indexes.append(keys)
        return "_".join(f"{field}_{direction}" for field, direction in keys)


class FakeRawCollection:
    """Records the ``find`` the extraction issues."""

    def __init__(self, documents):
        self.documents = documents
        self.query = None
        self.projection = None

    def find(self, query, projection):
        self.query = query
        self.projection = projection
        return iter(self.documents)


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------


class TestExtractWeatherData:
    def test_reads_only_the_projected_fields(self):
        collection = FakeRawCollection(raw_documents(count=2))
        frame = features.extract_weather_data(collection)

        assert collection.query == {}
        assert collection.projection == features.RAW_PROJECTION
        # payload.hourly/daily are large arrays this stage never reads.
        assert "payload.hourly" not in collection.projection
        assert "payload.current" in collection.projection
        assert "payload.longitude" in collection.projection
        assert list(frame.columns) == features.FLATTENED_COLUMNS

    def test_flattens_payload_current_into_feature_columns(self, sample_frame):
        row = sample_frame.iloc[0]
        assert row["city"] == "Madrid"
        assert row["timestamp"] == datetime(2025, 6, 15)
        assert row["temperature"] == 20.0
        assert row["humidity"] == 55.0
        assert row["wind_direction"] == 270.0
        assert row["longitude"] == pytest.approx(-3.7038)
        assert row["latitude"] == pytest.approx(40.4168)
        assert sample_frame["temperature"].dtype == np.float64

    def test_missing_payload_fields_become_nan_not_errors(self):
        document = raw_document("Madrid", datetime(2025, 6, 15))
        del document["payload"]["current"]["cape"]
        document["payload"]["longitude"] = None

        frame = features.flatten_raw_documents([document])

        assert math.isnan(frame["cape"].iloc[0])
        assert math.isnan(frame["longitude"].iloc[0])
        assert frame["temperature"].iloc[0] == 20.0

    def test_timestamps_are_naive_utc(self, sample_frame):
        # BSON datetimes are naive UTC; the local-hour offset is applied later,
        # so the stored instant must not be shifted on the way in.
        assert sample_frame["timestamp"].dt.tz is None
        assert str(sample_frame["timestamp"].iloc[0]) == "2025-06-15 00:00:00"


# ---------------------------------------------------------------------------
# Derived atmospheric features
# ---------------------------------------------------------------------------


class TestAtmosphericFeatures:
    def test_specific_humidity_follows_the_bolton_formula(self, sample_frame):
        frame = features.add_atmospheric_features(sample_frame)
        # T=20 °C, RH=55 %, p=1013 hPa:
        #   e_s = 6.112 * exp(17.67*20 / (20 + 243.5)) = 23.3695 hPa
        #   e   = 0.55 * e_s                          = 12.8532 hPa
        #   q   = 0.622 * e / (p - 0.378 * e)          = 0.0079301 kg/kg
        assert frame["specific_humidity"].iloc[0] == pytest.approx(0.00793013, rel=1e-6)
        assert frame["specific_humidity"].notna().all()
        assert (frame["specific_humidity"] > 0).all()

    def test_wind_components_for_a_westerly_wind(self, sample_frame):
        frame = features.add_atmospheric_features(sample_frame)
        row = frame.iloc[0]
        # 270° -> u = -speed * sin(270°) = +speed, v = -speed * cos(270°) = 0
        assert row["wind_u"] == pytest.approx(5.2)
        assert row["wind_v"] == pytest.approx(0.0, abs=1e-6)

    def test_bolton_denominator_non_positive_produces_nan_not_inf(self):
        frame = features.flatten_raw_documents(
            [raw_document("Madrid", datetime(2025, 6, 15), temperature=25.0, surface_pressure=0.0)]
        )
        out = features.add_atmospheric_features(frame)
        assert math.isnan(out["specific_humidity"].iloc[0])

    def test_dew_point_depression_wind_shear_and_optional_elevation(self):
        doc_with = raw_document("Madrid", datetime(2025, 6, 15), temperature=20.0)
        doc_with["payload"]["elevation"] = 667.0
        doc_without = raw_document(
            "Palma", datetime(2025, 6, 15), temperature=22.0, dew_point_2m=None, wind_speed_80m=None
        )
        frame = features.add_atmospheric_features(
            features.flatten_raw_documents([doc_with, doc_without])
        ).set_index("city")

        assert frame.loc["Madrid", "elevation"] == pytest.approx(667.0)
        assert frame.loc["Madrid", "dew_point_depression"] == pytest.approx(6.5)
        assert frame.loc["Madrid", "wind_shear_80m_10m"] == pytest.approx(2.1)
        assert math.isnan(frame.loc["Palma", "elevation"])
        assert math.isnan(frame.loc["Palma", "dew_point_depression"])
        assert math.isnan(frame.loc["Palma", "wind_shear_80m_10m"])


# ---------------------------------------------------------------------------
# Time features — local hour from longitude, never from a response's offset
# ---------------------------------------------------------------------------


class TestTimeFeatures:
    def test_solar_offset_rounds_to_the_nearest_hour(self):
        assert features.solar_offset_seconds(-3.7038) == 0
        assert features.solar_offset_seconds(-118.15) == -8 * 3600
        assert features.solar_offset_seconds(2.1734) == 0
        assert features.solar_offset_seconds(30.0) == 2 * 3600
        # Spark's round() rounds halves away from zero; local hours must match
        # the values the models were trained on.
        assert features.solar_offset_seconds(7.5) == 1 * 3600
        assert features.solar_offset_seconds(-7.5) == -1 * 3600

    def test_local_hour_is_shifted_by_longitude(self, sample_frame):
        frame = features.create_time_features(sample_frame)
        hours = frame.groupby("city")["hour"].first().to_dict()
        # Madrid (-3.70°) is on UTC; Pasadena (-118.15°) is 8 h behind.
        assert hours["Madrid"] == 0.0
        assert hours["Pasadena"] == 16.0

    def test_local_hour_ignores_the_payload_utc_offset(self):
        instant = datetime(2025, 6, 15, 12)
        frame = features.flatten_raw_documents(
            [
                raw_document("Madrid", instant, utc_offset_seconds=3600),
                raw_document("Madrid_DST", instant, utc_offset_seconds=7200),
            ]
        )
        hours = features.create_time_features(frame).set_index("city")["hour"]
        # One definition for live and backfilled rows: the longitude, not the
        # offset a single Open-Meteo response happened to carry (audit 6).
        assert hours["Madrid"] == hours["Madrid_DST"] == 12.0

    def test_calendar_fields_use_days_and_spark_weekdays(self, sample_frame):
        frame = features.create_time_features(sample_frame)
        assert frame["day_of_month"].iloc[0] == 15.0
        assert frame["month"].iloc[0] == 6.0
        assert frame["quarter"].iloc[0] == 2.0
        # 2025-06-15 is a Sunday: Spark's dayofweek is 1=Sunday .. 7=Saturday.
        assert frame["day_of_week"].iloc[0] == 1.0
        monday = features.create_time_features(
            features.flatten_raw_documents([raw_document("Madrid", datetime(2025, 6, 16, 9))])
        )
        assert monday["day_of_week"].iloc[0] == 2.0
        assert monday["hour"].iloc[0] == 9.0

    def test_cyclical_encoding_stays_on_the_unit_circle(self, sample_frame):
        frame = features.create_time_features(sample_frame)
        assert np.allclose(frame["hour_sin"] ** 2 + frame["hour_cos"] ** 2, 1.0)
        assert np.allclose(frame["month_sin"] ** 2 + frame["month_cos"] ** 2, 1.0)
        assert np.allclose(frame["doy_sin"] ** 2 + frame["doy_cos"] ** 2, 1.0)
        assert frame["hour_sin"].between(-1.0, 1.0).all()
        assert frame["doy_sin"].between(-1.0, 1.0).all()
        assert str(frame["hour"].dtype) == "Int64"


# ---------------------------------------------------------------------------
# Lag / rolling / rate-of-change features
# ---------------------------------------------------------------------------


class TestLagFeatures:
    def test_lag_is_one_observation_back_per_city(self, atmospheric_frame):
        frame = features.create_lag_features(atmospheric_frame, [1, 2])
        madrid = frame[frame["city"] == "Madrid"].sort_values("timestamp")

        assert math.isnan(madrid["temperature_lag_1h"].iloc[0])
        assert math.isnan(madrid["temperature_lag_2h"].iloc[1])
        assert madrid["temperature_lag_1h"].iloc[1:].tolist() == [
            20.0,
            21.0,
            22.0,
            23.0,
            24.0,
            25.0,
            26.0,
        ]
        assert madrid["temperature_lag_2h"].iloc[2:].tolist() == [
            20.0,
            21.0,
            22.0,
            23.0,
            24.0,
            25.0,
        ]
        # The first row of the second city is not a lag of the first city's last.
        assert math.isnan(frame[frame["city"] == "Pasadena"]["temperature_lag_1h"].iloc[0])

    def test_lag_features_do_not_depend_on_input_row_order(self, atmospheric_frame):
        shuffled = atmospheric_frame.sample(frac=1.0, random_state=0)
        direct = features.create_lag_features(atmospheric_frame, [1])
        reordered = features.create_lag_features(shuffled, [1])
        merged = direct.merge(reordered, on=["city", "timestamp"], suffixes=("", "_shuffled"))

        pd.testing.assert_series_equal(
            merged["temperature_lag_1h"],
            merged["temperature_lag_1h_shuffled"],
            check_names=False,
        )

    def test_time_indexed_lags_ignore_subhourly_row_offsets_and_respect_gaps(self):
        base = datetime(2026, 6, 1, 10, 0)
        # Interleaved :00 backfill + :15/:30/:45 live rows, plus a 4h gap.
        docs = [
            raw_document("Madrid", base, temperature=10.0),
            raw_document("Madrid", base + timedelta(minutes=15), temperature=10.2),
            raw_document("Madrid", base + timedelta(minutes=30), temperature=10.5),
            raw_document("Madrid", base + timedelta(hours=1), temperature=12.0),
            raw_document("Madrid", base + timedelta(hours=1, minutes=15), temperature=12.4),
            raw_document("Madrid", base + timedelta(hours=5), temperature=20.0),
        ]
        frame = features.add_atmospheric_features(features.flatten_raw_documents(docs))
        lagged = features.create_lag_features(frame, [1]).set_index("timestamp")

        # 11:00 -> 10:00 (10.0), NOT 10:30 (row-1)!
        assert lagged.loc[base + timedelta(hours=1), "temperature_lag_1h"] == pytest.approx(10.0)
        # 11:15 -> 10:15 (10.2), exact 1h back!
        assert lagged.loc[
            base + timedelta(hours=1, minutes=15), "temperature_lag_1h"
        ] == pytest.approx(10.2)
        # 15:00 -> 14:00 is missing (gap > 15m tolerance) -> NaN, never 11:15!
        assert math.isnan(lagged.loc[base + timedelta(hours=5), "temperature_lag_1h"])


class TestRollingFeatures:
    def test_window_is_inclusive_and_time_based(self, atmospheric_frame):
        frame = features.create_rolling_features(atmospheric_frame, [6])
        madrid = frame[frame["city"] == "Madrid"].sort_values("timestamp")

        # temperatures 20..27; [t-6h, t] at 06:00 holds 20..26, at 07:00 holds 21..27.
        assert madrid["temperature_mean_6h"].iloc[0] == 20.0
        assert madrid["temperature_mean_6h"].iloc[6] == 23.0
        assert madrid["temperature_mean_6h"].iloc[7] == 24.0
        assert madrid["temperature_min_6h"].iloc[7] == 21.0
        assert madrid["temperature_max_6h"].iloc[7] == 27.0

    def test_precipitation_sum_covers_the_last_six_hours(self):
        base = datetime(2026, 10, 30)
        frame = features.flatten_raw_documents(
            [
                raw_document(
                    "Edge",
                    base + timedelta(hours=hour),
                    temperature=float(hour),
                    precipitation=float(hour),
                    rain=float(hour),
                )
                for hour in range(9)
            ]
        )
        frame = features.create_precipitation_rolling_sum(frame).set_index("timestamp")

        # [06:00-6h, 06:00] = 0+1+...+6; the boundary observation counts.
        assert frame.loc[datetime(2026, 10, 30, 6), "precip_sum_6h"] == 21.0
        assert frame.loc[datetime(2026, 10, 30, 7), "precip_sum_6h"] == 28.0

    STD_6H_COLUMNS = [
        "temperature_std_6h",
        "humidity_std_6h",
        "pressure_std_6h",
        "specific_humidity_std_6h",
        "shortwave_radiation_std_6h",
        "wind_speed_std_6h",
    ]

    def test_all_six_std_6h_columns_are_zero_for_a_single_observation(self, gappy_frame):
        frame = features.create_rolling_features(gappy_frame, [6])
        for column in self.STD_6H_COLUMNS:
            assert frame[column].notna().all(), column

        single = frame[(frame["city"] == "Madrid") & frame["timestamp"].dt.hour.isin([0, 8, 15])]
        for column in self.STD_6H_COLUMNS:
            assert (single[column] == 0.0).all(), column

    def test_computed_std_is_left_intact(self, gappy_frame):
        frame = features.create_rolling_features(gappy_frame, [6])
        row = frame[(frame["city"] == "Madrid") & (frame["timestamp"].dt.hour == 1)].iloc[0]

        # Two observations (10.0 and 14.0) => sample stddev, not the 0.0 fallback.
        assert row["temperature_std_6h"] == pytest.approx(2.8284271247461903)
        for column in self.STD_6H_COLUMNS[1:]:
            assert row[column] > 0.0, column

    def test_only_the_six_hour_window_is_zero_filled(self, gappy_frame):
        frame = features.create_rolling_features(gappy_frame, [6, 12])
        lonely = frame[frame["city"] == "Lonely"].iloc[0]

        assert features.ZERO_FILLED_STD_WINDOW_HOURS == (6,)
        assert lonely["temperature_std_6h"] == 0.0
        # The contract freezes the 6 h features only.
        assert math.isnan(lonely["temperature_std_12h"])

    def test_zero_fill_does_not_leak_into_mean_min_max(self, gappy_frame):
        frame = features.create_rolling_features(gappy_frame, [6])
        lonely = frame[frame["city"] == "Lonely"].iloc[0]

        # The other aggregates of a one-observation window stay that observation.
        assert lonely["temperature_mean_6h"] == 5.0
        assert lonely["temperature_min_6h"] == 5.0
        assert lonely["temperature_max_6h"] == 5.0

    def test_rolling_over_time_tolerates_nat_timestamps_without_length_mismatch(self):
        base = datetime(2026, 6, 1)
        frame = features.add_atmospheric_features(
            features.flatten_raw_documents(
                [
                    raw_document("Madrid", base, temperature=10.0),
                    raw_document("Madrid", base + timedelta(hours=1), temperature=14.0),
                    raw_document("Madrid", base + timedelta(hours=2), temperature=18.0),
                ]
            )
        )
        frame.loc[1, "timestamp"] = pd.NaT

        rolled = features._rolling_over_time(frame, "temperature", 6, "mean")

        assert rolled.iloc[0] == pytest.approx(10.0)
        assert math.isnan(rolled.iloc[1])
        assert rolled.iloc[2] == pytest.approx(14.0)


class TestRateOfChangeFeatures:
    def test_one_observation_change_per_city(self, atmospheric_frame):
        frame = features.create_rate_of_change_features(atmospheric_frame)
        madrid = frame[frame["city"] == "Madrid"].sort_values("timestamp")

        assert math.isnan(madrid["temp_change_1h"].iloc[0])
        assert madrid["temp_change_1h"].iloc[1:].tolist() == [1.0] * 7
        assert madrid["pressure_change_1h"].iloc[1:].tolist() == [0.0] * 7

    def test_three_and_six_hour_barometric_and_thermal_tendencies(self):
        base = datetime(2026, 6, 1)
        docs = [
            raw_document(
                "Madrid",
                base + timedelta(hours=h),
                temperature=10.0 + 2.0 * h,
                surface_pressure=1020.0 - 0.5 * h,
            )
            for h in range(8)
        ]
        frame = features.create_rate_of_change_features(
            features.add_atmospheric_features(features.flatten_raw_documents(docs))
        ).sort_values("timestamp")

        assert math.isnan(frame["pressure_change_3h"].iloc[2])
        assert frame["pressure_change_3h"].iloc[3] == pytest.approx(-1.5)
        assert frame["pressure_change_6h"].iloc[6] == pytest.approx(-3.0)
        assert frame["temp_change_3h"].iloc[3] == pytest.approx(6.0)
        assert frame["temp_change_6h"].iloc[6] == pytest.approx(12.0)


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------


class TestTargetVariables:
    def test_temperature_target_is_the_future_observation(self, sample_frame):
        frame = features.create_target_variable(sample_frame, [1])
        madrid = frame[frame["city"] == "Madrid"].sort_values("timestamp")

        assert madrid["target_temp_1h"].iloc[:-1].tolist() == [
            21.0,
            22.0,
            23.0,
            24.0,
            25.0,
            26.0,
            27.0,
        ]
        assert math.isnan(madrid["target_temp_1h"].iloc[-1])
        # Leads never cross city boundaries.
        assert math.isnan(frame[frame["city"] == "Pasadena"]["target_temp_1h"].iloc[-1])

    def test_rain_target_preserves_nan_when_lead_or_future_rain_is_missing(self):
        base = datetime(2026, 10, 30)
        frame = features.flatten_raw_documents(
            [
                raw_document("Madrid", base, temperature=20.0, rain=0.0),
                raw_document("Madrid", base + timedelta(hours=1), temperature=20.0, rain=0.4),
                raw_document("Madrid", base + timedelta(hours=2), temperature=20.0, rain=0.0),
                raw_document("Madrid", base + timedelta(hours=3), temperature=20.0, rain=None),
            ]
        )
        frame = features.create_target_variable(frame, [1, 2])

        t1 = frame["target_will_rain_1h"].tolist()
        assert t1[0] == 1.0
        assert t1[1] == 0.0
        # Future row exists at +1h (hour 3) but its rain is None -> MUST stay NaN, never 0!
        assert math.isnan(t1[2])
        # No future row at +1h (hour 4) -> MUST stay NaN!
        assert math.isnan(t1[3])

        t2 = frame["target_will_rain_2h"].tolist()
        assert t2[0] == 0.0
        assert math.isnan(t2[1])
        assert math.isnan(t2[2])
        assert math.isnan(t2[3])

    def test_time_indexed_targets_resist_subhourly_live_interleaving(self):
        base = datetime(2026, 6, 1, 10, 0)
        docs = [
            raw_document("Madrid", base, temperature=15.0, rain=0.0),
            raw_document("Madrid", base + timedelta(minutes=15), temperature=15.5, rain=0.0),
            raw_document("Madrid", base + timedelta(minutes=30), temperature=16.0, rain=0.0),
            raw_document("Madrid", base + timedelta(hours=1), temperature=19.0, rain=1.2),
        ]
        frame = features.create_target_variable(features.flatten_raw_documents(docs), [1])
        by_ts = frame.set_index("timestamp")

        # 10:00 + 1h == 11:00 (19.0, rain=1.0), NOT 10:15 (15.5, rain=0.0)!
        assert by_ts.loc[base, "target_temp_1h"] == pytest.approx(19.0)
        assert by_ts.loc[base, "target_will_rain_1h"] == pytest.approx(1.0)
        # 10:15 + 1h == 11:15 -> nearest within 15m is 11:00 (15m offset) -> 19.0
        assert by_ts.loc[base + timedelta(minutes=15), "target_temp_1h"] == pytest.approx(19.0)
        # 10:30 + 1h == 11:30 -> 30m from 11:00 (> 15m tolerance) -> NaN
        assert math.isnan(by_ts.loc[base + timedelta(minutes=30), "target_temp_1h"])

    def test_every_horizon_is_written_in_one_pass(self, sample_frame):
        frame = features.create_target_variable(sample_frame, [1, 3, 6])
        for horizon in (1, 3, 6):
            assert f"target_temp_{horizon}h" in frame.columns
            assert f"target_will_rain_{horizon}h" in frame.columns

        madrid = frame[frame["city"] == "Madrid"].sort_values("timestamp")
        assert madrid["target_temp_3h"].iloc[0] == 23.0
        assert madrid["target_temp_6h"].iloc[0] == 26.0


# ---------------------------------------------------------------------------
# The deterministic ``_id``
# ---------------------------------------------------------------------------


class TestFeatureDocId:
    def test_id_is_city_underscore_epoch_seconds(self):
        assert features.feature_doc_id("Madrid", 1_750_000_000) == "Madrid_1750000000"
        assert features.feature_doc_id("A Coruña", 1_750_003_600) == "A Coruña_1750003600"

    def test_id_truncates_sub_second_timestamps(self):
        assert features.feature_doc_id("Madrid", 1_750_000_000.987) == "Madrid_1750000000"

    def test_id_is_stable_and_distinct(self):
        assert features.feature_doc_id("Madrid", 1_750_000_000) == features.feature_doc_id(
            "Madrid", 1_750_000_000
        )
        assert features.feature_doc_id("Madrid", 1_750_000_000) != features.feature_doc_id(
            "Madrid", 1_750_000_001
        )
        assert features.feature_doc_id("Madrid", 1_750_000_000) != features.feature_doc_id(
            "Valencia", 1_750_000_000
        )

    def test_add_feature_id_uses_the_same_composition(self, sample_frame):
        frame = features.add_feature_id(sample_frame)

        for city, timestamp, doc_id in frame[["city", "timestamp", "_id"]].itertuples(
            index=False, name=None
        ):
            epoch = int((timestamp - datetime(1970, 1, 1)).total_seconds())
            assert doc_id == features.feature_doc_id(city, epoch)
        assert frame["_id"].is_unique


# ---------------------------------------------------------------------------
# Retention prune
# ---------------------------------------------------------------------------


class TestPrune:
    def test_default_retention_matches_raw_weather_ttl(self):
        assert settings.RETENTION_DAYS == 180

    def test_cutoff_is_now_minus_retention(self):
        now = datetime(2026, 9, 28, 12, 0, tzinfo=timezone.utc)
        assert features.prune_cutoff(now) == now - timedelta(days=180)
        assert features.prune_cutoff(now, retention_days=30) == now - timedelta(days=30)

    def test_prune_filter_is_a_single_bounded_range_predicate(self):
        cutoff = datetime(2026, 3, 1, tzinfo=timezone.utc)
        assert features.prune_filter(cutoff) == {"timestamp": {"$lt": cutoff}}

    def test_prune_removes_only_rows_older_than_the_cutoff(self):
        collection = FakeCollection()
        collection.documents = {
            "old": {"_id": "old", "timestamp": datetime(2024, 1, 1)},
            "fresh": {"_id": "fresh", "timestamp": datetime(2025, 1, 1)},
        }
        deleted = features.prune_old_features(
            collection,
            retention_days=180,
            now=datetime(2025, 6, 1, tzinfo=timezone.utc),
        )

        assert deleted == 1
        assert list(collection.documents) == ["fresh"]
        # One delete, one predicate: nothing city-scoped, no sort.
        assert collection.delete_filters == [
            {"timestamp": {"$lt": datetime(2024, 12, 3, tzinfo=timezone.utc)}}
        ]


# ---------------------------------------------------------------------------
# Write plan / save path
# ---------------------------------------------------------------------------


class TestWritePlan:
    def test_write_plan_replaces_each_id_with_upsert(self):
        operations = features.feature_write_operations(
            [{"_id": "Madrid_1750000000", "temperature": 20.0}]
        )

        assert len(operations) == 1
        operation = operations[0]
        assert operation._filter == {"_id": "Madrid_1750000000"}
        assert operation._doc == {"_id": "Madrid_1750000000", "temperature": 20.0}
        assert operation._upsert is True

    def test_write_batches_bound_the_request_size(self):
        collection = FakeCollection()
        documents = [{"_id": f"Madrid_{index}", "timestamp": NOW} for index in range(5)]

        written = features.write_features(collection, documents, batch_size=2)

        assert written == 5
        assert collection.bulk_writes == [2, 2, 1]
        assert set(collection.documents) == {document["_id"] for document in documents}


class TestSaveFeatures:
    def test_documents_are_bson_encodable_without_nan(self, feature_frame):
        collection = FakeCollection()
        features.save_features_to_mongodb(feature_frame, collection, now=NOW)

        for document in collection.documents.values():
            encoded = BSON.encode(document)  # raises on numpy scalars and on anything exotic
            # Compact 26-field base schema: ~481-493 B vs 4,440 B wide docs (-89%).
            assert len(encoded) <= 560
            assert not any(
                isinstance(value, float) and math.isnan(value) for value in document.values()
            )
            assert not any(key.startswith("target_") for key in document)
            assert not any("_lag_" in key or "_mean_" in key for key in document)

        newest = max(collection.documents.values(), key=lambda document: document["timestamp"])
        assert isinstance(newest["hour"], int) and not isinstance(newest["hour"], bool)
        assert isinstance(newest["humidity"], int) and not isinstance(newest["humidity"], bool)
        assert isinstance(newest["weather_code"], int) and not isinstance(
            newest["weather_code"], bool
        )
        # Backend analytics/quality & drift required base fields are always present.
        for required in (
            "_id",
            "city",
            "timestamp",
            "hour",
            "temperature",
            "humidity",
            "pressure_msl",
            "wind_speed",
            "wind_direction",
            "rain",
            "precipitation",
            "cloud_cover",
            "feels_like",
            "weather_code",
            "wind_gusts",
            "latitude",
            "longitude",
        ):
            assert required in newest

        # Explicit compact=False still emits every column for legacy callers.
        wide_docs = features.feature_documents(
            features.add_feature_id(feature_frame.copy()), compact=False
        )
        wide_newest = max(wide_docs, key=lambda document: document["timestamp"])
        assert wide_newest["target_temp_1h"] is None
        assert wide_newest["target_will_rain_1h"] is None

    def test_mongo_values_converts_inf_and_nan_to_none(self):
        series = pd.Series([1.0, float("nan"), float("inf"), float("-inf")], dtype="float64")
        assert features._mongo_values(series) == [1.0, None, None, None]

        int_series = pd.Series([0, 23, pd.NA], dtype="Int64")
        vals = features._mongo_values(int_series)
        assert vals == [0, 23, None]
        assert isinstance(vals[0], int)

    def test_extract_weather_data_dedupes_and_drops_null_keys_before_transforms(self):
        ts = datetime(2025, 6, 15, 10, 0)
        collection = FakeRawCollection(
            [
                raw_document("Madrid", ts, temperature=20.0),
                raw_document("Madrid", ts, temperature=21.0),
                {"city": None, "timestamp": ts, "payload": {"current": _current(15.0)}},
                {"city": "Madrid", "timestamp": None, "payload": {"current": _current(15.0)}},
            ]
        )
        frame = features.extract_weather_data(collection)
        assert len(frame) == 1
        assert frame["temperature"].iloc[0] == pytest.approx(21.0)

    def test_the_newest_observation_row_survives_the_dropna_subset(self, feature_frame):
        collection = FakeCollection()
        features.save_features_to_mongodb(feature_frame, collection, now=NOW)

        written = {
            (document["city"], document["timestamp"]) for document in collection.documents.values()
        }
        expected = set(zip(feature_frame["city"], feature_frame["timestamp"]))
        assert written == expected
        assert len(feature_frame) == 16

    def test_rows_without_observation_inputs_are_dropped(self):
        frame = features.flatten_raw_documents(raw_documents(count=2))
        frame.loc[frame.index[-1], "temperature"] = np.nan
        collection = FakeCollection()

        features.save_features_to_mongodb(frame, collection, now=NOW)

        assert len(collection.documents) == 1

    def test_dropna_subset_is_observation_inputs_only(self):
        assert features.OBSERVATION_INPUT_COLUMNS == [
            "temperature",
            "humidity",
            "pressure",
            "wind_speed",
        ]
        assert not any(
            column.startswith("target_") for column in features.OBSERVATION_INPUT_COLUMNS
        )

    def test_rerunning_the_rebuild_replaces_the_same_documents(self, feature_frame):
        collection = FakeCollection()
        features.save_features_to_mongodb(feature_frame, collection, now=NOW)
        first = dict(collection.documents)

        features.save_features_to_mongodb(feature_frame, collection, now=NOW)

        assert collection.documents == first
        assert len(collection.documents) == 16

    def test_write_then_prune_then_reindex(self, feature_frame):
        collection = FakeCollection()
        features.save_features_to_mongodb(feature_frame, collection, now=NOW)

        assert collection.calls == ["write", "prune", "index"]

    def test_index_is_the_city_prefixed_sort_index(self, feature_frame):
        collection = FakeCollection()
        features.save_features_to_mongodb(feature_frame, collection, now=NOW)

        assert collection.indexes == [[("city", 1), ("timestamp", -1)]]
        # Hard rule: sorts are city-prefixed; a global {timestamp:-1} index is
        # never created (the prune is a range delete with no sort).
        assert features.FEATURES_SORT_INDEX[0][0] == "city"

    def test_index_failure_is_logged_not_raised(self, feature_frame, caplog):
        collection = FakeCollection(fail_on={"index"})

        with caplog.at_level(logging.WARNING, logger=features.logger.name):
            result = features.save_features_to_mongodb(feature_frame, collection, now=NOW)

        # The write stands: a backend restart repairs the index, so a failed
        # repair must not fail the rebuild.
        assert len(result) == 16
        assert len(collection.documents) == 16
        warnings = [
            record.getMessage() for record in caplog.records if record.levelno == logging.WARNING
        ]
        assert len(warnings) == 1
        assert "COLLSCAN" in warnings[0]
        assert settings.FEATURES_COLLECTION in warnings[0]

    def test_prune_failure_is_logged_not_raised(self, feature_frame, caplog):
        collection = FakeCollection(fail_on={"prune"})

        with caplog.at_level(logging.WARNING, logger=features.logger.name):
            features.save_features_to_mongodb(feature_frame, collection, now=NOW)

        assert len(collection.documents) == 16
        warnings = [
            record.getMessage() for record in caplog.records if record.levelno == logging.WARNING
        ]
        assert len(warnings) == 1
        assert "Could not prune" in warnings[0]
        # The index repair still runs after the failed prune.
        assert collection.indexes == [[("city", 1), ("timestamp", -1)]]


# ---------------------------------------------------------------------------
# Incremental rebuild window
# ---------------------------------------------------------------------------


def _matches(document: dict, query: dict) -> bool:
    """Just enough of the Mongo query language for the window's two queries."""
    for field, condition in query.items():
        value = document.get(field)
        if isinstance(condition, dict):
            if "$gt" in condition and not (value is not None and value > condition["$gt"]):
                return False
            if "$lt" in condition and not (value is not None and value < condition["$lt"]):
                return False
            if "$gte" in condition and not (value is not None and value >= condition["$gte"]):
                return False
        elif value != condition:
            return False
    return True


class FakeTimeline:
    """Read-only collection exposing only ``find_one`` with a city-prefixed sort."""

    def __init__(self, documents):
        self.documents = documents
        self.queries: list[dict] = []

    def find_one(self, query, projection=None, sort=None):
        self.queries.append(query)
        matched = [document for document in self.documents if _matches(document, query)]
        if sort:
            field, direction = sort[0]
            matched.sort(key=lambda document: document[field], reverse=direction < 0)
        return matched[0] if matched else None


def _timestamp(day: int, hour: int = 0) -> datetime:
    return datetime(2026, 1, day, hour)


def test_rewrite_window_covers_the_pipeline_backfill_horizon():
    """``ml-pipeline.yml`` runs ``backfill --days 2`` before the rebuild.

    Those rows are written *now* with timestamps up to 48 h old; a rewrite
    window shorter than that trips the late-write guard and every scheduled run
    silently becomes a full rebuild (measured in CI: 7m22s, 65 748 rows written).
    """
    assert features.INCREMENTAL_REWRITE_HOURS >= 48


class TestRebuildWindow:
    def test_full_rebuild_when_a_city_has_no_stored_features(self):
        raw = FakeTimeline([{"city": "Madrid", "timestamp": _timestamp(10)}])
        empty = FakeTimeline([])

        assert features.rebuild_window(raw, empty, ["Madrid"], now=_timestamp(10, 1)) is None

    def test_full_rebuild_when_the_previous_rebuild_is_too_old(self):
        raw = FakeTimeline([{"city": "Madrid", "timestamp": _timestamp(10)}])
        stored = FakeTimeline([{"city": "Madrid", "timestamp": _timestamp(5)}])

        window = features.rebuild_window(raw, stored, ["Madrid"], now=_timestamp(10, 1))

        assert window is None

    def test_window_starts_rewrite_slack_before_the_older_newest_row(self):
        raw = FakeTimeline([{"city": "Madrid", "timestamp": _timestamp(10, 6)}])
        stored = FakeTimeline([{"city": "Madrid", "timestamp": _timestamp(10, 3)}])

        window = features.rebuild_window(raw, stored, ["Madrid"], now=_timestamp(10, 7))

        assert window == {
            "Madrid": _timestamp(10, 3) - timedelta(hours=features.INCREMENTAL_REWRITE_HOURS)
        }

    def test_late_raw_write_before_the_window_forces_a_full_rebuild(self):
        raw = FakeTimeline(
            [
                {"city": "Madrid", "timestamp": _timestamp(10, 6), "fetched_at": _timestamp(10, 6)},
                {"city": "Madrid", "timestamp": _timestamp(1), "fetched_at": _timestamp(10, 5)},
            ]
        )
        stored = FakeTimeline([{"city": "Madrid", "timestamp": _timestamp(10, 3)}])

        window = features.rebuild_window(raw, stored, ["Madrid"], now=_timestamp(10, 7))

        assert window is None

    def test_an_old_raw_row_that_is_not_recently_written_does_not_escalate(self):
        raw = FakeTimeline(
            [
                {"city": "Madrid", "timestamp": _timestamp(10, 6), "fetched_at": _timestamp(10, 6)},
                {"city": "Madrid", "timestamp": _timestamp(1), "fetched_at": _timestamp(1)},
            ]
        )
        stored = FakeTimeline([{"city": "Madrid", "timestamp": _timestamp(10, 3)}])

        window = features.rebuild_window(raw, stored, ["Madrid"], now=_timestamp(10, 7))

        assert window is not None

    def test_city_without_raw_rows_is_skipped_not_fatal(self):
        raw = FakeTimeline([{"city": "Madrid", "timestamp": _timestamp(10, 6)}])
        stored = FakeTimeline([{"city": "Madrid", "timestamp": _timestamp(10, 3)}])

        window = features.rebuild_window(raw, stored, ["Madrid", "Empty"], now=_timestamp(10, 7))

        assert window is not None and "Empty" not in window

    def test_no_window_at_all_means_full_rebuild(self):
        raw = FakeTimeline([])
        stored = FakeTimeline([])

        assert features.rebuild_window(raw, stored, [], now=_timestamp(10, 7)) is None


class TestIncrementalWrite:
    def test_only_rows_at_or_after_the_city_window_are_written(self, sample_frame):
        collection = FakeCollection()
        start = datetime(2025, 6, 15, 1, 0)
        since = {"Madrid": start}

        written = features.save_features_to_mongodb(
            sample_frame, collection, now=NOW, since_by_city=since
        )

        assert 0 < len(written) < len(sample_frame)  # the older rows are kept as stored
        assert all(document["city"] == "Madrid" for document in collection.documents.values())
        assert all(document["timestamp"] >= start for document in collection.documents.values())
        assert len(collection.documents) == len(written)

    def test_a_city_missing_from_the_window_is_not_written(self, sample_frame):
        collection = FakeCollection()

        features.save_features_to_mongodb(
            sample_frame, collection, now=NOW, since_by_city={"Other": datetime(2020, 1, 1)}
        )

        assert collection.documents == {}

    def test_full_write_still_writes_every_row(self, sample_frame):
        collection = FakeCollection()

        written = features.save_features_to_mongodb(sample_frame, collection, now=NOW)

        assert len(collection.documents) == len(written) == len(sample_frame)


class TestCli:
    def test_full_flag_and_env_override(self, monkeypatch):
        assert features.parse_args([]).full is False
        assert features.parse_args(["--full"]).full is True
        monkeypatch.setenv("FEATURES_FULL", "1")
        assert features.parse_args([]).full is True

    def test_extract_query_is_bounded_when_since_is_given(self):
        collection = FakeRawCollection(raw_documents(count=2))
        since = datetime(2025, 6, 15)

        features.extract_weather_data(collection, since=since)

        assert collection.query == {"timestamp": {"$gte": since}}


# ---------------------------------------------------------------------------
# Phase 2D: SOTA thermodynamic, solar, synoptic & upwind advection features
# ---------------------------------------------------------------------------


class TestThermodynamicAndSolarFeatures:
    def test_vpd_and_theta_e_match_physical_formulas(self, sample_frame):
        frame = features.add_atmospheric_features(sample_frame)
        # T=20 C, RH=55%, P=1013 hPa: e_s=23.3695 hPa, e=12.8532 hPa -> VPD=10.5163 hPa
        assert frame["vpd"].iloc[0] == pytest.approx(10.5163, rel=1e-3)
        assert (frame["vpd"] >= 0.0).all()
        # theta_e ~ 312.5 K for warm moist sea-level air
        assert 308.0 < frame["theta_e"].iloc[0] < 318.0

        # Saturated air (RH=100%) has zero VPD; invalid pressure produces NaN theta_e.
        edge = features.flatten_raw_documents(
            [
                raw_document(
                    "Madrid",
                    datetime(2025, 6, 15),
                    temperature=15.0,
                    relative_humidity_2m=100.0,
                    surface_pressure=0.0,
                    pressure_msl=None,
                )
            ]
        )
        edge_out = features.add_atmospheric_features(edge)
        assert edge_out["vpd"].iloc[0] == pytest.approx(0.0, abs=1e-6)
        assert math.isnan(edge_out["theta_e"].iloc[0])

    def test_solar_elevation_current_future_and_cloud_coupling(self):
        # Summer solstice in Madrid: 06:00 UTC morning, 12:00 UTC solar noon, 00:00 UTC night
        docs = [
            raw_document("Madrid", datetime(2026, 6, 21, 0, 0), cloud_cover=0.0),
            raw_document("Madrid", datetime(2026, 6, 21, 6, 0), cloud_cover=0.0),
            raw_document("Madrid", datetime(2026, 6, 21, 12, 0), cloud_cover=0.0),
            raw_document("Madrid_Cloudy", datetime(2026, 6, 21, 12, 0), cloud_cover=100.0),
            raw_document("Madrid_CloudyNight", datetime(2026, 6, 21, 0, 0), cloud_cover=100.0),
        ]
        frame = features.add_solar_features(
            features.flatten_raw_documents(docs), horizons=[1, 6, 12]
        )
        # Midnight is below horizon; noon summer solstice in Madrid (40.4N) is ~73 deg.
        assert frame["solar_elev"].iloc[0] < -15.0
        assert 70.0 < frame["solar_elev"].iloc[2] < 76.0
        # Deterministic zero-leakage identity: solar_elev_plus_6h at 06:00 == solar_elev at 12:00.
        assert frame["solar_elev_plus_6h"].iloc[1] == pytest.approx(
            frame["solar_elev"].iloc[2], abs=1e-6
        )
        assert frame["solar_elev_delta_6h"].iloc[1] == pytest.approx(
            frame["solar_elev"].iloc[2] - frame["solar_elev"].iloc[1], abs=1e-6
        )
        # Kasten-Czeplak cloud-radiative coupling: clear noon > overcast noon > night == 0.
        assert frame["clear_sky_proxy"].iloc[2] > frame["clear_sky_proxy"].iloc[3] > 0.0
        assert frame["clear_sky_proxy"].iloc[0] == pytest.approx(0.0)
        # Nighttime radiative cooling proxy: clear night == 1.0, overcast night == 0.0, noon == 0.0.
        assert frame["nighttime_cooling_proxy"].iloc[0] == pytest.approx(1.0)
        assert frame["nighttime_cooling_proxy"].iloc[4] == pytest.approx(0.0)
        assert frame["nighttime_cooling_proxy"].iloc[2] == pytest.approx(0.0)


class TestSpatialAndUpwindFeatures:
    def _station_doc(
        self,
        city: str,
        ts: datetime,
        lat: float,
        lon: float,
        *,
        temp: float = 20.0,
        pmsl: float = 1015.0,
        wind_speed: float = 6.0,
        wind_dir: float = 270.0,
        rain: float = 0.0,
    ) -> dict:
        doc = raw_document(
            city,
            ts,
            temperature=temp,
            longitude=lon,
            pressure_msl=pmsl,
            wind_speed_10m=wind_speed,
            wind_direction_10m=wind_dir,
            rain=rain,
            precipitation=rain,
        )
        doc["payload"]["latitude"] = lat
        return doc

    def test_synoptic_anomalies_and_exact_planar_pressure_gradient(self):
        ts = datetime(2026, 5, 1, 12, 0)
        # Construct exact planar field P(x, y) = 1015 + 10 * x_Mm - 5 * y_Mm over 4 Iberian cities.
        stations = [
            ("Madrid", 40.42, -3.70),
            ("Valencia", 39.47, -0.38),
            ("Sevilla", 37.39, -5.98),
            ("Bilbao", 43.26, -2.93),
        ]
        lat0 = sum(s[1] for s in stations) / len(stations)
        lon0 = sum(s[2] for s in stations) / len(stations)
        cos_lat0 = math.cos(math.radians(lat0))
        docs = []
        for idx, (city, lat, lon) in enumerate(stations):
            x_mm = (lon - lon0) * 111.32 * cos_lat0 / 1000.0
            y_mm = (lat - lat0) * 111.32 / 1000.0
            pmsl = 1015.0 + 10.0 * x_mm - 5.0 * y_mm
            docs.append(self._station_doc(city, ts, lat, lon, temp=18.0 + idx * 2.0, pmsl=pmsl))

        frame = features.add_spatial_features(
            features.add_atmospheric_features(features.flatten_raw_documents(docs))
        )
        assert frame["pressure_anom"].sum() == pytest.approx(0.0, abs=1e-4)
        assert frame["temp_anom"].sum() == pytest.approx(0.0, abs=1e-4)
        assert frame["dp_dx"].iloc[0] == pytest.approx(10.0, abs=1e-2)
        assert frame["dp_dy"].iloc[0] == pytest.approx(-5.0, abs=1e-2)

    def test_upwind_advection_alignment_calm_guard_and_canarias_island_isolation(self):
        base = datetime(2026, 5, 1, 10, 0)
        docs = []
        for h in range(4):
            ts = base + timedelta(hours=h)
            # West neighbour (Salamanca, ~175 km WNW of Madrid) is +5 C warmer and raining 3 mm.
            docs.append(
                self._station_doc(
                    "Salamanca", ts, 40.97, -5.66, temp=25.0, pmsl=1008.0, rain=3.0, wind_dir=270.0
                )
            )
            # Madrid with westerly wind (270 deg = air arriving FROM West -> Salamanca is upwind!)
            docs.append(
                self._station_doc(
                    "Madrid", ts, 40.42, -3.70, temp=20.0, pmsl=1015.0, rain=0.0, wind_dir=270.0
                )
            )
            # Calm station near Madrid (< 0.5 m/s) -> upwind features must be NaN.
            docs.append(
                self._station_doc(
                    "Toledo",
                    ts,
                    39.86,
                    -4.03,
                    temp=21.0,
                    pmsl=1014.0,
                    wind_speed=0.2,
                    wind_dir=270.0,
                )
            )
            # Isolated Canary island (> 1,300 km from Iberia, no Canary neighbour here) -> NaN!
            docs.append(
                self._station_doc(
                    "Las Palmas de Gran Canaria",
                    ts,
                    28.1235,
                    -15.4363,
                    temp=23.0,
                    pmsl=1018.0,
                    wind_speed=8.0,
                    wind_dir=45.0,
                )
            )

        frame = features.add_spatial_features(
            features.add_atmospheric_features(features.flatten_raw_documents(docs))
        )
        at_h3 = frame[frame["timestamp"] == base + timedelta(hours=3)].set_index("city")

        # Madrid sees warm wet Salamanca upwind (and calm Toledo is SSW, near-zero alignment).
        assert at_h3.loc["Madrid", "upwind_temp_diff"] > 3.5
        assert at_h3.loc["Madrid", "upwind_temp_lag1h_diff"] > 3.5
        assert at_h3.loc["Madrid", "upwind_temp_lag3h_diff"] > 3.5
        assert at_h3.loc["Madrid", "upwind_pressure_diff"] < -4.0
        assert at_h3.loc["Madrid", "upwind_rain_1h"] > 2.0
        assert at_h3.loc["Madrid", "upwind_rain_3h"] > 8.0
        # Calm station -> NaN (no spurious advection on calm air).
        assert math.isnan(at_h3.loc["Toledo", "upwind_temp_diff"])
        # Isolated Canary island -> NaN (never cross-contaminated by Iberia > 1,300 km away).
        assert math.isnan(at_h3.loc["Las Palmas de Gran Canaria", "upwind_temp_diff"])
        assert math.isnan(at_h3.loc["Las Palmas de Gran Canaria", "upwind_rain_1h"])

        # Add Santa Cruz de Tenerife (~89 km WNW of Las Palmas): now Canarias pair connects!
        tenerife_docs = [
            self._station_doc(
                "Santa Cruz de Tenerife",
                base + timedelta(hours=h),
                28.4636,
                -16.2518,
                temp=26.0,
                pmsl=1016.0,
                rain=1.5,
                wind_dir=290.0,
            )
            for h in range(4)
        ]
        # Give Las Palmas WNW wind (295 deg -> arriving FROM Tenerife).
        for d in docs:
            if d["city"] == "Las Palmas de Gran Canaria":
                d["payload"]["current"]["wind_direction_10m"] = 295.0
        paired = features.add_spatial_features(
            features.add_atmospheric_features(features.flatten_raw_documents(docs + tenerife_docs))
        )
        lp_h3 = paired[
            (paired["city"] == "Las Palmas de Gran Canaria")
            & (paired["timestamp"] == base + timedelta(hours=3))
        ].iloc[0]
        assert lp_h3["upwind_temp_diff"] == pytest.approx(3.0, abs=1e-2)
        assert lp_h3["upwind_rain_1h"] == pytest.approx(1.5, abs=1e-2)


class TestMaterializeMlFeatures:
    def test_vectorized_rolling_matches_reference_series_rolling_exactly(self, gappy_frame):
        fast = features.create_rolling_features(gappy_frame, [6, 12])
        for hours in (6, 12):
            for col in features.ROLLING_COLUMNS:
                for agg in features.ROLLING_AGGREGATES:
                    ref = features._rolling_over_time(fast, col, hours, agg)
                    if agg == "std" and hours in features.ZERO_FILLED_STD_WINDOW_HOURS:
                        ref = ref.fillna(0.0)
                    np.testing.assert_allclose(
                        fast[f"{col}_{agg}_{hours}h"].to_numpy(),
                        ref.to_numpy(),
                        rtol=0.0,
                        atol=1e-12,
                        equal_nan=True,
                    )

    def test_round_trip_compact_docs_materialize_all_legacy_and_sota_features(self):
        base = datetime(2026, 6, 1, 0, 0)
        docs = []
        for city, lat, lon in (("Madrid", 40.4168, -3.7038), ("Valencia", 39.4699, -0.3763)):
            for h in range(30):
                d = raw_document(
                    city,
                    base + timedelta(hours=h),
                    temperature=18.0 + 0.5 * h,
                    longitude=lon,
                    rain=1.0 if h % 5 == 0 else 0.0,
                    precipitation=1.0 if h % 5 == 0 else 0.0,
                )
                d["payload"]["latitude"] = lat
                docs.append(d)

        # Persist ONLY compact 26-field base docs to FakeCollection.
        col = FakeCollection()
        raw_frame = features.add_local_hour(features.flatten_raw_documents(docs))
        features.save_features_to_mongodb(raw_frame, col, now=base + timedelta(days=5))
        compact_df = pd.DataFrame(list(col.documents.values()))
        compact_df["timestamp"] = pd.to_datetime(compact_df["timestamp"], utc=True)

        materialized = features.materialize_ml_features(
            compact_df, include_targets=True, include_spatial=True
        )
        # Timezone awareness preserved for inference.py callers.
        assert materialized["timestamp"].dt.tz is not None
        assert str(materialized["hour"].dtype) == "Int64"
        assert materialized["temperature"].dtype == np.float32

        expected_cols = {
            "specific_humidity",
            "vpd",
            "theta_e",
            "wind_u",
            "wind_v",
            "dew_point_depression",
            "wind_shear_80m_10m",
            "hour_sin",
            "doy_cos",
            "solar_elev",
            "solar_elev_plus_1h",
            "solar_elev_plus_24h",
            "clear_sky_proxy",
            "nighttime_cooling_proxy",
            "temperature_lag_1h",
            "temperature_mean_6h",
            "temperature_std_6h",
            "precip_sum_6h",
            "temp_change_1h",
            "pressure_change_3h",
            "pressure_anom",
            "temp_anom",
            "upwind_temp_diff",
            "target_temp_1h",
            "target_will_rain_1h",
        }
        assert expected_cols.issubset(materialized.columns)
        assert materialized["temperature_lag_1h"].notna().sum() > 0
        assert materialized["target_temp_1h"].notna().sum() > 0

    def test_create_target_variable_preserve_existing_fills_only_null_rows(self):
        """Mixed wide+compact frames keep existing non-null targets and fill NaN rows."""
        base = datetime(2026, 6, 1, 0, 0)
        rows = []
        for h in range(8):
            is_legacy = h < 4
            rows.append(
                {
                    "city": "Madrid",
                    "timestamp": base + timedelta(hours=h),
                    "temperature": 10.0 + float(h),
                    "rain": 1.5 if h % 2 == 1 else 0.0,
                    # Legacy rows supply sentinel non-null targets; compact rows are NaN.
                    "target_temp_1h": 99.0 + float(h) if is_legacy else np.nan,
                    "target_will_rain_1h": 1.0 if is_legacy else np.nan,
                }
            )
        frame = pd.DataFrame(rows)

        out = features.create_target_variable(frame, [1], preserve_existing=True)

        # Legacy non-null rows are preserved verbatim.
        assert list(out["target_temp_1h"].iloc[:4]) == [99.0, 100.0, 101.0, 102.0]
        assert list(out["target_will_rain_1h"].iloc[:4]) == [1.0, 1.0, 1.0, 1.0]
        # Compact non-tail rows (h=4,5,6) are filled from temperature/rain at t+1h.
        assert list(out["target_temp_1h"].iloc[4:7]) == [15.0, 16.0, 17.0]
        assert list(out["target_will_rain_1h"].iloc[4:7]) == [1.0, 0.0, 1.0]
        # Final tail row (h=7) has no t+1h observation and remains NaN.
        assert pd.isna(out["target_temp_1h"].iloc[7])
        assert pd.isna(out["target_will_rain_1h"].iloc[7])
