"""Fixed test slice for the training-window comparison.

``scripts/compare_train_windows.py`` must score every window on the last 20 %
of the *full* timeline. These tests pin that only the training history moves
when the window shrinks; the test period and its rows do not.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta

import pandas as pd
import pytest

from tests.conftest import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts"))

import compare_train_windows as compare  # noqa: E402


def _frame(hours: int = 400, cities: int = 2) -> pd.DataFrame:
    """Hourly timestamps with ``cities`` duplicate rows per hour."""
    start = datetime(2026, 1, 1)
    rows = []
    for hour in range(hours):
        stamp = start + timedelta(hours=hour)
        for city in range(cities):
            rows.append(
                {
                    "city": f"city-{city}",
                    "timestamp": stamp,
                    "temperature": float(hour),
                }
            )
    return pd.DataFrame(rows)


def _stamps(frame: pd.DataFrame) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(frame["timestamp"], utc=True, format="mixed"))


def test_test_start_is_the_last_20_percent_of_distinct_full_timestamps():
    df = _frame(hours=400)

    test_start = compare.fixed_test_start(df)

    # 400 distinct hours -> boundary at index 320, not at 80 % of the 800 rows.
    assert test_start == pd.Timestamp("2026-01-01T00:00:00Z") + pd.Timedelta(hours=320)


def test_shorter_window_keeps_the_same_test_rows():
    df = _frame(hours=400)
    test_start = compare.fixed_test_start(df)

    splits = {}
    for days in (10, 8):
        windowed = compare.window_frame(df, days)
        splits[days] = compare.split_around_test(windowed, test_start)

    long_train, long_val, long_test = splits[10]
    short_train, short_val, short_test = splits[8]

    # Same test period and rows, in both windows.
    assert _stamps(long_test).equals(_stamps(short_test))
    assert _stamps(long_test).min() >= test_start
    expected_hours = range(320, 400)
    assert sorted(set(_stamps(short_test))) == [
        pd.Timestamp("2026-01-01T00:00:00Z") + pd.Timedelta(hours=hour) for hour in expected_hours
    ]
    assert len(short_test) == len(long_test)

    # Only the training history shrank, and nothing before the boundary leaks
    # into the test frame.
    assert _stamps(short_train).max() < test_start
    assert _stamps(short_val).max() < test_start
    assert _stamps(long_train).max() < test_start
    assert len(short_train) < len(long_train)
    assert list(_stamps(short_train)) == sorted(_stamps(short_train))
    assert _stamps(short_val).min() > _stamps(short_train).max()


def test_window_frame_is_anchored_to_the_newest_observation():
    df = _frame(hours=400)

    windowed = compare.window_frame(df, 10)

    assert _stamps(windowed).min() == pd.Timestamp("2026-01-01T00:00:00Z") + pd.Timedelta(hours=160)
    assert _stamps(windowed).max() == _stamps(df).max()


def test_split_rejects_a_window_that_stops_before_the_test_slice():
    df = _frame(hours=400)
    test_start = compare.fixed_test_start(df)
    tiny = df[_stamps(df) < test_start]

    with pytest.raises(ValueError, match="test slice"):
        compare.split_around_test(tiny, test_start)
