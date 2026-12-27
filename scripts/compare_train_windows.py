"""Measure what a shorter training read window does to model quality.

The 120-vs-180-day retention question is a modelling question first: before
deleting or stopping the collection of older ``weather_features`` rows, train on
the last 120 days (a read filter) and compare with the last 180 days. Nothing is
pruned, nothing is written: this script never calls ``save_model``, so neither
GridFS nor ``model_registry`` is touched.

Both windows are scored on **the same test rows**: the test slice is the last
20 % of the *full* timeline, fixed before any window is applied. Within each
window only train/validation move, so a difference in a metric is attributable
to the training history, not to a different test period.

The script loads ``weather_features`` once and runs the real training functions
from ``pipeline/train.py`` in-process, so the numbers are the ones a nightly run
would publish. Usage:

    MONGO_URI="mongodb+srv://..." python scripts/compare_train_windows.py \
        --windows 180,120 --summary-out "$GITHUB_STEP_SUMMARY"

See ``docs/runbook-storage-retention.md`` for the accept/reject rule.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import timedelta

import numpy as np
import pandas as pd

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from pymongo import MongoClient  # noqa: E402

from pipeline import train  # noqa: E402
from pipeline.mongo_retry import run_with_mongo_retries  # noqa: E402
from pipeline.settings import DB_NAME, FEATURES_CONFIG, ML_CONFIG, mongo_uri  # noqa: E402

#: Share of the full timeline reserved for the common test slice.
TEST_RATIO = ML_CONFIG["data_split"]["test"]
TRAIN_RATIO = ML_CONFIG["data_split"]["train"]
VAL_RATIO = ML_CONFIG["data_split"]["validation"]

#: (key, header, integer?) for the markdown table.
COLUMNS = (
    ("window", "Window (d)", False),
    ("horizon", "Horizon (h)", True),
    ("rows", "Rows", True),
    ("train_rows", "Train rows", True),
    ("val_rows", "Val rows", True),
    ("test_rows", "Test rows", True),
    ("seconds", "Seconds", False),
    ("temp_rmse", "Temp RMSE", False),
    ("temp_mae", "Temp MAE", False),
    ("temp_skill", "Temp skill", False),
    ("rain_auc_roc", "Rain AUC-ROC", False),
    ("rain_auc_pr", "Rain AUC-PR", False),
    ("rain_brier", "Rain Brier", False),
)


def _timestamps(frame: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(frame["timestamp"], utc=True, format="mixed")


def fixed_test_start(df: pd.DataFrame, test_ratio: float = TEST_RATIO) -> pd.Timestamp:
    """First timestamp of the fixed test slice (last ``test_ratio`` of the timeline).

    The boundary is chosen on the **full** frame's distinct timestamps, never on
    a windowed frame: that is what keeps every window scored on identical rows.
    """
    stamps = np.sort(pd.unique(_timestamps(df)))
    if len(stamps) < 3:
        raise ValueError("Fewer than 3 distinct timestamps: cannot define a temporal test slice.")
    return pd.Timestamp(stamps[int(len(stamps) * (1.0 - test_ratio))])


def window_frame(df: pd.DataFrame, window_days: int) -> pd.DataFrame:
    """Rows newer than ``window_days`` before the newest observation.

    Anchored to the data, not to ``now``, exactly like ``train.load_features``.
    ``0`` means the whole frame.
    """
    if not window_days:
        return df
    stamps = _timestamps(df)
    cutoff = stamps.max() - timedelta(days=window_days)
    return df[stamps > cutoff]


def split_around_test(
    df: pd.DataFrame, test_start: pd.Timestamp
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train/validation/test frames with *test_start* fixed by the caller.

    Train and validation cover the rows before the fixed boundary, split at the
    ``train/(train+validation)`` quantile of that window's own timestamps, so a
    shorter window shrinks the training history instead of moving the test
    period.
    """
    stamps = _timestamps(df)
    pre_test = df[stamps < test_start]
    test_df = df[stamps >= test_start]

    pre_stamps = np.sort(pd.unique(_timestamps(pre_test)))
    if len(pre_stamps) < 2:
        raise ValueError("Not enough rows before the fixed test slice to train and validate.")
    boundary = pre_stamps[int(len(pre_stamps) * (TRAIN_RATIO / (TRAIN_RATIO + VAL_RATIO)))]
    pre = _timestamps(pre_test)
    train_df = pre_test[pre < boundary]
    val_df = pre_test[pre >= boundary]
    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("Empty split: the window does not cover the fixed test slice.")
    return train_df, val_df, test_df


def _test_timestamps(df: pd.DataFrame) -> frozenset:
    return frozenset(_timestamps(df).unique())


def compare_windows(df: pd.DataFrame, windows: list[int]) -> list[dict]:
    """Train every horizon for every window and collect comparable metrics."""
    test_start = fixed_test_start(df)
    test_stamps = _test_timestamps(df)
    print(
        f"Fixed test slice: timestamps >= {test_start.isoformat()} "
        f"({len(test_stamps)} distinct hours, last {TEST_RATIO:.0%} of the full timeline)"
    )

    results: list[dict] = []
    reference_test: dict[int, frozenset] = {}
    for window_days in windows:
        windowed = window_frame(df, window_days)
        for horizon in FEATURES_CONFIG["target_horizons"]:
            label_cols = [f"target_temp_{horizon}h", f"target_will_rain_{horizon}h"]
            horizon_df = windowed.dropna(subset=label_cols)
            train_df, val_df, test_df = split_around_test(horizon_df, test_start)

            # The whole point of the run: no window may score a different test
            # period. Fail loudly rather than publish incomparable numbers.
            scored = _test_timestamps(test_df)
            expected = reference_test.setdefault(horizon, scored)
            if scored != expected:
                raise ValueError(
                    f"Window {window_days}d moves the {horizon}h test period "
                    f"({len(scored)} vs {len(expected)} timestamps); widen the window."
                )

            print(
                f"\n=== Window {window_days}d, horizon {horizon}h: "
                f"{len(train_df)} train / {len(val_df)} val / {len(test_df)} test ==="
            )
            started = time.perf_counter()
            temp = train.train_temperature_prediction_model(
                horizon_df, train_df, val_df, test_df, horizon
            )
            rain = train.train_rain_prediction_model(horizon_df, train_df, val_df, test_df, horizon)
            elapsed = time.perf_counter() - started

            # Index 3 is the metrics dict for both trainers; no model is saved.
            temp_metrics = temp[3]
            rain_metrics = rain[3]
            results.append(
                {
                    "window": str(window_days) if window_days else "all",
                    "horizon": horizon,
                    "rows": len(horizon_df),
                    "train_rows": len(train_df),
                    "val_rows": len(val_df),
                    "test_rows": len(test_df),
                    "seconds": elapsed,
                    "temp_rmse": temp_metrics["rmse"],
                    "temp_mae": temp_metrics["mae"],
                    "temp_skill": temp_metrics["skill_score"],
                    "rain_auc_roc": rain_metrics["auc_roc"],
                    "rain_auc_pr": rain_metrics["auc_pr"],
                    "rain_brier": rain_metrics["brier"],
                }
            )
    return results


def _format(key: str, value, integer: bool) -> str:
    if integer:
        return f"{int(value)}"
    if value is None:
        return "—"
    number = float(value)
    if np.isnan(number):
        return "—"
    if key == "seconds":
        return f"{number:.1f}"
    return f"{number:.4f}"


def markdown_table(results: list[dict]) -> str:
    lines = [
        "| " + " | ".join(header for _, header, _ in COLUMNS) + " |",
        "|" + "|".join("---" for _ in COLUMNS) + "|",
    ]
    for row in results:
        lines.append(
            "| " + " | ".join(_format(key, row[key], integer) for key, _, integer in COLUMNS) + " |"
        )
    return "\n".join(lines)


def _parse_windows(text: str) -> list[int]:
    windows = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            value = int(part)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"not an integer: {part!r}") from exc
        if value < 0:
            raise argparse.ArgumentTypeError(f"window must be >= 0 days: {value}")
        windows.append(value)
    if not windows:
        raise argparse.ArgumentTypeError("--windows must list at least one day count")
    return windows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--windows",
        type=_parse_windows,
        default=_parse_windows("180,120"),
        help="Comma-separated training windows in days (0 = whole table), e.g. 180,120",
    )
    parser.add_argument(
        "--summary-out",
        help="Append the markdown table here (e.g. $GITHUB_STEP_SUMMARY)",
    )
    args = parser.parse_args(argv)

    uri = mongo_uri()
    if not uri:
        parser.error("MONGO_URI (or MONGO_URL) is not set")

    # ``load_features`` applies PIPELINE_TRAIN_WINDOW_DAYS at read time; this
    # comparison needs the full timeline to fix the common test slice, and then
    # filters per window itself.
    train.TRAIN_WINDOW_DAYS = None

    client = MongoClient(uri)
    try:
        df = run_with_mongo_retries(
            lambda: train.load_features(client[DB_NAME]), label="load training features"
        )
    finally:
        client.close()

    print(f"Loaded {len(df)} rows from weather_features; windows: {args.windows} days")
    results = compare_windows(df, args.windows)
    table = markdown_table(results)
    print("\n" + table)

    if args.summary_out:
        with open(args.summary_out, "a", encoding="utf-8") as summary:
            summary.write("\n### Training-window comparison\n\n")
            summary.write(table)
            summary.write("\n\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
