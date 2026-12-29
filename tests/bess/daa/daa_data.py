"""Day grouping for the DE-LU sample data (CAS-274).

data/master_energy_data_v2.csv has a gap: 4 Jan 2026 23:15 to 5 Jan 23:45
UTC is missing, and 22 Feb ends at 23:00. Cutting the file into blocks of
96 rows would then shift every later "day" by 45 minutes, so days are
grouped by UTC date instead.

A day is used only if it has all 96 quarter-hours and so does the day
before, since Persistence is the previous day's prices. The first day in
the file is kept: its Persistence comes from before the file starts.
examples/DAA_DE_LU_Bench.ipynb applies the same rule.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).parents[3] / "data" / "master_energy_data_v2.csv"
INTERVALS_PER_DAY = 96


def complete_days(df: pd.DataFrame) -> tuple[pd.DataFrame, list[date]]:
    """Keep the usable UTC days of `df` (needs a tz-aware `timestamp_utc`).

    Returns the filtered frame, with `date` and 1-based `day_index` columns,
    and the kept dates in order.
    """
    df = df.copy()
    df["date"] = df["timestamp_utc"].dt.date
    counts = df.groupby("date").size()
    complete = set(counts[counts == INTERVALS_PER_DAY].index)
    first = min(counts.index)
    days = sorted(d for d in complete if d == first or d - timedelta(days=1) in complete)
    df = df[df["date"].isin(days)].reset_index(drop=True)
    df["day_index"] = df["date"].map({d: i for i, d in enumerate(days, start=1)})
    return df, days


def load_daa_days(path: Path = DATA_PATH) -> tuple[pd.DataFrame, list[date]]:
    data = pd.read_csv(path)
    data["timestamp_utc"] = pd.to_datetime(data["timestamp_utc"], utc=True)
    return complete_days(data)
