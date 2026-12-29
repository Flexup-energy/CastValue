"""The DE-LU sample data is grouped into whole UTC days (CAS-274)."""

from __future__ import annotations

from datetime import date

import pandas as pd
from daa_data import DATA_PATH, INTERVALS_PER_DAY, load_daa_days


def test_every_day_is_a_whole_utc_day():
    df, days = load_daa_days()
    for d, day in df.groupby("date"):
        assert len(day) == INTERVALS_PER_DAY, d
        assert day["timestamp_utc"].iloc[0].strftime("%H:%M") == "00:00", d
    assert sorted(df["date"].unique()) == days


def test_days_around_the_gap_and_the_short_last_day_are_left_out():
    _, days = load_daa_days()
    # 4 Jan ends at 23:00 and 5 Jan is missing; 6 Jan has no real
    # Persistence (its "yesterday" is missing); 22 Feb ends at 23:00.
    for d in (date(2026, 1, 4), date(2026, 1, 5), date(2026, 1, 6), date(2026, 2, 22)):
        assert d not in days
    assert days[0] == date(2025, 10, 18)
    assert days[-1] == date(2026, 2, 21)
    assert len(days) == 124


def test_persistence_is_the_previous_days_prices():
    df, days = load_daa_days()
    full = pd.read_csv(DATA_PATH)
    full["timestamp_utc"] = pd.to_datetime(full["timestamp_utc"], utc=True)
    actual = full.set_index("timestamp_utc")["daa_actuals"]
    later = df[df["date"] != days[0]]
    previous = (later["timestamp_utc"] - pd.Timedelta(days=1)).map(actual)
    assert (later["daa_persistence_forecast"].to_numpy() == previous.to_numpy()).all()
