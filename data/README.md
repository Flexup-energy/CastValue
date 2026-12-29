# Data

## `master_energy_data_v2.csv`

German/Luxembourg (DE-LU) EPEX SPOT Day-Ahead Auction prices at 15-minute resolution, 2025-10-18 to 2026-02-22, used by `examples/DAA_DE_LU_Bench.ipynb` and `tests/bess/daa/golden/`.

| Column | Type | Description |
|---|---|---|
| `timestamp_utc` | ISO 8601 UTC timestamp | Start of the 15-minute delivery interval |
| `daa_actuals` | float, EUR/MWh | Realized (cleared) DE-LU day-ahead auction price |
| `daa_persistence_forecast` | float, EUR/MWh | Naive baseline: the actual price from the same quarter-hour one day earlier |
| `daa_em_forecast` | float, EUR/MWh | Electricity Maps' day-ahead price forecast |

12,186 rows. Sourced from public EPEX SPOT auction results and a commercial Electricity Maps forecast feed; cleared for inclusion in this public repository.

**Gaps.** 4 Jan 2026 23:15 to 5 Jan 23:45 UTC is missing (99 quarter-hours), and 22 Feb ends at 23:00 UTC. On 6 Jan, `daa_persistence_forecast` holds the prices from 96 rows earlier, i.e. mostly 4 Jan, because 5 Jan is missing. So don't cut the file into blocks of 96 rows: group by UTC date and keep only days with all 96 quarter-hours whose previous day is complete too. That leaves 124 days (18 Oct 2025 to 21 Feb 2026, without 4, 5 and 6 Jan). The notebook and the tests do this (`tests/bess/daa/daa_data.py`).

Licence: see the repository root `LICENSE` (GPLv3) — this applies to the code; this data file is included as a fixed benchmark dataset for reproducing the results in `README.md` and the methodology doc under `docs/methodology/`.
