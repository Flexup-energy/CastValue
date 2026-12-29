"""Regenerate daa_de_lu_golden.json (CAS-274).

Replays the rolling-SOC backtest of examples/DAA_DE_LU_Bench.ipynb on the
complete UTC days of data/master_energy_data_v2.csv (see ../daa_data.py)
and writes per-day profit and end-of-day SOC for each scenario.

Only rerun this when a change to the results is intended, and say why in
the pull request: the golden file is what catches unintended changes.

    python tests/bess/daa/golden/regenerate_golden.py

Needs the GLPK solver (`glpsol`) on PATH.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from daa_data import load_daa_days  # noqa: E402

from castvalue.bess.daa.optimizer import Optimizer  # noqa: E402

GOLDEN_PATH = Path(__file__).parent / "daa_de_lu_golden.json"
PARAMS = {"power_cap_mw": 1.0, "energy_cap_mwh": 2.0, "n_cycles": 1.0, "rte": 0.85}
SCENARIO_COLUMNS = {
    "Persistence":      {"daa_f": "daa_persistence_forecast", "perfect": False},
    "Electricity Maps": {"daa_f": "daa_em_forecast",          "perfect": False},
    "Perfect":          {"daa_f": "daa_actuals",              "perfect": True},
}


def main() -> None:
    glpsol = shutil.which("glpsol")
    if glpsol is None:
        sys.exit("glpsol not found on PATH")
    optimizer = Optimizer(glpsol)
    df, days = load_daa_days()

    scenarios = {}
    for name, cols in SCENARIO_COLUMNS.items():
        carryover_soc = 0.0
        annual = 0.0
        daily = []
        for day_index, day in enumerate(days, start=1):
            day_data = df[df["day_index"] == day_index]
            out = optimizer.run_day(
                {"daa": day_data[cols["daa_f"]].tolist()},
                {"daa": day_data["daa_actuals"].tolist()},
                PARAMS["power_cap_mw"], PARAMS["energy_cap_mwh"], PARAMS["n_cycles"],
                rte=PARAMS["rte"], initial_soc=carryover_soc,
                perfect_foresight=cols["perfect"],
            )
            daily.append({
                "day_index": day_index,
                "date": str(day),
                "profit_total": out["profit_total"],
                "end_soc": out["end_soc"],
            })
            annual += out["profit_total"]
            carryover_soc = out["end_soc"]
        scenarios[name] = {"annual_margin": annual, "daily": daily}
        print(f"{name}: {annual:,.2f} EUR/MW over {len(days)} days")

    golden = {"num_days": len(days), "params": PARAMS, "scenarios": scenarios}
    GOLDEN_PATH.write_text(json.dumps(golden, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
