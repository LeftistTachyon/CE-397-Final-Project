"""Export the 10-year demand/growth data as plain CSVs so ANY DC-OPF model can consume it.

    python export_demand.py --scenario base --out demand_data

Writes
  demand_growth_by_state_year.csv : state, year, base_mw, organic_mw, large_mw, total_mw, factor
  demand_growth_by_bus_year.csv   : bus (PowerWorld bus number of the 230 kV+ node), name, state, year,
                                    base_mw, organic_mw, large_mw, total_mw   <- merge on `bus`
  demand_assumptions.csv          : the per-state growth / large-load / solar / gas / coal assumptions + evidence tags

How to plug into a DC-OPF:  load_at_bus[t] = (base_mw*growth_factor_state(year)) * shape[t]  +  large_mw * flat_shape[t]
(see weather.py for the hourly shapes). `bus` here is the backbone node that the mapped low-voltage load was
aggregated to, so sum over bus == sum over the study region.
"""
import argparse
from pathlib import Path

import pandas as pd

import case_loader as CL
import demand as D

PRESETS = {"low": (0.5, 0.5), "base": (1.0, 1.0), "high": (1.4, 1.6)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=list(PRESETS), default="base")
    ap.add_argument("--case", default="serc", choices=["serc", "memphis"])
    ap.add_argument("--out", default="demand_data")
    a = ap.parse_args()
    gm, lm = PRESETS[a.scenario]
    case = CL.load_case() if a.case == "serc" else CL.load_case(Path(__file__).parent / "data" / f"{a.case}_case.json.gz")
    nodes, base = case["nodes"], case["load_mw"]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for y in range(D.BASE_YEAR, D.HORIZON_YEAR + 1):
        sc = D.build_load_scenario(case, y, growth_mult=gm, large_load_mult=lm)
        rows.append(pd.DataFrame({"year": y, "bus": nodes.bus, "name": nodes.name.str.strip(), "state": nodes.state,
                                  "base_mw": base, "organic_mw": sc.organic_mw, "large_mw": sc.large_mw,
                                  "total_mw": sc.organic_mw + sc.large_mw}))
    bus = pd.concat(rows, ignore_index=True)
    bus.to_csv(out / "demand_growth_by_bus_year.csv", index=False)
    st = bus.groupby(["state", "year"], as_index=False)[["base_mw", "organic_mw", "large_mw", "total_mw"]].sum()
    st["factor"] = st.total_mw / st.base_mw
    st.to_csv(out / "demand_growth_by_state_year.csv", index=False)
    asm = pd.DataFrame([{"state": s, "organic_cagr": v[0], "large_load_GW_by_2035": v[1], "evidence": v[2],
                         "solar_add_GW_by_2035": D.SOLAR_ADD_GW.get(s), "gas_add_GW_by_2035": D.GAS_ADD_GW.get(s)}
                        for s, v in D.STATE_SCENARIO.items()])
    asm["scenario_multipliers"] = f"organic x{gm}, large-load x{lm}"
    asm["coal_retire_frac_2035"] = D.COAL_RETIRE_FRAC_2035
    asm.to_csv(out / "demand_assumptions.csv", index=False)
    print(st[st.year.isin([2026, 2030, 2035])].round(0).to_string(index=False))
    print(f"\nwritten to {out.resolve()}")


if __name__ == "__main__":
    main()
