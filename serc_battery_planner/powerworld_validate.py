"""AC validation of the optimiser's battery sites inside PowerWorld Simulator (Windows only).

*** NOT RUN IN THE ENVIRONMENT WHERE THIS CODE WAS WRITTEN ***
It needs PowerWorld Simulator with the SimAuto add-on and `pip install esa` (easySimAuto). The
PowerWorld field names below follow the SimAuto documentation but differ slightly between
versions - run `saw.GetFieldList("Branch")` etc. to confirm and edit the FIELDS dict if needed.

What it does
  1. Opens the .pwb (Eastern Network)
  2. Applies the target-year demand scenario exported by run_pipeline.py
        outputs/load_scale_by_state.csv   (organic growth factor per state/area)
        outputs/large_loads.csv           (new data-centre / industrial loads: bus, MW)
     and scales in-service generation in the study states to match (simple uniform participation)
  3. Solves AC power flow WITHOUT batteries   -> counts voltage / thermal violations
  4. Adds the batteries from outputs/battery_sites.csv as bidirectional generators
     (MWMin = -P, MWMax = +P) set to DISCHARGE at the stress hour (and CHARGE at the off-peak hour)
  5. Solves AC power flow again and reports the change in violations; writes validation_report.csv

Usage (on the Windows machine):
    python powerworld_validate.py "C:/path/Eastern Network One-Line.pwb" outputs/ [--hour peak|offpeak]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

try:
    from esa import SAW
except ImportError:   # pragma: no cover
    SAW = None

# ---- field names (edit if your PowerWorld version differs) -----------------------------------
FIELDS = dict(
    bus=["BusNum", "BusName", "BusPUVolt", "AreaName"],
    load=["BusNum", "LoadID", "LoadSMW", "LoadSMVR", "AreaName"],
    gen=["BusNum", "GenID", "GenMW", "GenMWMax", "GenMWMin", "GenStatus", "AreaName"],
    branch=["BusNum", "BusNum:1", "LineCircuit", "LineMVA", "LineLimMVA"],
)
V_LO, V_HI = 0.95, 1.05          # voltage screening band (pu)
LOAD_PF = 0.95                   # power factor assumed for new large loads


def violations(saw) -> dict:
    bus = saw.GetParametersMultipleElement("Bus", FIELDS["bus"])
    br = saw.GetParametersMultipleElement("Branch", FIELDS["branch"])
    br = br[br["LineLimMVA"] > 0]
    pct = 100.0 * br["LineMVA"] / br["LineLimMVA"]
    return dict(
        n_undervolt=int((bus["BusPUVolt"] < V_LO).sum()),
        n_overvolt=int((bus["BusPUVolt"] > V_HI).sum()),
        n_overload=int((pct > 100.0).sum()),
        max_loading_pct=float(pct.max()),
        min_volt=float(bus["BusPUVolt"].min()),
        top_overloads=br.assign(pct=pct).sort_values("pct", ascending=False).head(10),
    )


def apply_demand(saw, out_dir: Path, states: list[str]):
    scale = pd.read_csv(out_dir / "load_scale_by_state.csv").set_index("state")["factor"].to_dict()
    loads = saw.GetParametersMultipleElement("Load", FIELDS["load"])
    f = loads["AreaName"].map(scale).fillna(1.0)       # case areas are states
    loads["LoadSMW"] *= f
    loads["LoadSMVR"] *= f
    saw.ChangeParametersMultipleElement("Load", FIELDS["load"], loads[FIELDS["load"]].values.tolist())
    added = 0.0
    large = pd.read_csv(out_dir / "large_loads.csv")
    for _, r in large.iterrows():
        mw, mvar = float(r.MW), float(r.MW) * ((1 / LOAD_PF ** 2 - 1) ** 0.5)
        saw.RunScriptCommand(f'CreateData(Load, [BusNum, LoadID, LoadStatus, LoadSMW, LoadSMVR], '
                             f'[{int(r.bus)}, "DC", "Closed", {mw:.3f}, {mvar:.3f}])')
        added += mw
    total_new = float((loads["LoadSMW"] * (1 - 1 / f)).sum()) + added
    # scale in-service generation in study areas to cover the new demand (uniform participation)
    gens = saw.GetParametersMultipleElement("Gen", FIELDS["gen"])
    m = (gens["GenStatus"] == "Closed") & gens["AreaName"].isin(states)
    cap_head = (gens.loc[m, "GenMWMax"] - gens.loc[m, "GenMW"]).clip(lower=0)
    share = cap_head / cap_head.sum() if cap_head.sum() > 0 else cap_head
    gens.loc[m, "GenMW"] += share * total_new
    saw.ChangeParametersMultipleElement("Gen", FIELDS["gen"], gens[FIELDS["gen"]].values.tolist())
    return total_new


def add_batteries(saw, sites: pd.DataFrame, hour: str):
    for _, r in sites.iterrows():
        p = float(r.power_MW)
        mw = p if hour == "peak" else -p
        saw.RunScriptCommand(f'CreateData(Gen, [BusNum, GenID, GenStatus, GenMWMax, GenMWMin, GenMW], '
                             f'[{int(r.bus)}, "BT", "Closed", {p:.2f}, {-p:.2f}, {mw:.2f}])')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pwb")
    ap.add_argument("out_dir")
    ap.add_argument("--hour", choices=["peak", "offpeak"], default="peak")
    a = ap.parse_args()
    if SAW is None:
        sys.exit("pip install esa  (and run on Windows with PowerWorld + SimAuto)")
    out = Path(a.out_dir)
    sites = pd.read_csv(out / "battery_sites.csv")
    states = pd.read_csv(out / "load_scale_by_state.csv")["state"].tolist()

    saw = SAW(a.pwb, CreateIfNotFound=False)
    try:
        saw.SolvePowerFlow()
        print("base case solved")
        added = apply_demand(saw, out, states)
        print(f"target-year demand applied: +{added:,.0f} MW")
        saw.SolvePowerFlow()
        before = violations(saw)
        add_batteries(saw, sites, a.hour)
        saw.SolvePowerFlow()
        after = violations(saw)
        rep = pd.DataFrame([{k: v for k, v in before.items() if k != "top_overloads"} | {"case": "no batteries"},
                            {k: v for k, v in after.items() if k != "top_overloads"} | {"case": f"with batteries ({a.hour})"}])
        print(rep.to_string(index=False))
        rep.to_csv(out / "validation_report.csv", index=False)
        before["top_overloads"].to_csv(out / "validation_top_overloads_before.csv", index=False)
        after["top_overloads"].to_csv(out / "validation_top_overloads_after.csv", index=False)
    finally:
        saw.exit()


if __name__ == "__main__":
    main()
