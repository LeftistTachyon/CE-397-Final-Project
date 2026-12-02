"""Build the finer network-detail cases for SERC (138 kV and up, 69 kV and up) from the Texas A&M Eastern Interconnect case.

    python build_detail_cases.py --raw Base_Eastern_Interconnect_515GW.RAW --sup Base_Eastern_Interconnect_515GW-sup.csv

Writes data/serc_138_case.json.gz and data/serc_69_case.json.gz. Same demand, generators and tie lines as the 230 kV backbone case
(data/serc_reduced_case.json.gz); only the number of nodes and lines grows, because buses below the cutoff are no longer folded into
their nearest backbone node. Coordinates come from data/eastern_bus_coordinates.csv.gz. Each case also stores `hotspot_load_mw`, the
load every 230 kV+ node has in the backbone case, so that new data-center loads land on the same buses at every level of detail.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import attach_coordinates as AC
import case_loader as CL

HERE = Path(__file__).resolve().parent
LEVELS = {138.0: "serc_138_case.json.gz", 69.0: "serc_69_case.json.gz"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--sup", required=True)
    ap.add_argument("--coords", default=str(HERE / "data" / "eastern_bus_coordinates.csv.gz"))
    ap.add_argument("--levels", nargs="*", type=float, default=list(LEVELS))
    a = ap.parse_args()
    coords = pd.read_csv(a.coords).rename(columns={"BusNum": "bus", "Latitude": "lat", "Longitude": "lon"})
    backbone = CL.load_case(HERE / "data" / "serc_reduced_case.json.gz")
    bb_load = pd.Series(backbone["load_mw"], index=backbone["nodes"].bus.to_numpy())
    for kv in a.levels:
        print(f"== {kv:.0f} kV and up")
        case = CL.build_reduced_case(a.raw, a.sup, min_kv=kv, out=None)
        case = AC.attach(case, coords)
        case["hotspot_load_mw"] = case["nodes"].bus.map(bb_load).fillna(0.0).to_numpy()
        case["meta"]["detail_min_kv"] = kv
        out = HERE / "data" / LEVELS[kv]
        CL.save_case(case, out)
        print(f"   saved {out.name}: {len(case['nodes'])} nodes, {len(case['lines'])} lines, {out.stat().st_size/1e6:.1f} MB")


if __name__ == "__main__":
    main()
