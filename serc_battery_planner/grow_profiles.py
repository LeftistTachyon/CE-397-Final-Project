"""Apply the 10-year demand growth to hourly profiles built by grid_hourly_profiles.py / hawaii_hourly_profiles.py.

    # 1) growth table for a case (bus-level, every year 2026-2035)
    python export_demand.py --case memphis --scenario base --out demand_data
    # 2) your existing profile builder (unchanged)
    python grid_hourly_profiles.py MemphisCase2026_Mar7.zip --demand tva_week.csv -o profiles.npz
    # 3) grow it to a target year
    python grow_profiles.py profiles.npz --growth demand_data/demand_growth_by_bus_year.csv --year 2035 -o profiles_2035.npz

For each bus b:   demand[t, b] = demand0[t, b] * (organic_mw / base_mw)  +  large_mw * flat_shape
`organic` growth keeps the profile shape; `large` loads (data centres, industry) are added as a near-flat block.
The output .npz has exactly the same arrays/keys as the input (plus provenance), so your DC-OPF code can load it
unchanged. Optional --extra-load BUS:MW adds your own large load (e.g. --extra-load 877:300).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("profiles", type=Path)
    ap.add_argument("--growth", required=True, type=Path, help="demand_growth_by_bus_year.csv from export_demand.py")
    ap.add_argument("--year", required=True, type=int)
    ap.add_argument("-o", "--output", required=True, type=Path)
    ap.add_argument("--large-load-shape", type=float, default=0.95, help="flat factor applied to large loads (default 0.95)")
    ap.add_argument("--extra-load", action="append", default=[], metavar="BUS:MW")
    a = ap.parse_args()

    z = dict(np.load(a.profiles, allow_pickle=True))
    bus_ids = z["bus_ids"].astype(int)
    demand = z["demand_mw"].astype(float)                       # (hours, buses)
    g = pd.read_csv(a.growth)
    g = g[g.year == a.year].drop_duplicates("bus").set_index("bus")
    if g.empty:
        ap.error(f"no rows for year {a.year} in {a.growth}")
    missing = [b for b in bus_ids if b not in g.index]
    if missing:
        print(f"note: {len(missing)} buses in the profile are not in the growth table (left unchanged), e.g. {missing[:5]}")
    base = g.base_mw.reindex(bus_ids).to_numpy(dtype=float)
    org = g.organic_mw.reindex(bus_ids).to_numpy(dtype=float)
    large = np.array(g.large_mw.reindex(bus_ids).fillna(0.0), dtype=float)
    factor = np.where(np.isfinite(base) & (base > 0), org / np.where(base > 0, base, 1), 1.0)
    for item in a.extra_load:
        bus, mw = item.split(":")
        if int(bus) not in set(bus_ids):
            ap.error(f"--extra-load bus {bus} is not in the profile")
        large[list(bus_ids).index(int(bus))] += float(mw)
    grown = demand * factor[None, :] + large[None, :] * a.large_load_shape
    peak0, peak1 = demand.sum(1).max(), grown.sum(1).max()
    z["demand_mw"] = grown
    z["growth_year"] = np.array(a.year)
    z["growth_source"] = np.array(f"{a.growth.name}; organic factors + {large.sum():,.0f} MW large load x{a.large_load_shape}")
    np.savez_compressed(a.output, **z)
    total = grown.sum(1)
    short = total > z["pmax_mw"].sum(1) + 1e-6 if "pmax_mw" in z else np.zeros(len(total), bool)
    print(f"{a.output}: {a.year}  peak {peak0:,.0f} -> {peak1:,.0f} MW (+{100 * (peak1 / peak0 - 1):.1f}%), "
          f"organic factor range {factor.min():.3f}-{factor.max():.3f}, large load {large.sum():,.0f} MW")
    print(f"Hours where demand exceeds aggregate available generation: {int(short.sum())} of {len(total)}")


if __name__ == "__main__":
    main()
