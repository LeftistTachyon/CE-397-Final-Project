"""Bridge: a PowerWorld AUX/ZIP case loaded with powerworld_aux.load_grid  ->  the case dict used by
optimizer.py / demand.py / siting.py. Lets the same battery-siting + 10-year-demand workflow run on ANY
case your loader can read (Memphis, ACTIVSg500, Hawaii40 ...), with substation coordinates for mapping.

    from powerworld_aux import load_grid
    import grid_adapter as GA
    case = GA.case_from_grid(load_grid("MemphisCase2026_Mar7.zip", matpower=True), "memphis")

Conventions (identical to powerworld_aux.dc_inputs): branch susceptance in MW/rad is 1/mw_to_angle;
generator costs are $/h polynomials c2*P^2 + c1*P + c0 - linearised here at 60% of Pmax.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

import case_loader as CL
import config as C

FUEL_MAP = {  # PowerWorld fuel type codes -> names used in config.py
    "BIT": "Coal", "SUB": "Coal", "LIG": "Coal", "ANT": "Coal", "WC": "Coal", "RC": "Coal",
    "NG": "Natural Gas", "DFO": "Residual Fuel Oil (FO5, FO6)", "RFO": "Residual Fuel Oil (FO5, FO6)",
    "NUC": "Nuclear", "WAT": "Hydro", "SUN": "Solar", "WND": "Wind",
    "OBL": "Other", "OBG": "Other", "WDS": "Wood or Wood Waste", "LFG": "Other", "OTH": "Other",
}
SKIP_FUELS = {"MWH"}          # existing storage - not modelled as a dispatchable generator


# Approximate Mississippi River centre line (lat -> lon): Greenville MS, Helena AR, Memphis, Osceola AR,
# Caruthersville MO, New Madrid MO, Cairo IL. West of it = Arkansas/Missouri, east = Mississippi/Tennessee/Kentucky.
_RIVER_LAT = [33.4, 34.53, 35.15, 35.70, 36.19, 36.59, 37.00]
_RIVER_LON = [-91.06, -90.59, -90.07, -89.97, -89.66, -89.53, -89.17]


def approx_state_memphis(lat: float, lon: float) -> str:
    """Rough state from coordinates for the Memphis-area footprint (TN/MS/AR/MO/KY), using a piecewise
    Mississippi River line and the 35.0N (TN/MS) and 36.5N (TN/KY, AR/MO) parallels. Good enough to pick growth
    assumptions near the river; NOT a legal boundary - substations within a few km of it may be mislabelled."""
    river = float(np.interp(lat, _RIVER_LAT, _RIVER_LON))
    west = lon < river
    if west:
        return "Missouri" if (lat >= 36.5 or (lat >= 36.0 and lon > -90.4)) else "Arkansas"
    if lat >= 36.5:
        return "Kentucky"
    return "Mississippi" if lat < 35.0 else "Tennessee"


def case_from_grid(grid, name: str = "case", state_fn=approx_state_memphis, ei_case: dict | None = None,
                   hotspot_min_kv: float = 138.0, verbose: bool = True) -> dict:
    dc = grid.dc_inputs()
    bus_ids = dc["bus_ids"]
    n = len(bus_ids)
    bidx = dc["bus_index"]
    # ---- coordinates (bus -> substation -> lat/lon)
    sub = {s["number"]: (s["latitude"], s["longitude"]) for s in grid.substations if s["latitude"] is not None}
    lat, lon = np.full(n, np.nan), np.full(n, np.nan)
    for b in grid.buses:
        i = bidx[b["bus"]]
        ll = (b["latitude"], b["longitude"]) if b["latitude"] is not None else sub.get(b["substation"])
        if ll is not None:
            lat[i], lon[i] = ll
    have = ~np.isnan(lat)
    if have.any():
        lat[~have], lon[~have] = np.nanmean(lat), np.nanmean(lon)
    state = np.array([state_fn(a, o) for a, o in zip(lat, lon)])
    names = [b["name"] for b in grid.buses]
    kvs = np.array([b["nominal_kv"] for b in grid.buses], float)
    # a battery connects at a transmission substation bus - not at a generator step-up terminal (e.g. 18 kV "..._G_6")
    is_gen_terminal = np.array([("_G_" in nm) or (nm.endswith("_G")) for nm in names]) | (kvs < 60)
    nodes = pd.DataFrame({"bus": bus_ids, "name": names, "kv": kvs, "state": state, "lat": lat, "lon": lon, "has_coord": have,
                          "sub": [b["substation"] if b["substation"] is not None else -1 for b in grid.buses],
                          "batt_ok": ~is_gen_terminal})
    # ---- lines (x on 100 MVA base so that optimizer.Network's MW/rad = 100/x matches 1/mw_to_angle)
    keys = dc["branch_keys"]
    a = np.array([bidx[k[0]] for k in keys]); b = np.array([bidx[k[1]] for k in keys])
    x = dc["mw_to_angle"] * 100.0
    tiny = np.abs(x) < 1e-4
    x = np.where(tiny, np.where(x >= 0, 1e-4, -1e-4), x)
    rate = dc["rate_a_mva"].copy()
    rate = np.where(np.isfinite(rate) & (rate > 0), rate, 9999.0)
    if np.any(np.abs(dc["shift_rad"]) > 1e-9):
        warnings.warn(f"{int((np.abs(dc['shift_rad']) > 1e-9).sum())} phase shifters ignored in the DC model")
    lines = pd.DataFrame({"a": a, "b": b, "x": x, "rate": rate, "limit": rate, "flow_full": 0.0, "flow_reduced": 0.0})
    # ---- generators
    gens = pd.DataFrame(grid.generators)
    gens = gens[gens.online].reset_index(drop=True)
    cost = np.array([c if c is not None else [0.0, 0.0, 0.0, 0.0] for c in gens.cost_c3_c2_c1_c0], float)
    mc = cost[:, 2] + 2.0 * cost[:, 1] * 0.6 * gens.pmax_mw.to_numpy() + 0.0
    mc = np.where(np.isfinite(mc), mc, 0.0)
    fuel = gens.fuel.map(lambda f: FUEL_MAP.get(str(f).upper(), "Other" if str(f).upper() not in SKIP_FUELS else "SKIP"))
    g = pd.DataFrame({"bus": gens.bus, "id": gens.id, "fuel": fuel, "pmax": gens.pmax_mw, "pmin": gens.pmin_mw,
                      "pg": gens.setpoint_mw.fillna(0.0), "mc": mc, "iob": 0.0, "unit": "", "status": 1})
    skipped = g[g.fuel == "SKIP"].pmax.sum()
    g = g[g.fuel != "SKIP"].reset_index(drop=True)
    g["node"] = g.bus.map(bidx)
    g["state"] = nodes.state.to_numpy()[g.node]
    g["pos"] = -1
    g.loc[g.fuel.isin(["Solar", "Wind"]), "mc"] = 0.0
    load = dc["demand_mw"].astype(float)
    # ---- how much of each state's growth belongs to this case (share of the state's load it covers)
    share = {}
    if ei_case is not None:
        ref = pd.Series(ei_case["load_mw"]).groupby(ei_case["nodes"].state.to_numpy()).sum()
        mine = pd.Series(load).groupby(state).sum()
        share = {s: float(min(1.0, mine[s] / ref[s])) for s in mine.index if s in ref.index and ref[s] > 0}
    case = dict(nodes=nodes, lines=lines, gens=g, load_mw=load, boundary_mw=np.zeros(n), tie_cap_mw=np.zeros(n),
                ties=pd.DataFrame(columns=["node", "inside_bus", "outside_bus", "outside_area", "rating_mw"]),
                state_share=share, hotspot_min_kv=hotspot_min_kv, line_rating_mult=1.0,
                screen_min_mw=3.0, per_state_cap=0.6,
                meta=dict(name=name, base_load_mw=float(load.sum()), skipped_storage_mw=float(skipped),
                          states=sorted(set(state)), n_tiny_x=int(tiny.sum()), has_coordinates=bool(have.any())))
    if verbose:
        print(f"[{name}] {n} buses, {len(lines)} branches, {len(g)} generators ({skipped:.0f} MW existing storage skipped), "
              f"load {load.sum():,.0f} MW, states {sorted(set(state))}, state shares {{{', '.join(f'{k}: {v:.0%}' for k, v in share.items())}}}")
    return case
