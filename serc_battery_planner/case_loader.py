"""Parse the PowerWorld Eastern Interconnect case (PSS/E RAW v33 export) and build a
reduced SERC optimisation network.

Pipeline
--------
1. Parse buses / loads / generators / branches / transformers from the .RAW file.
2. Run a DC power flow on the FULL 78k-bus case (sparse solve) to get base-case flows.
3. Select SERC-state buses; keep >= MIN_KV_BACKBONE buses as optimisation nodes.
4. Map every lower-voltage SERC bus (with its load / generation) to its electrically
   nearest backbone node (multi-source Dijkstra on |x|).
5. Replace the rest of the Eastern Interconnect by fixed boundary injections taken from
   the full-case DC flow on tie lines (interchange held at base case).
6. Calibrate line limits so the base case is feasible in the reduced model.

Usage:  python case_loader.py <path/to/Base_Eastern_Interconnect_515GW.RAW> <sup.csv>
"""
from __future__ import annotations

import csv
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import spsolve

import config as C

BASE_MVA = 100.0
HERE = Path(__file__).parent
CACHE = HERE / "data" / "serc_reduced_case.json.gz"


# ---------------------------------------------------------------------------
# 1. RAW parsing
# ---------------------------------------------------------------------------
def _sections(lines):
    """Return {section_name: (start, end)} line ranges from the '0 / END OF X DATA' markers."""
    marks = [(i, l) for i, l in enumerate(lines) if l.strip().startswith("0 /") or l.strip().startswith("0 /END")]
    out, start = {}, 3  # first 3 lines = header (case id + 2 title lines)
    for i, l in marks:
        name = l.split("END OF")[1].split(",")[0].strip().replace(" DATA", "")
        out[name] = (start, i)
        start = i + 1
    return out


def _rows(lines, a, b):
    return csv.reader(lines[a:b], quotechar="'", skipinitialspace=True)


def parse_raw(raw_path: str) -> dict:
    t0 = time.time()
    lines = Path(raw_path).read_text(errors="ignore").split("\n")
    sec = _sections(lines)

    # areas
    areas = {}
    for r in _rows(lines, *sec["AREA"]):
        if len(r) >= 5:
            nm = r[4].strip()
            areas[int(r[0])] = C.AREA_NAME_FIX.get(nm, nm)

    # buses: I, NAME, BASKV, IDE, AREA, ZONE, OWNER, VM, VA ...
    b = [r for r in _rows(lines, *sec["BUS"]) if len(r) > 8]
    buses = pd.DataFrame({
        "bus": [int(r[0]) for r in b], "name": [r[1].strip() for r in b],
        "kv": [float(r[2]) for r in b], "ide": [int(r[3]) for r in b],
        "area": [int(r[4]) for r in b],
    })
    buses["state"] = buses["area"].map(areas)

    # loads: I, ID, STATUS, AREA, ZONE, PL, QL ...
    ld = [r for r in _rows(lines, *sec["LOAD"]) if len(r) > 6 and r[2].strip() == "1"]
    loads = pd.DataFrame({"bus": [int(r[0]) for r in ld], "pl": [float(r[5]) for r in ld]})
    loads = loads.groupby("bus", as_index=False).pl.sum()

    # generators: I, ID, PG, QG, QT, QB, VS, IREG, MBASE, ZR, ZX, RT, XT, GTAP, STAT, RMPCT, PT, PB
    g = [r for r in _rows(lines, *sec["GENERATOR"]) if len(r) > 17]
    gens = pd.DataFrame({
        "bus": [int(r[0]) for r in g], "id": [r[1].strip() for r in g],
        "pg": [float(r[2]) for r in g], "status": [int(r[14]) for r in g],
        "pmax": [float(r[16]) for r in g], "pmin": [float(r[17]) for r in g],
    })

    # branches: I,J,CKT,R,X,B,RATEA,RATEB,RATEC,GI,BI,GJ,BJ,ST,...
    br = [r for r in _rows(lines, *sec["BRANCH"]) if len(r) > 13]
    branches = pd.DataFrame({
        "i": [int(r[0]) for r in br], "j": [abs(int(r[1])) for r in br],
        "x": [float(r[4]) for r in br], "rate": [float(r[6]) for r in br],
        "status": [int(r[13]) for r in br],
    })

    # transformers: 4 lines per 2-winding record (5 for 3-winding; none in this case)
    xf_rows, i = [], sec["TRANSFORMER"][0]
    end = sec["TRANSFORMER"][1]
    while i < end:
        l1 = next(csv.reader([lines[i]], quotechar="'", skipinitialspace=True))
        k = int(l1[2])
        step = 5 if k != 0 else 4
        if k == 0:
            cz = int(l1[5])
            l2 = [float(x) for x in lines[i + 1].split(",")[:3]]
            l3 = [float(x) for x in lines[i + 2].split(",")]
            x = l2[1]
            if cz == 2:   # pu on winding base -> system base
                x = x * BASE_MVA / l2[2]
            xf_rows.append((int(l1[0]), int(l1[1]), x, l3[3], int(l1[11])))
        i += step
    xf = pd.DataFrame(xf_rows, columns=["i", "j", "x", "rate", "status"])
    print(f"  parsed RAW in {time.time()-t0:.1f}s: {len(buses)} buses, {len(loads)} loads, "
          f"{len(gens)} gens, {len(branches)} lines, {len(xf)} xfmrs")
    return dict(buses=buses, loads=loads, gens=gens, branches=branches, xfmrs=xf, areas=areas)


def attach_gen_attributes(gens: pd.DataFrame, sup_csv: str) -> pd.DataFrame:
    """Join fuel / heat-rate data from the sidecar CSV and compute marginal cost."""
    rows = list(csv.reader(Path(sup_csv).read_text().split("\n")[2:]))
    sup = pd.DataFrame([r[:7] for r in rows if len(r) >= 7],
                       columns=["bus", "id", "fuel", "unit", "iob", "ioc", "parfac"])
    sup["bus"] = sup["bus"].astype(int)
    sup["id"] = sup["id"].str.strip()
    sup["iob"] = sup["iob"].astype(float)
    gens = gens.merge(sup[["bus", "id", "fuel", "unit", "iob"]], on=["bus", "id"], how="left")
    gens["fuel"] = gens["fuel"].fillna("Unknown")
    return gens


def marginal_cost(gens: pd.DataFrame, fuel_price=None) -> np.ndarray:
    """$/MWh = fuel_price * heat_rate + VOM. Heat rate from the case (IOB, MMBtu/MWh) when plausible."""
    fp = dict(C.FUEL_PRICE)
    if fuel_price:
        fp.update(fuel_price)
    mc = np.zeros(len(gens))
    for k, (fuel, iob) in enumerate(zip(gens["fuel"], gens["iob"])):
        if fuel in ("Wind", "Solar"):
            mc[k] = 0.0
        elif fuel == "Hydro":
            mc[k] = C.VOM["Hydro"]
        else:
            hr = iob if (isinstance(iob, float) and 6.0 <= iob <= 20.0) else C.DEFAULT_HEAT_RATE.get(fuel, 11.0)
            mc[k] = fp.get(fuel, 8.0) * hr + C.VOM.get(fuel, 5.0)
    return mc


# ---------------------------------------------------------------------------
# 2. DC power flow helpers
# ---------------------------------------------------------------------------
def _clamp_x(x):
    x = np.asarray(x, float).copy()
    small = np.abs(x) < 1e-4
    x[small] = np.where(x[small] >= 0, 1e-4, -1e-4)
    return x


def dc_flow(n, fb, tb, x, p_inj_mw, slack=None):
    """Solve DC power flow on a graph with n nodes. Returns (theta, flow_MW, slack). Handles islands:
    nodes outside the slack's component get theta=0."""
    b = 1.0 / _clamp_x(x)
    A = sp.coo_matrix((np.r_[np.ones(len(fb)), -np.ones(len(fb))],
                       (np.r_[np.arange(len(fb)), np.arange(len(fb))], np.r_[fb, tb])), shape=(len(fb), n)).tocsr()
    B = (A.T @ sp.diags(b) @ A).tocsc()
    ncomp, lab = connected_components(B != 0, directed=False)
    if slack is None:
        slack = int(np.where(lab == np.argmax(np.bincount(lab)))[0][0])
    comp = lab == lab[slack]
    idx = np.where(comp)[0]
    keep = idx[idx != slack]
    p = p_inj_mw / BASE_MVA
    p = p.copy()
    # remove the mismatch inside this component proportionally to |injection| (spreads losses)
    mis = p[comp].sum()
    w = np.abs(p[comp])
    p[comp] -= mis * w / w.sum()
    theta = np.zeros(n)
    Bk = B[keep][:, keep]
    theta[keep] = spsolve(Bk.tocsc(), p[keep])
    flow = b * (theta[fb] - theta[tb]) * BASE_MVA
    return theta, flow, slack


# ---------------------------------------------------------------------------
# 3-6. Reduction
# ---------------------------------------------------------------------------
def build_reduced_case(raw_path: str, sup_csv: str, states=None, min_kv=None, out=CACHE) -> dict:
    states = states or C.SERC_STATES
    min_kv = min_kv or C.MIN_KV_BACKBONE
    d = parse_raw(raw_path)
    buses, loads, gens = d["buses"], d["loads"], attach_gen_attributes(d["gens"], sup_csv)

    # --- unified branch list (lines + transformers), in service, valid buses
    br = pd.concat([d["branches"], d["xfmrs"]], ignore_index=True)
    br = br[br.status == 1].reset_index(drop=True)
    bus_ids = buses["bus"].to_numpy()
    pos = pd.Series(np.arange(len(bus_ids)), index=bus_ids)
    br = br[br.i.isin(pos.index) & br.j.isin(pos.index)].reset_index(drop=True)
    br["fi"], br["ti"] = pos[br.i].to_numpy(), pos[br.j].to_numpy()
    br = br[br.fi != br.ti].reset_index(drop=True)
    br["x"] = _clamp_x(br.x)
    nb = len(buses)

    # --- full-case injections (MW)
    gin = gens[gens.status == 1].copy()
    p = np.zeros(nb)
    np.add.at(p, pos[gin.bus].to_numpy(), gin.pg.to_numpy())
    np.add.at(p, pos[loads.bus].to_numpy(), -loads.pl.to_numpy())

    print("  full-case DC power flow ...")
    t0 = time.time()
    theta, flow_full, slack = dc_flow(nb, br.fi.to_numpy(), br.ti.to_numpy(), br.x.to_numpy(), p)
    print(f"    solved in {time.time()-t0:.1f}s")
    br["flow_full"] = flow_full

    # --- region + backbone
    in_region = buses.state.isin(states).to_numpy()
    kv = buses.kv.to_numpy()
    is_bb = in_region & (kv >= min_kv)
    # backbone connectivity (branches between backbone buses)
    both_bb = is_bb[br.fi] & is_bb[br.ti]
    bbr = br[both_bb].reset_index(drop=True)
    g_bb = sp.coo_matrix((np.ones(len(bbr)), (bbr.fi, bbr.ti)), shape=(nb, nb))
    ncomp, lab = connected_components(g_bb, directed=False)
    bb_idx = np.where(is_bb)[0]
    main = np.argmax(np.bincount(lab[bb_idx]))
    is_bb &= (lab == main)
    bb_idx = np.where(is_bb)[0]
    print(f"  backbone nodes (>= {min_kv:.0f} kV, SERC states, main component): {len(bb_idx)}")

    # --- map every region bus to nearest backbone node (|x| shortest path within region)
    reg_idx = np.where(in_region)[0]
    sub = br[in_region[br.fi] & in_region[br.ti]]
    w = np.abs(sub.x.to_numpy()) + 1e-6
    G = sp.coo_matrix((np.r_[w, w], (np.r_[sub.fi, sub.ti], np.r_[sub.ti, sub.fi])), shape=(nb, nb)).tocsr()
    dist, pred, src = dijkstra(G, directed=False, indices=bb_idx, min_only=True, return_predecessors=True)
    node_of = np.full(nb, -1)
    bb_pos = pd.Series(np.arange(len(bb_idx)), index=bb_idx)
    ok = (src >= 0) & in_region
    node_of[ok] = bb_pos[src[ok]].to_numpy()
    node_of[bb_idx] = np.arange(len(bb_idx))
    unmapped = in_region & (node_of < 0)
    print(f"  region buses: {in_region.sum()}, mapped: {(node_of >= 0).sum()}, unmapped(dropped): {unmapped.sum()}")

    # --- nodes table
    nodes = buses.iloc[bb_idx][["bus", "name", "kv", "state"]].reset_index(drop=True)
    N = len(nodes)

    # --- loads / gens mapped to nodes
    ld = loads.copy()
    ld["pos"] = pos[ld.bus].to_numpy()
    ld["node"] = node_of[ld.pos]
    dropped_load = ld[(ld.node < 0) & in_region[ld.pos]].pl.sum()
    ld = ld[ld.node >= 0]
    load_mw = np.zeros(N)
    np.add.at(load_mw, ld.node.to_numpy(), ld.pl.to_numpy())

    gens["pos"] = pos[gens.bus].to_numpy()
    gens["node"] = node_of[gens.pos]
    dropped_gen = gens[(gens.node < 0) & in_region[gens.pos] & (gens.status == 1)].pmax.sum()
    gens_r = gens[(gens.node >= 0) & (gens.status == 1)].reset_index(drop=True)
    gens_r["state"] = nodes.state.to_numpy()[gens_r.node]
    gens_r["mc"] = marginal_cost(gens_r)

    # --- boundary injections from full-case DC flow on tie branches
    tie = in_region[br.fi] ^ in_region[br.ti]
    bi = np.zeros(N)
    t = br[tie]
    fi, ti, fl = t.fi.to_numpy(), t.ti.to_numpy(), t.flow_full.to_numpy()
    fi_in = in_region[fi]
    inside = np.where(fi_in, fi, ti)
    f_out = np.where(fi_in, fl, -fl)                 # MW leaving the region through the tie
    nd = node_of[inside]
    m = nd >= 0
    np.add.at(bi, nd[m], -f_out[m])                  # inflow to region = -outflow
    # --- keep the interconnections themselves: one record per tie branch (thermal capacity + neighbour)
    outside = np.where(fi_in, ti, fi)
    area_names = buses.state.to_numpy()
    ties = pd.DataFrame({
        "node": nd, "inside_bus": buses.bus.to_numpy()[inside], "outside_bus": buses.bus.to_numpy()[outside],
        "outside_area": area_names[outside], "outside_kv": kv[outside], "rating_mw": t.rate.to_numpy(),
        "base_flow_out_mw": f_out})
    ties = ties[ties.node >= 0].reset_index(drop=True)
    tie_cap = np.zeros(N)
    np.add.at(tie_cap, ties.node.to_numpy(), ties.rating_mw.to_numpy())
    print(f"  interconnections kept: {len(ties)} tie branches at {(tie_cap>0).sum()} nodes, "
          f"total thermal capacity {ties.rating_mw.sum():,.0f} MW, neighbours: {ties.outside_area.nunique()} areas")
    print(f"  net boundary import into region (MW): {bi.sum():.0f}  (|sum of ties|: {np.abs(bi).sum():.0f})")

    # --- reduced branches (merge parallels)
    nb_pos = pd.Series(np.arange(N), index=bb_idx)
    rb = bbr[is_bb[bbr.fi] & is_bb[bbr.ti]].copy()
    rb["a"], rb["b"] = nb_pos[rb.fi].to_numpy(), nb_pos[rb.ti].to_numpy()
    lo, hi = np.minimum(rb.a, rb.b), np.maximum(rb.a, rb.b)
    sign = np.where(rb.a <= rb.b, 1.0, -1.0)
    rb["lo"], rb["hi"] = lo, hi
    rb["bsus"] = 1.0 / rb.x
    rb["flow_oriented"] = rb.flow_full * sign
    rb = rb[rb.lo != rb.hi]
    mg = rb.groupby(["lo", "hi"], as_index=False).agg(bsus=("bsus", "sum"), rate=("rate", "sum"), flow_full=("flow_oriented", "sum"))
    mg["x"] = 1.0 / mg.bsus
    lines = mg.rename(columns={"lo": "a", "hi": "b"})[["a", "b", "x", "rate", "flow_full"]].reset_index(drop=True)
    lines["rate"] = lines.rate.replace(0, np.nan).fillna(lines.rate.median())

    # --- base dispatch (scaled so supply = demand incl. boundary) for calibration of limits
    pg_node = np.zeros(N)
    np.add.at(pg_node, gens_r.node.to_numpy(), gens_r.pg.to_numpy())
    inj = pg_node - load_mw + bi
    _, f_red, _ = dc_flow(N, lines.a.to_numpy(), lines.b.to_numpy(), lines.x.to_numpy(), inj, slack=0)
    lines["flow_reduced"] = f_red
    corr = np.corrcoef(lines.flow_full, f_red)[0, 1]
    mae = np.mean(np.abs(lines.flow_full - f_red))
    print(f"  reduction quality (base flows, reduced vs full DC PF): corr={corr:.3f}, MAE={mae:.0f} MW over {len(lines)} lines")
    lines["limit"] = np.maximum(lines.rate, 1.05 * np.abs(f_red))
    n_grand = int((lines.limit > lines.rate + 1e-6).sum())
    print(f"  lines whose limit was raised to grandfather base-case flow: {n_grand}/{len(lines)}")

    res = dict(nodes=nodes, lines=lines, gens=gens_r, load_mw=load_mw, boundary_mw=bi, ties=ties, tie_cap_mw=tie_cap,
               meta=dict(states=states, min_kv=min_kv, corr=corr, mae=mae, n_grandfathered=n_grand,
                         dropped_load_mw=float(dropped_load), dropped_gen_mw=float(dropped_gen),
                         base_load_mw=float(load_mw.sum()), slack_full=int(slack)))
    if out:
        Path(out).parent.mkdir(exist_ok=True)
        save_case(res, out)
        print(f"  saved {out}")
    return res


# ---------------------------------------------------------------------------
# Portable case files: gzip-compressed JSON (no pickled pandas/numpy objects), so a case built with one
# pandas/numpy version loads on any other (e.g. the older versions that Python 3.9 can install).
# ---------------------------------------------------------------------------
def _enc(o):
    import gzip  # noqa: F401
    if isinstance(o, pd.DataFrame):
        return {"__df__": {str(c): _enc(o[c].tolist()) for c in o.columns}, "__cols__": [str(c) for c in o.columns]}
    if isinstance(o, np.ndarray):
        return {"__nd__": _enc(o.tolist()), "dtype": str(o.dtype)}
    if isinstance(o, dict):
        return {str(k): _enc(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_enc(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    return o


def _dec(o):
    if isinstance(o, dict):
        if "__df__" in o:
            return pd.DataFrame({c: _dec(o["__df__"][c]) for c in o["__cols__"]}, columns=o["__cols__"])
        if "__nd__" in o:
            return np.array(_dec(o["__nd__"]), dtype=o["dtype"] if o["dtype"] != "object" else object)
        return {k: _dec(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_dec(v) for v in o]
    return o


def save_case(case: dict, path) -> None:
    import gzip
    import json
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(_enc(case), f, allow_nan=True)


def _enc(o):
    """Recursively turn DataFrames / numpy objects into plain JSON-able data (portable across pandas/numpy versions)."""
    if isinstance(o, pd.DataFrame):
        return {"__df__": {str(c): _enc(o[c].to_numpy()) for c in o.columns}}
    if isinstance(o, np.ndarray):
        return {"__nd__": [_enc(x) for x in o.tolist()] if o.dtype == object else o.tolist(), "dtype": str(o.dtype) if o.dtype.kind in "fiub" else "str"}
    if isinstance(o, dict):
        return {str(k): _enc(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_enc(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    return o


def _dec(o):
    if isinstance(o, dict):
        if "__df__" in o:
            return pd.DataFrame({c: _dec(v) for c, v in o["__df__"].items()})
        if "__nd__" in o:
            return np.array(o["__nd__"], dtype=None if o["dtype"] == "str" else o["dtype"]) if o["dtype"] != "str" else np.array(o["__nd__"])
        return {k: _dec(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_dec(v) for v in o]
    return o


def save_case(case: dict, path) -> None:
    import gzip
    import json
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(_enc(case), f, allow_nan=True)


def load_case(path=CACHE) -> dict:
    """Load a case saved by save_case (gzipped JSON). Falls back to an old .pkl next to it if present."""
    import gzip
    import json
    path = Path(path)
    if path.exists():
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return _dec(json.load(f))
    legacy = path.with_name(path.name.replace(".json.gz", ".pkl"))
    if legacy.exists():
        with open(legacy, "rb") as f:
            return pickle.load(f)
    raise FileNotFoundError(f"{path} not found. Rebuild with: python run_pipeline.py --rebuild-case RAW SUP_CSV "
                            "(serc) or grid_adapter.case_from_grid (other cases)")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    build_reduced_case(sys.argv[1], sys.argv[2])
