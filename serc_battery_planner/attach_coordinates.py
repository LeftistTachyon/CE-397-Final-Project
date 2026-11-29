"""Attach substation coordinates (exported from PowerWorld) to a saved case so the website can draw it on a map.

The Eastern-Interconnect case files (.RAW/.m/.csv) carry NO coordinates; they live inside the .pwb/.pwd, readable only by
PowerWorld. Export them once (see README "Getting coordinates for the full SERC map"), then:

    # Option A - one CSV with a row per bus:      BusNum, Latitude, Longitude
    python attach_coordinates.py --case serc --bus-csv bus_coords.csv
    # Option B - bus->substation table + substation table (what a PowerWorld AUX export gives you)
    python attach_coordinates.py --case serc --bus-csv bus_sub.csv --sub-csv substations.csv
    # Option C - the AUX itself (or a ZIP containing it); only its Bus and Substation tables are read
    python attach_coordinates.py --case serc --aux Base_Eastern.aux

Column names are matched loosely (BusNum/Number/Bus, SubNum/SubNumber, Latitude/Lat, Longitude/Lon/Long). Buses without a
coordinate inherit the average of their electrical neighbours, then the state centre; those nodes are flagged has_coord=False.
A backup of the original case file is kept next to it.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import case_loader as CL
import config as C

ALIASES = {"bus": ["busnum", "bus", "number", "busnumber", "bus number"], "sub": ["subnum", "subnumber", "sub", "substation", "sub num"],
           "lat": ["latitude", "lat", "substation latitude"], "lon": ["longitude", "lon", "long", "lng", "substation longitude"]}


def _pick(df: pd.DataFrame, key: str, required=True):
    cols = {c.strip().lower(): c for c in df.columns}
    for a in ALIASES[key]:
        if a in cols:
            return cols[a]
    if required:
        raise ValueError(f"No '{key}' column found; columns are {list(df.columns)}")
    return None


def read_tables(bus_csv=None, sub_csv=None, aux=None) -> pd.DataFrame:
    """Return DataFrame[bus, lat, lon] from CSVs or from an AUX/ZIP."""
    if aux:
        import powerworld_aux as P
        data, _ = P._read_case(Path(aux), None)
        P._TABLES = set(P._TABLES)                      # only bus + substation tables are needed
        tabs = {"bus": [], "substation": []}
        for kind, rows in P._blocks(P._decode(data)):
            if kind in tabs:
                tabs[kind].extend(rows)
        bus = pd.DataFrame(tabs["bus"]); sub = pd.DataFrame(tabs["substation"])
    else:
        bus = pd.read_csv(bus_csv); sub = pd.read_csv(sub_csv) if sub_csv else None
    cb = _pick(bus, "bus")
    cla, clo = _pick(bus, "lat", False), _pick(bus, "lon", False)
    out = pd.DataFrame({"bus": pd.to_numeric(bus[cb], errors="coerce")})
    if cla and clo:
        out["lat"] = pd.to_numeric(bus[cla], errors="coerce"); out["lon"] = pd.to_numeric(bus[clo], errors="coerce")
    else:
        out["lat"], out["lon"] = np.nan, np.nan
    if sub is not None and len(sub):
        cs_b = _pick(bus, "sub", False)
        cs = _pick(sub, "sub", False) or next((c for c in sub.columns if c.strip().lower() == "number"), None)
        if cs is None:
            raise ValueError(f"No substation-number column in the substation table; columns are {list(sub.columns)}")
        csla, cslo = _pick(sub, "lat"), _pick(sub, "lon")
        if cs_b is None:
            raise ValueError("Bus table needs a SubNum column to join with the substation table")
        m = pd.DataFrame({"sub": pd.to_numeric(sub[cs], errors="coerce"), "slat": pd.to_numeric(sub[csla], errors="coerce"),
                          "slon": pd.to_numeric(sub[cslo], errors="coerce")}).dropna()
        j = pd.DataFrame({"bus": out.bus, "sub": pd.to_numeric(bus[cs_b], errors="coerce")}).merge(m, on="sub", how="left")
        out["lat"] = out.lat.fillna(j.slat); out["lon"] = out.lon.fillna(j.slon)
    out = out.dropna(subset=["bus"]).drop_duplicates("bus")
    out["bus"] = out.bus.astype(int)
    return out


def attach(case: dict, coords: pd.DataFrame) -> dict:
    nodes = case["nodes"].copy()
    c = coords.set_index("bus")
    lat = np.array(nodes.bus.map(c.lat), dtype=float); lon = np.array(nodes.bus.map(c.lon), dtype=float)
    ok = np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) > 1) & (np.abs(lon) > 1)
    lat[~ok], lon[~ok] = np.nan, np.nan
    n_direct = int(ok.sum())
    lines = case["lines"]
    a, b = lines.a.to_numpy(), lines.b.to_numpy()
    for _ in range(6):                                   # neighbours inherit the mean of located neighbours
        miss = np.isnan(lat)
        if not miss.any():
            break
        sl, so, cnt = np.zeros(len(nodes)), np.zeros(len(nodes)), np.zeros(len(nodes))
        for x, y in ((a, b), (b, a)):
            good = ~np.isnan(lat[y])
            np.add.at(sl, x[good], lat[y][good]); np.add.at(so, x[good], lon[y][good]); np.add.at(cnt, x[good], 1)
        fill = miss & (cnt > 0)
        lat[fill], lon[fill] = sl[fill] / cnt[fill], so[fill] / cnt[fill]
    for i in np.where(np.isnan(lat))[0]:                 # last resort: centre of the state
        la, lo = C.STATE_CENTROID.get(nodes.state.iloc[i], (36.0, -85.0)); lat[i], lon[i] = la, lo
    nodes["lat"], nodes["lon"], nodes["has_coord"] = lat, lon, ok
    out = dict(case); out["nodes"] = nodes
    out.setdefault("meta", {})["has_coordinates"] = True
    out["meta"]["coordinates_direct"] = n_direct
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", default="serc", choices=["serc", "memphis"])
    ap.add_argument("--bus-csv"); ap.add_argument("--sub-csv"); ap.add_argument("--aux")
    ap.add_argument("--data-dir", default=str(Path(__file__).parent / "data"))
    ap.add_argument("--force", action="store_true", help="save even if fewer than half of the nodes matched")
    a = ap.parse_args()
    if not (a.bus_csv or a.aux):
        ap.error("give --bus-csv or --aux")
    path = Path(a.data_dir) / ("serc_reduced_case.json.gz" if a.case == "serc" else f"{a.case}_case.json.gz")
    case = CL.load_case(path)
    try:
        new = attach(case, read_tables(a.bus_csv, a.sub_csv, a.aux))
    except (ValueError, KeyError, OSError) as exc:
        ap.error(f"could not read the coordinate export: {exc}")
    n = new["nodes"]
    if n.has_coord.mean() < 0.5 and not a.force:
        ap.error(f"only {int(n.has_coord.sum())}/{len(n)} nodes matched your export, so nothing was saved. Check that the bus numbers "
                 "are the RAW/PowerWorld bus numbers of this case (or pass --force).")
    shutil.copy(path, str(path) + ".bak")
    CL.save_case(new, path)
    print(f"{path.name}: {int(n.has_coord.sum())}/{len(n)} nodes have real coordinates; the rest were interpolated. "
          f"lat {n.lat.min():.2f}..{n.lat.max():.2f}, lon {n.lon.min():.2f}..{n.lon.max():.2f}. Backup: {path.name}.bak")


if __name__ == "__main__":
    main()
