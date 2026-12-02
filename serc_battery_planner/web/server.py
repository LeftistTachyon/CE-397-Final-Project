"""Battery siting website - zero-dependency server (Python standard library only).

    python web/server.py [--port 8000]      then open http://localhost:8000

GET  /               the single-page app (map + parameter form)
GET  /api/meta       case geometry (substations, lines) + option lists
POST /api/run        JSON parameters -> optimiser -> JSON results (sites, line loading, economics)

Runs the SAME model as the CLI (optimizer.py / siting.py) on the Memphis-area case loaded through your
powerworld_aux loader (see grid_adapter.py). One solve at a time (a lock serialises requests); identical
requests are cached.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import threading
import time
import traceback
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import case_loader as CL    # noqa: E402
import config as C          # noqa: E402
import demand as D          # noqa: E402
import eia930 as EIA         # noqa: E402
import optimizer as O       # noqa: E402
import siting as S          # noqa: E402
import weather as W         # noqa: E402
import weather_data as WD   # noqa: E402

LOCK = threading.Lock()
CACHE: dict[str, dict] = {}
CASES: dict[str, dict] = {}

PRESETS = {   # growth presets: (organic multiplier, large-load multiplier)
    "Low": (0.5, 0.5), "Base": (1.0, 1.0), "High": (1.4, 1.6), "Data-center surge (x3)": (1.4, 3.0),
}


DATA_DIR = ROOT / "data"
CASE_FILES = {   # name -> (label, file, default total MW, default per-site MW, seconds per run at 3h / 2h / 1h resolution)
    "memphis": ("Memphis area (993 buses, 11 GW)", "memphis_case.json.gz", 1500, 300, (10, 12, 25)),
    "serc": ("Southeast / SERC region (12 states, 200 GW)", "serc_reduced_case.json.gz", 3000, 500, (60, 150, 300)),
    # finer network detail for the same region: same demand, generators and ties, more nodes and lines (built by build_detail_cases.py)
    "serc_138": ("Southeast / SERC with 138 kV (11,664 nodes)", "serc_138_case.json.gz", 3000, 500, (300, 300, 300)),
    "serc_69": ("Southeast / SERC full network, 69 kV (26,631 nodes)", "serc_69_case.json.gz", 3000, 500, (3600, 3600, 3600)),
}
# network-detail filter: levels of one region, coarsest first. Variants are not separate cases in the Case list; the page's
# "Network detail" selector switches between them. Weather and demand data are the family's (the bundle is keyed "serc").
DETAIL = {"serc": [("serc", 230, "230 kV and up: backbone"), ("serc_138", 138, "138 kV and up"), ("serc_69", 69, "69 kV and up: full network")]}
FAMILY = {v[0]: fam for fam, lv in DETAIL.items() for v in lv}
class RunRefused(Exception):
    """A run the server will not start (shown to the user as a message, not an error)."""


# The full 69 kV network (26,631 nodes) can be viewed, but a study on it takes about an hour and 2 GB or more, so Run is off unless
# the server is started with ALLOW_FULL_DETAIL_RUNS=1.
VIEW_ONLY = set() if os.environ.get("ALLOW_FULL_DETAIL_RUNS") == "1" else {"serc_69"}
FAST_ONLY = {"serc_138", "serc_69"}          # finer levels run at the fast 3-hour resolution only (time and memory)
DEFAULT_MIN_KV = {"memphis": 138, "serc": 230, "serc_138": 230, "serc_69": 230}   # lines the map draws at first


def get_case(name: str) -> dict:
    if name not in CASE_FILES:
        raise ValueError(f"unknown case {name!r}")
    if name not in CASES:
        CASES[name] = CL.load_case(DATA_DIR / CASE_FILES[name][1])
    return CASES[name]


def has_map(case: dict) -> bool:
    n = case["nodes"]
    return "lat" in n.columns and bool(n.get("has_coord", n.lat.notna() if "lat" in n.columns else False).any())


def ll(nodes, i):
    """(lat, lon) of node i, or (None, None) if the case has no coordinates."""
    if "lat" not in nodes.columns:
        return None, None
    return float(nodes.lat.iloc[i]), float(nodes.lon.iloc[i])


def clamp(v, lo, hi, default):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    return min(max(v, lo), hi)


def meta(case_name="memphis") -> dict:
    case = get_case(case_name)
    n, ln = case["nodes"], case["lines"]
    mapped = has_map(case)
    lat = n.lat.to_numpy() if mapped else np.zeros(len(n))
    lon = n.lon.to_numpy() if mapped else np.zeros(len(n))
    label, _, tmw, cap, eta = CASE_FILES[case_name]
    return dict(
        case=case_name, has_map=mapped, label=label, defaults=dict(total_mw=tmw, site_cap_mw=cap), eta_seconds=list(eta),
        cases=[dict(name=k, label=v[0]) for k, v in CASE_FILES.items() if (DATA_DIR / v[1]).exists() and k not in FAMILY.keys() - set(DETAIL)],
        family=FAMILY.get(case_name, case_name), fast_only=case_name in FAST_ONLY, view_only=case_name in VIEW_ONLY, default_min_kv=DEFAULT_MIN_KV.get(case_name, 138),
        detail_levels=[dict(name=n, min_kv=kv, label=f"{lab} ({len(get_case(n)['nodes']):,} nodes)") for n, kv, lab in
                       DETAIL.get(FAMILY.get(case_name, case_name), []) if (DATA_DIR / CASE_FILES[n][1]).exists()],
        bounds=[float(lat.min()), float(lon.min()), float(lat.max()), float(lon.max())],
        direct_coord_share=float(n["has_coord"].mean()) if "has_coord" in n.columns else 1.0,
        state_labels=[dict(state=st, lat=C.STATE_CENTROID[st][0], lon=C.STATE_CENTROID[st][1]) for st in sorted(set(n.state))
                      if mapped and st in C.STATE_CENTROID and lat.min() - 0.3 <= C.STATE_CENTROID[st][0] <= lat.max() + 0.3
                      and lon.min() - 0.3 <= C.STATE_CENTROID[st][1] <= lon.max() + 0.3],
        nodes=[dict(i=int(i), bus=int(b), name=str(nm).strip(), kv=float(k), state=str(s), lat=float(a), lon=float(o),
                    load=float(l)) for i, (b, nm, k, s, a, o, l) in
               enumerate(zip(n.bus, n.name, n.kv, n.state, lat, lon, case["load_mw"]))],
        lines=dict(a=ln.a.astype(int).tolist(), b=ln.b.astype(int).tolist(), limit=[round(float(x), 1) for x in ln.limit]),
        battery_types={k: dict(v) for k, v in C.BATTERY_TYPES.items()},
        battery_palettes={k: S.palette_info(k) for k in C.BATTERY_PALETTES}, optimal_default=C.OPTIMAL_ALL,
        growth_presets=list(PRESETS), stress=list(W.STRESS), years=list(range(2026, 2036)),
        base_load_mw=float(case["load_mw"].sum()), states=sorted(set(n.state)),
        eia930=EIA.web_options(WD.last_full_year()),
        weather=weather_meta(case, FAMILY.get(case_name, case_name), mapped),
    )


DEFAULT_EVENTS = ("elliott2022", "heat2012")     # ticked by default: one cold and one hot event keeps the run fast


def weather_meta(case: dict, case_name: str, mapped: bool) -> dict:
    """What the page needs for the "real past weather" option: the bundled events for this case and their sources.
    Everything comes from files in data/weather_events; nothing is downloaded."""
    if not (mapped and WD.bundle_available(case_name)):
        return dict(available=False, events=[], not_modelled=[])
    src = WD.BundleSource(case_name, case)
    m = src.meta
    n = int(C.WEATHER["design_spell_days"])
    design = {k: [str(d.date()), str((d + np.timedelta64(n - 1, "D")).date())] for k, d in src.spells().items()}
    named = WD.named_events()
    skipped = [dict(name=r.name, start=str(r.start.date()), end=str(r.end.date()), source=str(r.source), note=str(r.note))
               for r in named[~named.modelled].itertuples()]
    events = [dict(e, default=e["id"] in DEFAULT_EVENTS) for e in src.events()]
    sev = WD.severity_scenarios(src.record(), src.events())
    return dict(available=True, events=events, severity=sev, not_modelled=skipped, design=design, design_year=m["design_year"],
                points=int(len(src.cells["lat"])), res=float(m["res"]), km=int(round(m["res"] * 111)), ref=m["ref"],
                record=list(src.record_years), source=m["source"], dataset=m.get("dataset"), fetched=m.get("fetched"))


def weather_profiles(params: dict, case: dict, case_name: str, step_h: int):
    """(profiles, info) from the bundled real past weather if the request asks for it, else (None, None)."""
    mode = params.get("weather_mode")
    if mode == "severity":
        lv = params.get("wx_max_level")
        return WD.bundled_profiles(case, case_name, step_h=step_h, severity=True,
                                   max_level=None if lv in (None, "") else int(clamp(lv, 1, 9, 9)),
                                   line_ratings=bool(params.get("wx_line_ratings", True)))
    if mode != "events":
        return None, None
    ev = params.get("wx_event_days")
    ids = params.get("wx_events")
    ids = [str(x)[:40] for x in ids][:12] if isinstance(ids, list) else None
    return WD.bundled_profiles(case, case_name, events=ids, step_h=step_h,
                               event_days=None if ev in (None, "") else clamp(ev, 0.01, 30, None),
                               line_ratings=bool(params.get("wx_line_ratings", True)))


def weather_effect(case: dict, scen, inp, wx_info: dict, reference_profiles=None) -> None:
    """Add to wx_info what the real weather changed in the model inputs, against the built-in stylised days:
    solar and wind energy available, peak demand and thermal capacity. Shown on the page so a user can see the
    weather is in the model even when the battery answer does not move."""
    stock = O.build_inputs(case, replace(scen, seasons=("summer", "winter", "shoulder")),
                           reference_profiles)
    day = np.array([p[0] for p in inp.periods])
    sday = np.array([p[0] for p in stock.periods])
    fuel = inp.gens.fuel.to_numpy()
    sfuel = stock.gens.fuel.to_numpy()
    therm, stherm = np.isin(fuel, ["Natural Gas", "Coal"]), np.isin(sfuel, ["Natural Gas", "Coal"])
    for k, d in wx_info["days"].items():
        base = d["base"]
        m, sm = day == k, sday == base
        for name, f in (("solar", "Solar"), ("wind", "Wind")):
            a, b = inp.pmax[m][:, fuel == f].sum(), stock.pmax[sm][:, sfuel == f].sum()
            d[name + "_vs_builtin"] = round(float(a / b), 3) if b > 1e-6 else None
        d["peak_demand_gw"] = round(float(inp.load[m].sum(axis=1).max()) / 1e3, 2)
        d["builtin_peak_demand_gw"] = round(float(stock.load[sm].sum(axis=1).max()) / 1e3, 2)
        d["thermal_gw"] = round(float(inp.pmax[m][:, therm].sum(axis=1).min()) / 1e3, 2)
        d["builtin_thermal_gw"] = round(float(stock.pmax[sm][:, stherm].sum(axis=1).min()) / 1e3, 2)


def run(params: dict) -> dict:
    case_name = params.get("case", "memphis")
    if case_name not in CASE_FILES:
        case_name = "memphis"
    if case_name in VIEW_ONLY:
        raise RunRefused("The full 69 kV network is view-only here: a study on it takes about an hour and several GB of memory. "
                         "Choose 138 kV or 230 kV detail to run the optimisation (or start the server with ALLOW_FULL_DETAIL_RUNS=1).")
    case = get_case(case_name)
    year = int(clamp(params.get("year"), 2026, 2035, 2035))
    gm, lm = PRESETS.get(params.get("growth", "Base"), PRESETS["Base"])
    if params.get("large_load_mult") is not None:                     # explicit slider overrides the preset
        lm = clamp(params["large_load_mult"], 0, 8, lm)
    btype = params.get("battery_type", "Li-ion LFP 4h")
    if btype not in C.BATTERY_TYPES and btype not in C.BATTERY_PALETTES:
        btype = "Li-ion LFP 4h"
    spec, techs = S.resolve_battery(btype)        # techs = technologies the optimizer may pick from at each site, or None
    stress = params.get("stress", "Normal weather")
    if stress not in W.STRESS:
        stress = "Normal weather"
    step_h = int(clamp(params.get("step_h"), 1, 3, 2))
    if case_name in FAST_ONLY:
        step_h = 3                                   # finer network detail: the fast resolution only
    profiles, wx_info = weather_profiles(params, case, FAMILY.get(case_name, case_name), step_h)   # bundled real past weather replaces the stylised days
    if profiles is not None:
        stress = "Normal weather"
    demand_source = params.get("demand_source", "builtin")
    demand_info = dict(source="Built-in")
    reference_profiles = None
    if demand_source == "eia930":
        historical_year = (params["eia_year"] if "eia_year" in params else
                           EIA.web_options(WD.last_full_year())["default_year"])
        if type(historical_year) is not int or not 2019 <= historical_year <= WD.last_full_year():
            raise EIA.EIAError(f"EIA historical year must be from 2019 to {WD.last_full_year()}.")
        offset = wx_info["utc_offset_h"] if wx_info else WD.std_offset_hours(WD.case_centre(case)[1])
        shapes, demand_info = EIA.organic_load_shapes(
            FAMILY.get(case_name, case_name), sorted(set(case["nodes"].state)), historical_year, offset, EIA.api_key(),
        )
        reference_profiles = EIA.attach_shapes(W.build_profiles(stress), shapes, step_h)
        profiles = (reference_profiles if profiles is None else
                    EIA.attach_shapes(profiles, shapes, step_h))
    elif demand_source != "builtin":
        raise EIA.EIAError("Demand source must be builtin or eia930.")
    scen = O.Scenario(
        year=year, growth_mult=gm, large_load_mult=lm, stress=stress, step_h=step_h,
        seasons=tuple(profiles) if profiles is not None else ("summer", "winter", "shoulder"),
        congestion_value=clamp(params.get("congestion_value"), 50, 3000, 500),
        voll=clamp(params.get("voll"), 500, 50000, 5000),
        coal_retire_mult=clamp(params.get("coal_retire_mult"), 0, 3, 1.0),
        solar_mult=clamp(params.get("solar_mult"), 0, 3, 1.0),
        tx_growth=clamp(params.get("tx_growth_pct"), 0, 8, 3.0) / 100.0,
        fuel_price={"Natural Gas": clamp(params.get("gas_price"), 1.5, 10, 3.5)})
    total_mw = clamp(params.get("total_mw"), 0, 20000, CASE_FILES[case_name][2])
    site_cap = clamp(params.get("site_cap_mw"), 10, 5000, CASE_FILES[case_name][3])
    ncand = int(clamp(params.get("candidates"), 5, 80, 30))
    t0 = time.time()
    res = S.run_study(case, scen, spec, n_candidates=ncand, total_mw=total_mw, site_cap_mw=site_cap, verbose=False,
                      profiles=profiles, techs=techs)
    inp, opt, base = res.inp, res.opt, res.base
    if wx_info is not None:
        weather_effect(case, scen, inp, wx_info, reference_profiles)
    lim = inp.limits_t()                                          # (T, L): ratings can change hour by hour with weather
    load_pct_b = (np.abs(base.flows) / lim).max(axis=0) * 100
    load_pct_a = (np.abs(opt.flows) / lim).max(axis=0) * 100
    over_b = (res.base.weights[:, None] * (np.abs(base.flows) - lim).clip(min=0)).sum(axis=0) / 1e3
    over_a = (res.base.weights[:, None] * (np.abs(opt.flows) - lim).clip(min=0)).sum(axis=0) / 1e3
    nodes = case["nodes"]
    sc = D.build_load_scenario(case, year, gm, lm)
    big = np.where(sc.large_mw.to_numpy() > 1)[0]
    avg_lmp = (inp.weights[:, None] * opt.lmp).sum(0) / inp.weights.sum()
    sites = []
    for _, r in res.sites.iterrows():
        nd = int(r.node)
        sites.append(dict(rank=int(r["rank"]), node=nd, bus=int(r.bus), name=str(r["name"]), state=str(r.state), kv=float(r.kv),
                          lat=ll(nodes, nd)[0], lon=ll(nodes, nd)[1], power_MW=round(float(r.power_MW), 1),
                          energy_MWh=round(float(r.energy_MWh), 1), capex_M=round(float(r.capex_M), 1),
                          annual_cost_M=round(float(r.annual_cost_M), 2), cycles=round(float(r.cycles_per_year)),
                          tech=str(r.tech), family=str(r.family), duration_h=float(r.duration_h),
                          avg_lmp_charge=round(float(r.avg_lmp_charge), 1), avg_lmp_discharge=round(float(r.avg_lmp_discharge), 1)))
    traj = D.scenario_summary(case, years=range(2026, 2036), growth_mult=gm, large_load_mult=lm)
    eco = S.economics(base, opt)
    out = dict(
        params=dict(case=case_name, year=year, growth=params.get("growth", "Base"), large_load_mult=lm, battery_type=btype, stress=stress,
                    total_mw=total_mw, site_cap_mw=site_cap, step_h=step_h, congestion_value=scen.congestion_value, voll=scen.voll),
        sites=sites, summary=res.summary.round(3).to_dict(orient="records"),
        technology_mix=[dict(tech=m.tech, family=m.family, duration_h=float(m.duration_h), sites=int(m.sites), power_MW=round(float(m.power_MW), 1),
                             energy_MWh=round(float(m.energy_MWh), 1), share=round(float(m.share_MW), 4)) for m in S.technology_mix(res.sites).itertuples()],
        battery_info=S.palette_info(btype) or dict(name=btype, considered=[btype], skipped={}),
        economics={k: (None if not np.isfinite(v) else round(float(v), 2)) for k, v in eco.items()},
        line_loading_before=np.round(load_pct_b).astype(int).tolist(), line_loading_after=np.round(load_pct_a).astype(int).tolist(),
        line_overload_gwh_before=np.round(over_b, 2).tolist(), line_overload_gwh_after=np.round(over_a, 2).tolist(),
        large_loads=[dict(node=int(i), lat=ll(nodes, i)[0], lon=ll(nodes, i)[1], mw=round(float(sc.large_mw[i]), 1),
                          name=str(nodes.name[i]).strip()) for i in big],
        node_avg_lmp=np.round(avg_lmp, 1).tolist(),
        demand_by_state=[dict(year=int(r.year), state=r.state, peak_mw=round(float(r.peak_mw))) for r in traj.itertuples()],
        peak_load_mw=round(float(inp.load.sum(axis=1).max())), peak_available_mw=round(float(inp.pmax[inp.load.sum(axis=1).argmax()].sum())),
        solve_seconds=round(time.time() - t0, 1), n_periods=len(inp.periods), weather=wx_info,
        demand=demand_info,
    )
    return out


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body: bytes, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, (ROOT / "web" / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path.startswith("/api/meta"):
            q = self.path.split("case=")[1].split("&")[0] if "case=" in self.path else "memphis"
            try:
                self._send(200, json.dumps(meta(q)).encode())
            except Exception as exc:
                self._send(404, json.dumps({"error": str(exc)}).encode())
        else:
            self._send(404, b'{"error":"not found"}')

    def do_POST(self):
        if self.path != "/api/run":
            return self._send(404, b'{"error":"not found"}')
        try:
            n = int(self.headers.get("Content-Length", 0))
            if n > 20000:
                return self._send(413, b'{"error":"request too large"}')
            params = json.loads(self.rfile.read(n) or b"{}")
            key = hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()
            if key not in CACHE:
                with LOCK:
                    if key not in CACHE:
                        CACHE[key] = run(params)
                        if len(CACHE) > 40:
                            CACHE.pop(next(iter(CACHE)))
            self._send(200, json.dumps(CACHE[key]).encode())
        except (WD.WeatherError, EIA.EIAError, RunRefused) as exc:
            self._send(400, json.dumps({"error": str(exc)}).encode())
        except Exception as exc:            # never leak a traceback to the browser
            traceback.print_exc()
            self._send(500, json.dumps({"error": f"{type(exc).__name__}: {exc}"}).encode())

    def log_message(self, fmt, *args):
        sys.stderr.write("[web] " + fmt % args + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--data-dir", default=None, help="folder with the case .json.gz files (default: ../data)")
    a = ap.parse_args()
    global DATA_DIR
    if a.data_dir:
        DATA_DIR = Path(a.data_dir)
    get_case("memphis")
    print(f"Serving on http://{a.host}:{a.port}")
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
