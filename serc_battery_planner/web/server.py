"""Battery siting website - zero-dependency server (Python standard library only).

    python web/server.py [--port 8000]      then open http://localhost:8000

GET  /               the single-page app (map + parameter form)
GET  /api/meta       case geometry (substations, lines) + option lists
GET  /api/geocode?q= place name -> coordinates (for the real-weather location)
GET  /api/events     worst real days in the temperature record at the case (or lat/lon), with measured frequencies
GET  /api/progress   what a running weather download is doing
POST /api/run        JSON parameters -> optimiser -> JSON results (sites, line loading, economics)

Runs the SAME model as the CLI (optimizer.py / siting.py) on the Memphis-area case loaded through your
powerworld_aux loader (see grid_adapter.py). One solve at a time (a lock serialises requests); identical
requests are cached.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import threading
import time
import traceback
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import case_loader as CL    # noqa: E402
import config as C          # noqa: E402
import demand as D          # noqa: E402
import optimizer as O       # noqa: E402
import siting as S          # noqa: E402
import weather as W         # noqa: E402
import weather_data as WD   # noqa: E402

LOCK = threading.Lock()
PROGRESS = {"msg": ""}                      # what a long weather download is doing, for the page to show
WD.set_progress(lambda m: PROGRESS.update(msg=str(m)))
CACHE: dict[str, dict] = {}
CASES: dict[str, dict] = {}

PRESETS = {   # growth presets: (organic multiplier, large-load multiplier)
    "Low": (0.5, 0.5), "Base": (1.0, 1.0), "High": (1.4, 1.6), "Data-center surge (x3)": (1.4, 3.0),
}


DATA_DIR = ROOT / "data"
CASE_FILES = {   # name -> (label, file, default total MW, default per-site MW, seconds per run at 3h / 2h / 1h resolution)
    "memphis": ("Memphis area (993 buses, 11 GW)", "memphis_case.json.gz", 1500, 300, (10, 12, 25)),
    "serc": ("Southeast / SERC backbone (2,044 nodes, 200 GW)", "serc_reduced_case.json.gz", 3000, 500, (60, 150, 300)),
}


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
        cases=[dict(name=k, label=v[0]) for k, v in CASE_FILES.items() if (DATA_DIR / v[1]).exists()],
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
        growth_presets=list(PRESETS), stress=list(W.STRESS), years=list(range(2026, 2036)),
        base_load_mw=float(case["load_mw"].sum()), states=sorted(set(n.state)),
        weather=weather_meta(case, mapped),
    )


def weather_meta(case: dict, mapped: bool) -> dict:
    """Options for the real-weather controls: grid sizes for this case, its load centre, the years on offer."""
    lat, lon = WD.case_centre(case) if mapped else (None, None)
    grids = WD.grid_options(case) if mapped else []
    ok = [g["res"] for g in grids if g["points"] <= 400]
    last = WD.last_full_year()
    return dict(default_lat=lat, default_lon=lon, years=list(range(last, 1999, -1)), default_year=last, picks=WD.PICKS,
                source=WD.SOURCE, grids=grids, default_cover=(min(ok) if ok else (grids[-1]["res"] if grids else "single")),
                record=[C.WEATHER["record_start_year"], last])


def _cover(params: dict):
    try:
        res = float(params.get("wx_cover"))
        return res if res in WD.GRID_CHOICES else "single"
    except (TypeError, ValueError):
        return "single"


def weather_profiles(params: dict, case: dict, step_h: int):
    """(profiles, info) from real hourly weather if the request asks for it, else (None, None)."""
    if params.get("weather_mode") != "real":
        return None, None
    pick = params.get("wx_pick", "design")
    if pick not in WD.PICKS:
        pick = "design"
    ev = params.get("wx_event_days")
    return WD.profiles_for_case(
        case, year=int(clamp(params.get("wx_year"), 1950, WD.last_full_year(), WD.last_full_year())), cover=_cover(params),
        lat=clamp(params.get("wx_lat"), -90, 90, None), lon=clamp(params.get("wx_lon"), -180, 180, None), pick=pick,
        date=str(params.get("wx_date") or "")[:10] or None, step_h=step_h,
        event_days=None if ev in (None, "") else clamp(ev, 0.01, 30, None), line_ratings=bool(params.get("wx_line_ratings", True)))


def run(params: dict) -> dict:
    case_name = params.get("case", "memphis")
    if case_name not in CASE_FILES:
        case_name = "memphis"
    case = get_case(case_name)
    year = int(clamp(params.get("year"), 2026, 2035, 2035))
    gm, lm = PRESETS.get(params.get("growth", "Base"), PRESETS["Base"])
    if params.get("large_load_mult") is not None:                     # explicit slider overrides the preset
        lm = clamp(params["large_load_mult"], 0, 8, lm)
    btype = params.get("battery_type", "Li-ion LFP 4h")
    if btype not in C.BATTERY_TYPES:
        btype = "Li-ion LFP 4h"
    spec = O.BatterySpec.from_type(btype)
    stress = params.get("stress", "Normal weather")
    if stress not in W.STRESS:
        stress = "Normal weather"
    step_h = int(clamp(params.get("step_h"), 1, 3, 2))
    profiles, wx_info = weather_profiles(params, case, step_h)    # real hourly weather replaces the stylised days
    if profiles is not None:
        stress = "Normal weather"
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
                      profiles=profiles)
    inp, opt, base = res.inp, res.opt, res.base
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
                          avg_lmp_charge=round(float(r.avg_lmp_charge), 1), avg_lmp_discharge=round(float(r.avg_lmp_discharge), 1)))
    traj = D.scenario_summary(case, years=range(2026, 2036), growth_mult=gm, large_load_mult=lm)
    eco = S.economics(base, opt)
    out = dict(
        params=dict(case=case_name, year=year, growth=params.get("growth", "Base"), large_load_mult=lm, battery_type=btype, stress=stress,
                    total_mw=total_mw, site_cap_mw=site_cap, step_h=step_h, congestion_value=scen.congestion_value, voll=scen.voll),
        sites=sites, summary=res.summary.round(3).to_dict(orient="records"),
        economics={k: (None if not np.isfinite(v) else round(float(v), 2)) for k, v in eco.items()},
        line_loading_before=np.round(load_pct_b).astype(int).tolist(), line_loading_after=np.round(load_pct_a).astype(int).tolist(),
        line_overload_gwh_before=np.round(over_b, 2).tolist(), line_overload_gwh_after=np.round(over_a, 2).tolist(),
        large_loads=[dict(node=int(i), lat=ll(nodes, i)[0], lon=ll(nodes, i)[1], mw=round(float(sc.large_mw[i]), 1),
                          name=str(nodes.name[i]).strip()) for i in big],
        node_avg_lmp=np.round(avg_lmp, 1).tolist(),
        demand_by_state=[dict(year=int(r.year), state=r.state, peak_mw=round(float(r.peak_mw))) for r in traj.itertuples()],
        peak_load_mw=round(float(inp.load.sum(axis=1).max())), peak_available_mw=round(float(inp.pmax[inp.load.sum(axis=1).argmax()].sum())),
        solve_seconds=round(time.time() - t0, 1), n_periods=len(inp.periods), weather=wx_info,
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
        elif self.path.startswith("/api/progress"):
            self._send(200, json.dumps(PROGRESS).encode())
        elif self.path.startswith("/api/events"):
            q = parse_qs(urlparse(self.path).query)
            one = lambda k: (q.get(k) or [None])[0]
            try:
                with LOCK:
                    out = WD.past_events_for_case(get_case(one("case") or "memphis"), clamp(one("lat"), -90, 90, None), clamp(one("lon"), -180, 180, None))
                self._send(200, json.dumps(out).encode())
            except (WD.WeatherError, ValueError) as exc:
                self._send(400, json.dumps({"error": str(exc)}).encode())
            finally:
                PROGRESS["msg"] = ""
        elif self.path.startswith("/api/geocode"):
            q = (parse_qs(urlparse(self.path).query).get("q") or [""])[0]
            try:
                self._send(200, json.dumps({"results": WD.geocode(q)}).encode())
            except WD.WeatherError as exc:
                self._send(502, json.dumps({"error": str(exc)}).encode())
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
        except WD.WeatherError as exc:      # bad location / date, or the weather service is unreachable
            PROGRESS["msg"] = ""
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
