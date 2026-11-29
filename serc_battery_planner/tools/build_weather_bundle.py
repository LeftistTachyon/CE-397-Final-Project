"""Build the bundled past-event weather in data/weather_events (real ERA5 data; run once, commit the result).

The program never downloads weather when it runs: `weather_data.BundleSource` reads the files this tool writes.

    python tools/build_weather_bundle.py --download                 # fetch from the Open-Meteo archive (needs internet)
    python tools/build_weather_bundle.py --from-json fetched.json   # convert a file fetched another way (see below)

What is stored for each case (see PLAN): the three 5-day design spells of the design year and one day per past
event, at every weather cell, as hourly temperature, global horizontal irradiance and 100 m wind speed (GMT hours,
one spare day each side), plus the daily mean temperature at the case's load centre since 2000 for event frequencies.
Days are chosen at the load centre: the worst day of each event's reported window (data/historic_events.csv) and the
hottest / coldest / median 5-day spell of the design year, never including an event day.

The bundle shipped with the project was fetched on 2026-11-29 through a web browser (the same API calls, saved as one
JSON file and converted with --from-json), because the machine it was prepared on had no direct internet access.
The --download route makes the same requests from Python; it has not been run end to end.
"""
from __future__ import annotations

import argparse
import base64
import datetime as _dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import case_loader as CL        # noqa: E402
import config as C              # noqa: E402
import weather as W             # noqa: E402
import weather_data as WD       # noqa: E402

DATASET = "ERA5 reanalysis (ECMWF / Copernicus Climate Change Service), hourly, 0.25 degree, via the Open-Meteo archive API"
SOURCE = "ERA5 reanalysis (ECMWF / Copernicus), retrieved from the Open-Meteo historical weather API"
PLAN = {   # case -> file, grid size (degrees), design year
    "memphis": dict(file="memphis_case.json.gz", res=0.25, design_year=2023),
    "serc": dict(file="serc_reduced_case.json.gz", res=1.0, design_year=2023),
}
RECORD_START = "2000-01-01"


def _b64_i16(text: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(text), dtype="<i2")


def write_bundle(name: str, res: float, ref, lat, lon, design_year: int, windows: dict, record: pd.Series, fetched: str,
                 out_dir: Path) -> None:
    """windows: {key: dict(start_gmt, first_day, days, T, G, W)} with T/G/W int16 arrays (cells, hours)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = dict(lat=np.asarray(lat, np.float32), lon=np.asarray(lon, np.float32))
    meta_w = {}
    for key, w in windows.items():
        for v in "TGW":
            a = np.asarray(w[v], np.int16)
            assert a.shape == (len(lat), w["hours"]), (name, key, v, a.shape)
            arrays[f"{v}__{key}"] = a
        meta_w[key] = dict(start_gmt=w["start_gmt"], first_day=w["first_day"], days=int(w["days"]), hours=int(w["hours"]))
    np.savez_compressed(out_dir / f"{name}.npz", **arrays)
    record.round(1).rename("tmean_c").rename_axis("date").to_csv(out_dir / f"{name}_record.csv")
    meta = dict(case=name, res=float(res), ref=[float(ref[0]), float(ref[1])], utc_offset_h=WD.std_offset_hours(ref[1]),
                design_year=int(design_year), source=SOURCE, dataset=DATASET, fetched=fetched,
                units=dict(T="temperature at 2 m, deg C x10", G="global horizontal irradiance, W/m2, mean of the hour ENDING at the label",
                           W="wind speed at 100 m, m/s x10", time="GMT, hour labels; local standard time = GMT + utc_offset_h"),
                record=dict(variable="daily mean temperature at 2 m at the reference point, deg C", start=str(record.index[0].date()),
                            end=str(record.index[-1].date())),
                windows=meta_w)
    (out_dir / f"{name}.json").write_text(json.dumps(meta, indent=1))
    print(f"{name}: {len(lat)} cells, {len(windows)} windows, record {record.index[0].date()}..{record.index[-1].date()} "
          f"-> {(out_dir / (name + '.npz')).stat().st_size / 1e6:.2f} MB")


def from_json(path: Path, out_dir: Path) -> None:
    """Convert the browser-fetched file: {fetched, cases: {name: {res, ref, lat, lon, design, events, windows, record}}}."""
    data = json.loads(Path(path).read_text())
    for name, c in data["cases"].items():
        nc = len(c["lat"])
        windows = {}
        for key, w in c["windows"].items():
            first = str((pd.Timestamp(w["start"]) + pd.Timedelta(days=1)).date())
            days = w["hours"] // 24 - 2
            windows[key] = dict(start_gmt=w["start"], first_day=first, days=days, hours=w["hours"],
                                **{v: _b64_i16(w[v]).reshape(nc, w["hours"]) for v in "TGW"})
        rec = _b64_i16(c["record"]["tmean10"]) / 10.0
        record = pd.Series(rec, index=pd.date_range(c["record"]["start"], periods=len(rec), freq="D"))
        write_bundle(name, c["res"], c["ref"], c["lat"], c["lon"], c["design_year"], windows, record, data["fetched"], out_dir)


def download(out_dir: Path) -> None:
    """The same requests from Python (needs internet access to archive-api.open-meteo.com)."""
    WD.set_progress(lambda m: m and print("  " + m))
    named = WD.named_events()
    n = int(C.WEATHER["design_spell_days"])
    for name, plan in PLAN.items():
        case = CL.load_case(ROOT / "data" / plan["file"])
        nodes = case["nodes"]
        cells = WD.grid_cells(nodes.lat, nodes.lon, case["load_mw"], plan["res"])
        ref = WD.case_centre(case)
        off = WD.std_offset_hours(ref[1])
        last = WD.last_full_year()
        record = pd.concat([WD._daily_mean(WD.fetch_hourly(ref[0], ref[1], y, offset_h=off)) for y in range(int(RECORD_START[:4]), last + 1)])
        events = {}
        for r in named[named.modelled].itertuples():
            win = record[(record.index >= r.start) & (record.index <= r.end)]
            if len(win):
                events[r.id] = win.idxmin() if r.kind == "cold" else win.idxmax()
        hot = record.idxmax()
        if hot not in events.values():
            events["hottest_on_record"] = hot
        spells = WD.design_spells(record[str(plan["design_year"])], n, exclude=list(events.values()))
        todo = [(f"design:{s}", d, n) for s, d in spells.items()] + [(f"event:{e}", d, 1) for e, d in events.items()]
        windows = {}
        for key, first, days in todo:
            a, b = first - pd.Timedelta(days=1), first + pd.Timedelta(days=days)
            hours = (days + 2) * 24
            raw = WD._fetch_raw(cells["lat"], cells["lon"], a, b, key)
            windows[key] = dict(start_gmt=str(a.date()), first_day=str(first.date()), days=days, hours=hours, **raw)
        write_bundle(name, plan["res"], ref, cells["lat"], cells["lon"], plan["design_year"], windows, record,
                     str(_dt.date.today()), out_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--download", action="store_true")
    g.add_argument("--from-json", type=Path)
    ap.add_argument("--out", type=Path, default=WD.BUNDLE_DIR)
    a = ap.parse_args()
    download(a.out) if a.download else from_json(a.from_json, a.out)
