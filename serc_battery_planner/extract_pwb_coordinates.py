"""Extract bus latitude/longitude from a PowerWorld .pwb file WITHOUT PowerWorld.

    python extract_pwb_coordinates.py Eastern_case.zip  -o bus_coords.csv
    python extract_pwb_coordinates.py case.pwb --raw case.RAW --m case.m -o bus_coords.csv

HOW IT WORKS (reverse-engineered, undocumented PowerWorld format - verified only on the Texas A&M
"Base_Eastern_Interconnect_515GW" case, PowerWorld Simulator v20 export):
the .pwb contains one fixed-layout record per bus, in the same order as the bus list of the RAW/.m export. Each record
holds the bus name, the literal template string "newbus 138", and a little further on the bus's (latitude, longitude)
as two consecutive little-endian doubles. We locate every record by that marker, read the first plausible North-American
(lat, lon) pair that follows it, and map record k to the k-th bus of the RAW file.

SAFETY CHECKS (the run aborts if they fail instead of writing a wrong map):
  1. number of records == number of buses in the RAW file
  2. every record contains the name of the bus at the same position in the .m file (when a .m is available)
  3. every bus found a coordinate pair
Output columns: BusNum, Latitude, Longitude, plus a validation summary on stdout. Use at your own risk on other versions.
"""
from __future__ import annotations

import argparse
import csv
import re
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np

MARKER = b"\x0a\x00\x00\x00newbus 138"
LAT_RANGE, LON_RANGE = (15.0, 72.0), (-170.0, -50.0)       # North America incl. Alaska/Hawaii/Caribbean margins


def _read(path: Path, member_suffix: str | None = None) -> bytes:
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if member_suffix and n.lower().endswith(member_suffix.lower())]
            if len(names) != 1:
                raise SystemExit(f"Expected exactly one *{member_suffix} in {path.name}, found {names}")
            return z.read(names[0])
    return path.read_bytes()


def raw_buses(raw_bytes: bytes) -> list[tuple[int, str]]:
    """Bus numbers and names (RAW bus order). Skips the header lines, stops at the end-of-bus-data record."""
    out = []
    for r in csv.reader(raw_bytes.decode("latin1").split("\n"), quotechar="'", skipinitialspace=True):
        if not r:
            continue
        first = r[0].strip()
        if out and first.startswith("0 /"):
            break
        if len(r) > 5 and first.lstrip("-").isdigit() and first != "0":
            out.append((int(first), r[1].strip()))
    if not out:
        raise SystemExit("Could not read any buses from the RAW file.")
    return out


def m_bus_names(m_bytes: bytes) -> list[str]:
    text = m_bytes.decode("latin1")
    i = text.index("mpc.bus_name")
    j = text.index("%%", i + 10)
    return re.findall(r"^'(.*)';\s*$", text[i:j], re.M)


def extract(pwb: bytes, n_buses: int, names: list[str] | None, verbose=True):
    marks = [m.start() for m in re.finditer(re.escape(MARKER), pwb)]
    if len(marks) != n_buses:
        raise SystemExit(f"CHECK 1 FAILED: found {len(marks)} bus records but the RAW file has {n_buses} buses. "
                         "This .pwb layout is not the one this tool was verified on.")
    lat = np.full(n_buses, np.nan); lon = np.full(n_buses, np.nan)
    for k, q in enumerate(marks):
        seg = pwb[q + 14:q + 14 + 280]
        for o in range(len(seg) - 16):
            la, lo = struct.unpack_from("<dd", seg, o)
            if LAT_RANGE[0] <= la <= LAT_RANGE[1] and LON_RANGE[0] <= lo <= LON_RANGE[1]:
                lat[k], lon[k] = la, lo
                break
    missing = int(np.isnan(lat).sum())
    if missing:
        raise SystemExit(f"CHECK 3 FAILED: {missing} bus records have no plausible coordinate pair.")
    if names is not None:
        if len(names) != n_buses:
            raise SystemExit(f"CHECK 2 FAILED: .m file has {len(names)} bus names, RAW has {n_buses}.")
        bad = sum(1 for k, q in enumerate(marks) if names[k].encode("latin1", "ignore") not in pwb[q - 140:q + 2])
        if bad:
            raise SystemExit(f"CHECK 2 FAILED: {bad} of {n_buses} records do not contain the name of the bus at their position.")
    if verbose:
        print(f"records={len(marks):,} == buses; every record has coordinates; "
              + ("all names aligned with the .m order. " if names is not None else "(no .m given: name alignment NOT checked). ")
              + f"lat {lat.min():.2f}..{lat.max():.2f}, lon {lon.min():.2f}..{lon.max():.2f}")
    return lat, lon


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case", type=Path, help=".pwb file, or a .zip containing .pwb + .RAW (+ .m)")
    ap.add_argument("--raw", type=Path); ap.add_argument("--m", type=Path)
    ap.add_argument("-o", "--output", type=Path, default=Path("bus_coords.csv"))
    a = ap.parse_args()
    if a.case.suffix.lower() != ".zip" and not a.raw:
        ap.error("a bare .pwb needs --raw (the RAW export of the same case; --m is optional but recommended)")
    pwb = _read(a.case, ".pwb")
    raw = _read(a.raw or a.case, ".raw")
    names = None
    if a.m or a.case.suffix.lower() == ".zip":
        try:
            names = m_bus_names(_read(a.m or a.case, ".m"))
        except (SystemExit, ValueError):
            names = None
    buses = raw_buses(raw)
    lat, lon = extract(pwb, len(buses), names)
    with open(a.output, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["BusNum", "Latitude", "Longitude"])
        for (num, _), la, lo in zip(buses, lat, lon):
            w.writerow([num, f"{la:.6f}", f"{lo:.6f}"])
    print(f"wrote {a.output} ({len(buses):,} buses)")


if __name__ == "__main__":
    main()
