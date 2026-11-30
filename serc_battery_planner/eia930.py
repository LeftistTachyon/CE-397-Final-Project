"""Historical EIA-930 demand shapes for the web planner's synthetic cases."""

from __future__ import annotations

import argparse
import http.client
import json
import os
import socket
import ssl
import time
from datetime import date
from functools import lru_cache
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from dotenv import dotenv_values

from weather_data import MONTH_SEASON

ENV_FILE = Path(__file__).resolve().with_name(".env")
BULK_DIR = ENV_FILE.parent / "data" / "eia930"
URL = "https://api.eia.gov/v2/electricity/rto/region-data/data/"
HOUR = pd.Timedelta(hours=1)
WEEK_HOURS = 7 * 24
# Each authority supplies a demand shape. These are neither service territory
# assignments nor imports of actual BA load levels into the synthetic case.
STATE_PROXY = {
    "Alabama": "SOCO",
    "Arkansas": "MISO",
    "Florida": "FPL",
    "Georgia": "SOCO",
    "Kentucky": "LGEE",
    "Louisiana": "MISO",
    "Mississippi": "SOCO",
    "Missouri": "MISO",
    "North Carolina": "DUK",
    "South Carolina": "SCEG",
    "Tennessee": "TVA",
    "Virginia": "PJM",
}


class EIAError(ValueError):
    """An EIA input or retrieval error safe to show to the browser."""


class EIAResponseInterrupted(EIAError):
    """A request timed out or its response was incomplete."""


def api_key() -> str:
    if "EIA_API_KEY" in os.environ:
        return os.environ["EIA_API_KEY"].strip()
    if not ENV_FILE.is_file():
        return ""
    return (dotenv_values(ENV_FILE, interpolate=False).get("EIA_API_KEY") or "").strip()


def _read_payload(params, label):
    request = Request(
        URL + "?" + urlencode(params),
        headers={
            "Accept": "application/json",
            "User-Agent": "serc-battery-planner/1.0",
        },
    )
    for attempt in range(2):
        retry = False
        error_type = EIAError
        try:
            with urlopen(request, timeout=30) as response:
                return json.load(response)
        except HTTPError as exc:
            status = exc.code
            exc.close()
            if status in (401, 403):
                detail = f"HTTP {status}. Check the EIA key and whether your network allows api.eia.gov."
            elif status == 429:
                detail = "HTTP 429 (rate limit). Wait before trying again."
            else:
                detail = (
                    f"HTTP {status}. Try again later if the service is unavailable."
                )
            retry = status in (500, 502, 503, 504)
        except (URLError, OSError, http.client.HTTPException) as exc:
            reason = exc.reason if isinstance(exc, URLError) else exc
            if isinstance(reason, ssl.SSLCertVerificationError):
                detail = "TLS certificate verification failed. Check the Python certificate store."
            elif isinstance(reason, ssl.SSLError):
                detail = "TLS negotiation failed. Check your Python installation or network proxy."
            elif isinstance(reason, socket.gaierror):
                detail = (
                    "DNS lookup failed. Check that the server can resolve api.eia.gov."
                )
            elif isinstance(reason, (TimeoutError, http.client.IncompleteRead)):
                detail = "The request timed out or the response was cut short."
                error_type = EIAResponseInterrupted
                retry = True
            else:
                detail = f"Connection failed ({type(reason).__name__}). Check network or proxy access."
        except ValueError:
            detail = "Received a response that was not valid JSON. Check for a proxy or service outage."
        if retry and attempt == 0:
            time.sleep(1)
            continue
        # Do not expose raw exceptions, response bodies, or the request URL.
        raise error_type(f"{label} {detail}") from None


def _request(ba, index, key):
    # EIA labels hours by interval end. Request inclusive end labels in UTC.
    ends = index + HOUR
    params = {
        "api_key": key,
        "frequency": "hourly",
        "data[0]": "value",
        "facets[respondent][]": ba,
        "facets[type][]": "D",
        "start": ends[0].strftime("%Y-%m-%dT%H"),
        "end": ends[-1].strftime("%Y-%m-%dT%H"),
        "sort[0][column]": "period",
        "sort[0][direction]": "asc",
        "length": len(index),
    }
    label = f"EIA-930 {ba} ({index[0]:%Y-%m-%d} to {index[-1]:%Y-%m-%d} UTC)."
    payload = _read_payload(params, label)
    if isinstance(payload, dict) and payload.get("error"):
        error = str(payload["error"]).casefold()
        if "api_key" in error or "api key" in error or "unauthoriz" in error:
            detail = "EIA rejected the API key. Check the server's EIA_API_KEY."
        else:
            detail = "EIA returned an API error. Check the requested year or try again later."
        raise EIAError(f"{label} {detail}")
    response = payload.get("response") if isinstance(payload, dict) else None
    rows = response.get("data") if isinstance(response, dict) else None
    if not isinstance(rows, list):
        raise EIAError(f"{label} Response is missing the expected hourly data array.")
    if not rows:
        raise EIAError(f"{label} EIA returned no hourly observations for this range.")
    try:
        hours = (
            pd.to_datetime([row["period"] for row in rows], format="ISO8601", utc=True)
            - HOUR
        )
        values = pd.to_numeric([row["value"] for row in rows], errors="coerce")
        data = pd.Series(values, index=hours, dtype=float)
    except (ValueError, KeyError, TypeError, OverflowError):
        raise EIAError(f"{label} EIA returned malformed hourly observations.") from None
    if hours.hasnans or not (hours == hours.floor("h")).all():
        raise EIAError(f"{label} EIA returned invalid UTC hour labels.")
    if data.index.has_duplicates:
        raise EIAError(f"{label} EIA returned duplicate hours.")
    return data.reindex(index)


def _request_quarter(ba, index, key):
    try:
        return _request(ba, index, key)
    except EIAResponseInterrupted:
        pass
    try:
        return pd.concat(
            [
                _request(ba, index[start : start + WEEK_HOURS], key)
                for start in range(0, len(index), WEEK_HOURS)
            ]
        )
    except EIAResponseInterrupted as exc:
        raise EIAError(f"{exc} The smaller weekly request also failed.") from None


def _bulk_paths(year):
    return tuple(
        BULK_DIR / f"EIA930_BALANCE_{year}_{half}.csv"
        for half in ("Jan_Jun", "Jul_Dec")
    )


def web_options(latest_year):
    local_years = [
        year
        for year in range(2019, latest_year + 1)
        if all(path.is_file() for path in _bulk_paths(year))
    ]
    key = api_key()
    api_configured = bool(key and key != "your_eia_api_key_here")
    default_year = latest_year if api_configured or not local_years else local_years[-1]
    return dict(
        configured=bool(api_configured or local_years),
        api_configured=api_configured,
        local_years=local_years,
        default_year=default_year,
        latest_year=latest_year,
    )


def _bulk_files(year):
    paths = _bulk_paths(year)
    if not any(path.is_file() for path in paths):
        return ()
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        raise EIAError(
            f"Missing {', '.join(missing)} in data/eia930. "
            "Place both EIA-930 BALANCE CSVs for the selected year there."
        )
    return paths


@lru_cache(maxsize=4)
def _read_bulk(paths):
    ba, end, demand = "Balancing Authority", "UTC Time at End of Hour", "Demand (MW)"
    frames = []
    for path in paths:
        try:
            frame = pd.read_csv(path, usecols=[ba, end, demand], encoding="utf-8-sig")
            frame = frame.loc[frame[ba].isin(STATE_PROXY.values())].copy()
            ends = pd.to_datetime(
                frame.pop(end), format="mixed", utc=True, errors="raise"
            )
            if ends.isna().any() or not ends.eq(ends.dt.floor("h")).all():
                raise ValueError("invalid timestamps")
            frame["start"] = ends - HOUR
            frame[demand] = pd.to_numeric(frame[demand], errors="coerce")
        except (ValueError, KeyError, TypeError, OSError):
            raise EIAError(
                f"Could not read {path.name} as an EIA-930 BALANCE CSV."
            ) from None
        frames.append(frame)
    frame = pd.concat(frames, ignore_index=True)
    if frame.duplicated([ba, "start"]).any():
        raise EIAError(
            "The EIA-930 BALANCE files contain duplicate authority/hour rows."
        )
    return frame.pivot(index="start", columns=ba, values=demand)


@lru_cache(maxsize=64)
def _shape(ba, year, offset_h, key, bulk=()):
    # Use one fixed standard-time clock for the whole case. Every modeled day
    # has 24 hours and weather/load intervals stay aligned across states.
    offset = pd.Timedelta(hours=offset_h)
    local = pd.date_range(
        f"{year}-01-01", f"{year + 1}-01-01", freq="h", inclusive="left"
    )
    utc = (local - offset).tz_localize("UTC")
    if bulk:
        readings = _read_bulk(bulk)
        if ba not in readings:
            raise EIAError(
                f"EIA-930 BALANCE files contain no demand for {ba} in {year}."
            )
        demand = readings[ba].reindex(utc)
    else:
        quarter = local.quarter
        demand = pd.concat(
            [_request_quarter(ba, utc[quarter == q], key) for q in range(1, 5)]
        )
    days = demand.to_numpy().reshape(-1, 24)
    complete = np.all(np.isfinite(days) & (days > 0), axis=1)
    seasons = np.array(
        [MONTH_SEASON.get(month, "shoulder") for month in local.month[::24]]
    )
    shapes, day_counts = {}, {}
    for season in ("summer", "winter", "shoulder"):
        selected = seasons == season
        valid = complete & selected
        day_counts[season] = int(valid.sum())
        if valid.sum() < 0.95 * selected.sum():
            raise EIAError(
                f"EIA-930 has only {valid.sum()}/{selected.sum()} complete "
                f"{season} days for {ba} in {year}. Choose a different historical year."
            )
        shapes[season] = days[valid].mean(axis=0)
    # Preserve the scenario's modeled peak scale using observed shapes, while
    # retaining the relative peaks of the three representative seasonal days.
    peak = max(values.max() for values in shapes.values())
    return {season: values / peak for season, values in shapes.items()}, day_counts


def organic_load_shapes(case_name, states, year, offset_h, key):
    """Return season/state hourly factors and web-safe source metadata."""
    bulk = _bulk_files(year)
    if not bulk and (not key or key == "your_eia_api_key_here"):
        raise EIAError(
            f"No local BALANCE files for {year}. Add the two CSVs in data/eia930 "
            "or set EIA_API_KEY for API retrieval."
        )
    if case_name == "memphis":
        proxies = dict.fromkeys(states, "TVA")
    else:
        unknown = set(states) - STATE_PROXY.keys()
        if unknown:
            raise EIAError(
                f"Missing EIA-930 demand-shape proxies for {', '.join(sorted(unknown))}."
            )
        proxies = {state: STATE_PROXY[state] for state in states}
    by_ba = {
        ba: _shape(ba, year, offset_h, "" if bulk else key, bulk)
        for ba in sorted(set(proxies.values()))
    }
    return (
        {
            season: {state: by_ba[ba][0][season] for state, ba in proxies.items()}
            for season in ("summer", "winter", "shoulder")
        },
        dict(
            source="EIA-930",
            delivery="BALANCE CSV" if bulk else "API",
            year=year,
            utc_offset_h=offset_h,
            state_proxies=proxies,
            complete_days_by_ba={ba: counts for ba, (_, counts) in by_ba.items()},
        ),
    )


def attach_shapes(profiles, shapes, step_h):
    """Add EIA organic factors without changing any weather profile fields."""

    def block_mean(values):
        hourly = np.asarray(values).reshape(-1, step_h).mean(axis=1)
        return np.repeat(hourly, step_h)

    return {
        day: dict(
            p,
            organic_load_by_state={
                state: block_mean(values)
                for state, values in shapes[p.get("base", day)].items()
            },
        )
        for day, p in profiles.items()
    }


def main():
    parser = argparse.ArgumentParser(
        description="Check the website's EIA-930 connection."
    )
    parser.add_argument(
        "--ba",
        type=str.upper,
        choices=sorted(set(STATE_PROXY.values())),
        default="TVA",
        help="balancing authority to check (default TVA)",
    )
    parser.add_argument(
        "--year", type=int, default=date.today().year - 1, help="historical demand year"
    )
    parser.add_argument(
        "--full-year",
        action="store_true",
        help="check the full historical year after a one-day probe",
    )
    args = parser.parse_args()
    if not 2019 <= args.year < date.today().year:
        parser.error("Choose a completed historical year from 2019 onward.")
    hours = pd.date_range(f"{args.year}-07-01 06:00", periods=24, freq="h", tz="UTC")
    try:
        bulk = _bulk_files(args.year)
        key = "" if bulk else api_key()
        if bulk:
            data = _read_bulk(bulk)
            if args.ba not in data:
                raise EIAError(
                    f"EIA-930 BALANCE files contain no demand for {args.ba}."
                )
            print("Using local EIA-930 BALANCE CSVs.")
            demand = data[args.ba].reindex(hours)
        else:
            if not key or key == "your_eia_api_key_here":
                parser.error(
                    "Set your actual key in serc_battery_planner/.env or EIA_API_KEY."
                )
            source = "process environment" if "EIA_API_KEY" in os.environ else ".env"
            print(f"API key loaded from {source}.")
            demand = _request(args.ba, hours, key)
        if not np.all(np.isfinite(demand) & (demand > 0)):
            raise EIAError(f"{args.ba} probe returned missing or invalid demand hours.")
        print(f"{args.ba} one-day probe passed for July 1, {args.year}.")
        if args.full_year:
            _, counts = _shape(args.ba, args.year, -6, key, bulk)
            print(
                f"Complete {args.ba} days by season: "
                + ", ".join(f"{season}={days}" for season, days in counts.items())
            )
    except EIAError as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
