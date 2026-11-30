"""Historical EIA-930 demand shapes for the web planner's synthetic cases."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd
from dotenv import dotenv_values

from weather_data import MONTH_SEASON

ENV_FILE = Path(__file__).resolve().with_name(".env")
URL = "https://api.eia.gov/v2/electricity/rto/region-data/data/"
HOUR = pd.Timedelta(hours=1)
# Each authority supplies a demand shape. These are neither service territory
# assignments nor imports of actual BA load levels into the synthetic case.
STATE_PROXY = {
    "Alabama": "SOCO", "Arkansas": "MISO", "Florida": "FPL", "Georgia": "SOCO",
    "Kentucky": "LGEE", "Louisiana": "MISO", "Mississippi": "SOCO", "Missouri": "MISO",
    "North Carolina": "DUK", "South Carolina": "SCEG", "Tennessee": "TVA", "Virginia": "PJM",
}


class EIAError(ValueError):
    """An EIA input or retrieval error safe to show to the browser."""


def api_key() -> str:
    if "EIA_API_KEY" in os.environ:
        return os.environ["EIA_API_KEY"].strip()
    if not ENV_FILE.is_file():
        return ""
    return (dotenv_values(ENV_FILE, interpolate=False).get("EIA_API_KEY") or "").strip()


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
        "length": 5000,
    }
    try:
        with urlopen(URL + "?" + urlencode(params), timeout=30) as response:
            rows = json.load(response)["response"]["data"]
    except HTTPError as exc:
        # The underlying HTTP exception can include the URL and its API key.
        raise EIAError(f"EIA-930 request for {ba} failed (HTTP {exc.code}). "
                       "Check the server API key and EIA service availability.") from None
    except (URLError, OSError, ValueError, KeyError, TypeError):
        raise EIAError(f"Could not read EIA-930 demand for {ba}. Try again or choose Built-in shapes.") from None
    try:
        hours = pd.to_datetime([row["period"] for row in rows], format="%Y-%m-%dT%H", utc=True) - HOUR
        values = pd.to_numeric([row["value"] for row in rows], errors="coerce")
        data = pd.Series(values, index=hours, dtype=float)
    except (ValueError, KeyError, TypeError):
        raise EIAError(f"EIA-930 returned an invalid demand response for {ba}.") from None
    if data.index.has_duplicates:
        raise EIAError(f"EIA-930 returned duplicate hours for {ba}.")
    return data.reindex(index)


@lru_cache(maxsize=64)
def _shape(ba, year, offset_h, key):
    # Use one fixed standard-time clock for the whole case. Every modeled day
    # has 24 hours and weather/load intervals stay aligned across states.
    offset = pd.Timedelta(hours=offset_h)
    local = pd.date_range(f"{year}-01-01", f"{year + 1}-01-01", freq="h", inclusive="left")
    utc = (local - offset).tz_localize("UTC")
    # Splitting by half-year keeps each BA request below EIA's 5,000-row cap.
    first_half = local.month <= 6
    demand = pd.concat([_request(ba, utc[first_half], key), _request(ba, utc[~first_half], key)])
    days = demand.to_numpy().reshape(-1, 24)
    complete = np.all(np.isfinite(days) & (days > 0), axis=1)
    seasons = np.array([MONTH_SEASON.get(month, "shoulder") for month in local.month[::24]])
    shapes, day_counts = {}, {}
    for season in ("summer", "winter", "shoulder"):
        selected = seasons == season
        valid = complete & selected
        day_counts[season] = int(valid.sum())
        if valid.sum() < 0.95 * selected.sum():
            raise EIAError(f"EIA-930 has only {valid.sum()}/{selected.sum()} complete "
                           f"{season} days for {ba} in {year}. Choose a different historical year.")
        shapes[season] = days[valid].mean(axis=0)
    # Preserve the scenario's modeled peak scale using observed shapes, while
    # retaining the relative peaks of the three representative seasonal days.
    peak = max(values.max() for values in shapes.values())
    return {season: values / peak for season, values in shapes.items()}, day_counts


def organic_load_shapes(case_name, states, year, offset_h, key):
    """Return season/state hourly factors and web-safe source metadata."""
    if not key:
        raise EIAError("Set EIA_API_KEY in serc_battery_planner/.env and restart the website.")
    if case_name == "memphis":
        proxies = dict.fromkeys(states, "TVA")
    else:
        unknown = set(states) - STATE_PROXY.keys()
        if unknown:
            raise EIAError(f"Missing EIA-930 demand-shape proxies for {', '.join(sorted(unknown))}.")
        proxies = {state: STATE_PROXY[state] for state in states}
    by_ba = {ba: _shape(ba, year, offset_h, key) for ba in sorted(set(proxies.values()))}
    return (
        {season: {state: by_ba[ba][0][season] for state, ba in proxies.items()}
         for season in ("summer", "winter", "shoulder")},
        dict(source="EIA-930", year=year, utc_offset_h=offset_h, state_proxies=proxies,
             complete_days_by_ba={ba: counts for ba, (_, counts) in by_ba.items()}),
    )


def attach_shapes(profiles, shapes, step_h):
    """Add EIA organic factors without changing any weather profile fields."""
    def block_mean(values):
        hourly = np.asarray(values).reshape(-1, step_h).mean(axis=1)
        return np.repeat(hourly, step_h)

    return {day: dict(p, organic_load_by_state={
        state: block_mean(values) for state, values in shapes[p.get("base", day)].items()
    }) for day, p in profiles.items()}
