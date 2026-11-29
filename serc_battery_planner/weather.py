"""Weather-driven profiles on representative days.

DEFAULT PROFILES ARE STYLISED CLIMATOLOGY, NOT MEASURED DATA. They encode the qualitative
differences between SERC sub-regions (Florida is sunnier than Tennessee/Virginia, winter peaks
are double-humped, wind is weak and mostly nocturnal). To use real data, call
`load_weather_csv()` with hourly capacity factors built from NREL NSRDB / ERA5 / EIA-930 -
see README ("Plugging in real weather data").

Representative days: summer peak, winter peak, shoulder (spring/fall) with day-weights that sum to 365.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as C

DAYS = {"summer": 100, "winter": 90, "shoulder": 175}   # days/yr each representative day stands for
SEASONS = list(DAYS)

# typical SE-US weekday load shapes (fraction of that season's daily peak), hour-ending 1..24
_SHAPE = {
    "summer": [0.68, 0.64, 0.61, 0.59, 0.58, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90,
               0.94, 0.97, 0.99, 1.00, 1.00, 0.99, 0.96, 0.92, 0.88, 0.82, 0.76, 0.71],
    "winter": [0.78, 0.75, 0.73, 0.72, 0.74, 0.80, 0.90, 0.97, 1.00, 0.95, 0.90, 0.86,
               0.83, 0.80, 0.78, 0.78, 0.81, 0.88, 0.96, 0.99, 0.97, 0.92, 0.86, 0.81],
    "shoulder": [0.78, 0.74, 0.72, 0.71, 0.72, 0.77, 0.86, 0.95, 0.99, 0.97, 0.94, 0.92,
                 0.91, 0.90, 0.90, 0.91, 0.93, 0.97, 1.00, 0.99, 0.95, 0.90, 0.85, 0.81],
}
LOAD_SHAPE = {k: np.array(v) for k, v in _SHAPE.items()}
# season peak relative to the case's (summer) peak; winter growth is faster in the LTRA
SEASON_PEAK_RATIO = {"summer": 1.00, "winter": 0.90, "shoulder": 0.72}
WINTER_GROWTH_BONUS = 1.15       # winter organic growth runs ~15% faster than summer (LTRA: 245 vs 224 GW)
# large loads (data centres) are nearly flat, slightly higher when hot
LARGE_SHAPE = {"summer": np.full(24, 0.97), "winter": np.full(24, 0.93), "shoulder": np.full(24, 0.93)}

# stylised regional clear-sky "cloudiness" multipliers on solar output, by season
_SOLAR_REGION = {
    "SERC-Florida":   {"summer": 0.80, "winter": 0.88, "shoulder": 0.90},
    "SERC-Southeast": {"summer": 0.78, "winter": 0.78, "shoulder": 0.82},
    "SERC-East":      {"summer": 0.76, "winter": 0.70, "shoulder": 0.78},
    "SERC-Central":   {"summer": 0.74, "winter": 0.62, "shoulder": 0.74},
}
_SUNRISE = {"summer": 6.0, "winter": 7.2, "shoulder": 6.6}
_DAYLEN = {"summer": 14.0, "winter": 10.2, "shoulder": 12.2}
_WIND_MEAN = {"summer": 0.16, "winter": 0.30, "shoulder": 0.28}


def solar_cf(region: str, season: str) -> np.ndarray:
    h = np.arange(24) + 0.5
    x = (h - _SUNRISE[season]) / _DAYLEN[season]
    xc = np.clip(x, 0.0, 1.0)
    clear = np.where((x > 0) & (x < 1), np.sin(np.pi * xc) ** 1.15, 0.0)
    return 0.95 * clear * _SOLAR_REGION[region][season]


def wind_cf(season: str) -> np.ndarray:
    h = np.arange(24)
    return np.clip(_WIND_MEAN[season] * (1 + 0.45 * np.cos(2 * np.pi * (h - 2) / 24)), 0, 1)


# --- stress scenarios: (load multiplier, thermal availability multiplier, solar multiplier)
STRESS = {
    "Normal weather":                  dict(load=1.00, thermal=1.00, solar=1.00, seasons=SEASONS),
    "Heat wave (summer +6% load)":     dict(load=1.06, thermal=0.97, solar=1.00, seasons=["summer"]),
    "Polar vortex (winter +12% load)": dict(load=1.12, thermal=0.90, solar=0.80, seasons=["winter"]),
}


def build_profiles(stress: str = "Normal weather", custom: dict | None = None) -> dict:
    """Return {season: dict(load={region: arr24}, large=arr24, solar={region: arr24}, wind=arr24,
    peak_ratio, load_mult, thermal_mult, solar_mult, days)} for the chosen stress scenario.
    Optional keys read by optimizer.build_inputs when real weather is used (weather_data.py): base (season an extra
    day belongs to), cell ((N,) weather cell of each node) and per-cell arrays of shape (cells, 24): solar_c, wind_c,
    load_c (demand multiplier), fuel_c ({fuel: capability multiplier}), line_c (line-rating multiplier)."""
    s = STRESS[stress]
    out = {}
    for season in SEASONS:
        st_on = season in s["seasons"]
        out[season] = dict(
            load=LOAD_SHAPE[season], large=LARGE_SHAPE[season],
            solar={r: solar_cf(r, season) for r in _SOLAR_REGION},
            wind=wind_cf(season),
            peak_ratio=SEASON_PEAK_RATIO[season],
            load_mult=s["load"] if st_on else 1.0,
            thermal_mult=s["thermal"] if st_on else 1.0,
            solar_mult=s["solar"] if st_on else 1.0,
            days=DAYS[season],
        )
    if custom:  # user-supplied real data overrides (see load_weather_csv and weather_data.py)
        for season, d in custom.items():
            if season not in out:                 # an extra day (e.g. "cold_event"): starts as a copy of its base season
                out[season] = dict(out[d.get("base", "shoulder")])
            out[season].update(d)
    return out


def load_weather_csv(path: str) -> dict:
    """Load real hourly capacity factors. CSV columns: season (summer|winter|shoulder), hour (1-24),
    region (SERC-East|...), solar_cf, wind_cf (optional: load_shape). One row per season/hour/region.
    Typical workflow: pull NSRDB PSM3 hourly irradiance for a few points per sub-region, convert to
    PV capacity factor (e.g. with pvlib), then take the mean day of the top-load days per season."""
    df = pd.read_csv(path)
    out = {}
    for season, g in df.groupby("season"):
        solar = {r: gg.sort_values("hour").solar_cf.to_numpy() for r, gg in g.groupby("region")}
        d = dict(solar=solar)
        if "wind_cf" in g:
            d["wind"] = g.groupby("hour").wind_cf.mean().sort_index().to_numpy()
        if "load_shape" in g:
            d["load"] = g.groupby("hour").load_shape.mean().sort_index().to_numpy()
        out[season] = d
    return out


def region_of_state(state: str) -> str:
    return C.SUBREGION.get(state, "SERC-Southeast")
