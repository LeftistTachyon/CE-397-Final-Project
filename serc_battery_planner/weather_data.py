"""Real hourly weather, varying across the grid -> constraints of the optimisation.

    profiles, info = weather_data.profiles_for_case(case, year=2022, cover=0.25, pick="date", date="2022-12-23", step_h=2)
    scen = optimizer.Scenario(seasons=tuple(profiles), ...)
    siting.run_study(case, scen, spec, profiles=profiles)

WHERE. Every substation takes the weather of the grid cell it sits in. The cells are 0.25 degrees (about 25 km, the
native grid of the ERA5 reanalysis and roughly the size of a county in the Southeast), or 0.5 / 1 degree, or one
single location for the whole case. Finer than 0.25 degrees would only repeat the same ERA5 numbers.

WHAT THE WEATHER CONSTRAINS (see optimizer.build_inputs)
  solar / wind upper bounds   capacity factor at each plant's own cell                                  (every day)
  line limits, per hour       ambient-adjusted rating, set by the hotter end of each line               (every day)
  demand (right-hand side)    heating / cooling response at each load's cell, relative to its design day (event days)
  gas and coal upper bounds   hot-weather gas derate and hard-freeze outages at each plant's cell        (event days)

WHICH DAYS. One reference point (the load centre of the case) picks the dates; every cell then uses the SAME dates,
so the weather pattern across the map is one that really happened.
  design days   summer = mean day of the hottest 5-day spell of the chosen year, winter = coldest 5-day spell,
                shoulder = the spring/autumn spell closest to the median. The stock load shapes and availabilities
                already stand for such days, so demand and thermal plant are left as calibrated on them.
  event days    real past days added on top: the coldest and hottest day in the record, or a date you choose.

HOW MUCH AN EVENT COUNTS. Not a guess: the reference point's daily record (2000 to last year by default) is scanned
and the event day is weighted by how many days per year were at least that cold (or hot). The weight is taken out of
the event's season, so the year still adds up to 365 days.

Source: Open-Meteo historical weather API (ERA5), the service the team's hawaii_hourly_profiles.py already uses.
Free for non-commercial use, no key, CC BY 4.0. Everything downloaded is cached in data/weather_cache.
Every response coefficient is an ASSUMPTION in config.WEATHER.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

import config as C
import weather as W

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
SOURCE = "Open-Meteo historical weather API (ERA5 reanalysis)"
ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "data" / "weather_cache"
BUNDLE_DIR = ROOT / "data" / "weather_events"        # real past-event weather shipped with the project (no download)
EVENTS_CSV = ROOT / "data" / "historic_events.csv"
COLS = ["temp_c", "ghi_wm2", "wind_ms"]
MONTH_SEASON = {12: "winter", 1: "winter", 2: "winter", 6: "summer", 7: "summer", 8: "summer", 9: "summer"}
PICKS = {"events": "Design days + the past events you select (bundled real data)",
         "severity": "Design days + one real past day per severity level (bundled real data)",
         "design": "Design days only (typical hot, cold and mild spell)",
         "record": "Design days + the coldest and hottest day on record",
         "date": "Design days + a past event you choose"}
GRID_CHOICES = (0.25, 0.5, 1.0)          # degrees; 0.25 is the ERA5 grid itself
MAX_POINTS = 800                         # more than this is too slow for the free weather service
BATCH = 50                               # locations per request

_progress = lambda msg: None             # noqa: E731  (the web server replaces this to show download progress)


def set_progress(fn):
    global _progress
    _progress = fn or (lambda msg: None)


class WeatherError(RuntimeError):
    """Raised with a message that is safe and useful to show to the user."""


def last_full_year() -> int:
    return _dt.date.today().year - 1


def std_offset_hours(lon: float) -> int:
    """Local standard time from longitude (no daylight saving): Memphis -90 -> UTC-6."""
    return int(round(lon / 15.0))


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def _get_json(url: str, params: dict, timeout: float = 60.0, waits: int = 8):
    """GET with patience for the free tier's per-minute limit (HTTP 429): wait a minute and try again."""
    req = Request(url + "?" + urlencode(params), headers={"User-Agent": "serc-battery-planner (class project)"})
    for attempt in range(waits + 1):
        try:
            with urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except HTTPError as e:
            try:
                reason = str(json.load(e).get("reason", ""))
            except Exception:
                reason = ""
            if e.code == 429 and attempt < waits and not any(k in reason.lower() for k in ("hourly", "daily")):
                _progress("Weather service is asking us to slow down; waiting one minute, then continuing…")
                time.sleep(61)
                continue
            if e.code == 429:
                raise WeatherError("The free weather service's usage limit was reached. Everything downloaded so far is saved; "
                                   f"run again in an hour (or choose a coarser weather grid). {reason}".strip()) from None
            raise WeatherError(f"The weather service rejected the request (HTTP {e.code}). {reason}".strip()) from None
        except (URLError, TimeoutError, OSError) as e:
            raise WeatherError("Could not reach the weather service (open-meteo.com). Check the internet connection, "
                               f"or supply your own hourly CSV (see README). Detail: {getattr(e, 'reason', e)}") from None


def parse_open_meteo(data: dict, lon: float | None = None, year: int | None = None, offset_h: int | None = None) -> pd.DataFrame:
    """One location's Open-Meteo archive JSON (times in GMT) -> hourly frame in local standard time, hour-beginning.
    Irradiance is labelled at the END of the hour it is averaged over, so it is shifted back one hour
    (same convention as hawaii_hourly_profiles.py). Only complete 24-hour days are kept."""
    h = data.get("hourly") or {}
    need = ["time", "temperature_2m", "shortwave_radiation", "wind_speed_100m"]
    if any(k not in h for k in need):
        raise WeatherError("Unexpected reply from the weather service (missing hourly fields).")
    off = std_offset_hours(lon) if offset_h is None else int(offset_h)
    t = pd.DatetimeIndex(pd.to_datetime(h["time"])) + pd.Timedelta(hours=off)
    temp = pd.Series(pd.to_numeric(h["temperature_2m"], errors="coerce"), index=t)
    wind = pd.Series(pd.to_numeric(h["wind_speed_100m"], errors="coerce"), index=t)
    ghi = pd.Series(pd.to_numeric(h["shortwave_radiation"], errors="coerce"), index=t - pd.Timedelta(hours=1))
    df = pd.DataFrame({"temp_c": temp, "ghi_wm2": ghi, "wind_ms": wind}).dropna()
    return _complete_days(df, year)


def _complete_days(df: pd.DataFrame, year: int | None = None) -> pd.DataFrame:
    df = df[~df.index.duplicated()].sort_index()
    if year is not None:
        df = df[df.index.year == year]
    n = df.groupby(df.index.normalize()).temp_c.transform("size")
    df = df[n == 24]
    if not len(df):
        raise WeatherError("No complete days of weather data for that location and period.")
    return df


def fetch_range(lats, lons, start, end, offset_h: int, what: str = "weather") -> list[pd.DataFrame]:
    """Hourly weather for many points over local days start..end (inclusive). One frame per point, same order.
    Several points travel in one request; one spare day each side covers the shift from GMT to local time."""
    lats, lons = np.round(np.atleast_1d(lats).astype(float), 3), np.round(np.atleast_1d(lons).astype(float), 3)
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    out = []
    for i in range(0, len(lats), BATCH):
        if len(lats) > 1:
            _progress(f"Downloading {what}: {min(i + BATCH, len(lats))} of {len(lats)} weather points…")
        data = _get_json(ARCHIVE_URL, {
            "latitude": ",".join(f"{x:g}" for x in lats[i:i + BATCH]), "longitude": ",".join(f"{x:g}" for x in lons[i:i + BATCH]),
            "start_date": str((start - pd.Timedelta(days=1)).date()), "end_date": str((end + pd.Timedelta(days=1)).date()),
            "models": "era5", "wind_speed_unit": "ms", "hourly": "temperature_2m,shortwave_radiation,wind_speed_100m"})
        data = data if isinstance(data, list) else [data]                # one object per location (a bare object if only one)
        if len(data) != len(lats[i:i + BATCH]):
            raise WeatherError("Unexpected reply from the weather service (wrong number of locations).")
        for d in data:
            df = parse_open_meteo(d, offset_h=offset_h)
            out.append(df[(df.index >= start) & (df.index < end + pd.Timedelta(days=1))])
    return out


def _fetch_raw(lats, lons, start, end, what: str = "weather") -> dict:
    """Raw GMT hours for many points, start..end inclusive, as int16 arrays (points, hours): T (deg C x10),
    G (W/m2), W (m/s x10). The storage format of the bundled past-event weather (tools/build_weather_bundle.py)."""
    lats, lons = np.round(np.atleast_1d(lats).astype(float), 3), np.round(np.atleast_1d(lons).astype(float), 3)
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    hours = (int((end - start).days) + 1) * 24
    out = {v: np.empty((len(lats), hours), np.int16) for v in "TGW"}
    for i in range(0, len(lats), BATCH):
        _progress(f"Downloading {what}: {min(i + BATCH, len(lats))} of {len(lats)} weather points…")
        data = _get_json(ARCHIVE_URL, {
            "latitude": ",".join(f"{x:g}" for x in lats[i:i + BATCH]), "longitude": ",".join(f"{x:g}" for x in lons[i:i + BATCH]),
            "start_date": str(start.date()), "end_date": str(end.date()),
            "models": "era5", "wind_speed_unit": "ms", "hourly": "temperature_2m,shortwave_radiation,wind_speed_100m"})
        data = data if isinstance(data, list) else [data]
        for j, d in enumerate(data):
            h = d["hourly"]
            if len(h["time"]) != hours:
                raise WeatherError("Unexpected reply from the weather service (wrong number of hours).")
            out["T"][i + j] = np.round(np.asarray(h["temperature_2m"], float) * 10)
            out["G"][i + j] = np.round(np.asarray(h["shortwave_radiation"], float))
            out["W"][i + j] = np.round(np.asarray(h["wind_speed_100m"], float) * 10)
    return out


def fetch_hourly(lat: float, lon: float, year: int, cache_dir: Path | str | None = None, offset_h: int | None = None) -> pd.DataFrame:
    """One calendar year of hourly temperature (deg C), global horizontal irradiance (W/m2) and 100 m wind speed
    (m/s) at one point, in local standard time. Downloaded once, then read from data/weather_cache."""
    lat, lon, year = float(lat), float(lon), int(year)
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise WeatherError("Latitude must be between -90 and 90, longitude between -180 and 180.")
    if not (1950 <= year <= last_full_year()):
        raise WeatherError(f"Weather year must be between 1950 and {last_full_year()} (the last complete year).")
    lat, lon = round(lat, 2), round(lon, 2)
    off = std_offset_hours(lon) if offset_h is None else int(offset_h)
    cache = Path(cache_dir) if cache_dir else CACHE_DIR
    f = cache / f"point_{lat:+.2f}_{lon:+.2f}_{year}_utc{off:+d}.csv"
    if f.exists():
        return load_hourly_csv(f)
    df = fetch_range([lat], [lon], f"{year}-01-01", f"{year}-12-31", off)[0]
    if df.index.normalize().nunique() < 350:
        raise WeatherError(f"The weather service returned only {df.index.normalize().nunique()} complete days for {year}.")
    try:
        cache.mkdir(parents=True, exist_ok=True)
        df.round(2).to_csv(f, index_label="time")
    except OSError:
        pass                                                                    # read-only folder: just skip the cache
    return df


def load_hourly_csv(path: str | Path) -> pd.DataFrame:
    """Your own hourly weather (NSRDB, a met station, ...). Columns: time (local standard time, hour-beginning),
    temp_c, ghi_wm2, wind_ms (wind at hub height, about 100 m). Whole days only are used."""
    df = pd.read_csv(path)
    miss = [c for c in ["time"] + COLS if c not in df.columns]
    if miss:
        raise WeatherError(f"Weather CSV is missing column(s): {', '.join(miss)}. Needed: time, temp_c, ghi_wm2, wind_ms.")
    df["time"] = pd.to_datetime(df["time"])
    df = df.set_index("time")[COLS].apply(pd.to_numeric, errors="coerce").dropna()
    return _complete_days(df)


def geocode(name: str, count: int = 5) -> list[dict]:
    """Place name -> [{name, lat, lon}] using Open-Meteo's geocoding service."""
    name = str(name).strip()[:80]
    if len(name) < 2:
        return []
    data = _get_json(GEOCODE_URL, {"name": name, "count": int(count), "language": "en", "format": "json"}, timeout=20)
    out = []
    for r in data.get("results") or []:
        label = ", ".join(str(r[k]) for k in ("name", "admin1", "country_code") if r.get(k))
        out.append(dict(name=label, lat=round(float(r["latitude"]), 4), lon=round(float(r["longitude"]), 4)))
    return out


# ---------------------------------------------------------------------------
# Weather -> physical quantities (all coefficients in config.WEATHER; all work on arrays of any shape)
# ---------------------------------------------------------------------------
def solar_cf(ghi, temp_c) -> np.ndarray:
    """PV output per MW of nameplate: irradiance x system losses x cell-temperature derate (GHI proxy: no tilt/tracking)."""
    P = C.WEATHER
    ghi, temp_c = np.asarray(ghi, float), np.asarray(temp_c, float)
    cell = temp_c + P["pv_cell_rise_per_wm2"] * ghi
    return np.clip(ghi / 1000.0 * P["pv_system_eff"] * (1 + P["pv_temp_coeff_per_c"] * (cell - 25.0)), 0.0, 1.0)


def wind_cf(speed) -> np.ndarray:
    """Cubic ramp between cut-in and rated speed, zero above cut-out (same proxy as hawaii_hourly_profiles.py)."""
    P = C.WEATHER
    v = np.asarray(speed, float)
    ci, ra = P["wind_cut_in_ms"], P["wind_rated_ms"]
    return np.where(v < P["wind_cut_out_ms"], np.clip((v ** 3 - ci ** 3) / (ra ** 3 - ci ** 3), 0.0, 1.0), 0.0)


def load_index(temp_c) -> np.ndarray:
    """Weather-sensitive demand, as a multiple of demand at the balance temperature (cooling above, heating below)."""
    P = C.WEATHER
    t = np.asarray(temp_c, float)
    return 1 + P["cooling_per_c"] * np.clip(t - P["balance_temp_c"], 0, None) + P["heating_per_c"] * np.clip(P["balance_temp_c"] - t, 0, None)


def _freeze_loss(t):
    P = C.WEATHER
    return P["freeze_outage_per_c"] * np.clip(P["freeze_start_c"] - t, 0, None)


def gas_index(temp_c) -> np.ndarray:
    """Gas-fired capability vs ISO conditions: loses output when hot (air density) and in hard freezes (fuel / freezing)."""
    P = C.WEATHER
    t = np.asarray(temp_c, float)
    hot = P["gas_hot_derate_per_c"] * np.clip(t - P["gas_iso_temp_c"], 0, None)
    return np.clip(1 - hot - _freeze_loss(t), P["thermal_floor"], 1.0)


def coal_index(temp_c) -> np.ndarray:
    return np.clip(1 - _freeze_loss(np.asarray(temp_c, float)), C.WEATHER["thermal_floor"], 1.0)


def line_rating_mult(temp_c) -> np.ndarray:
    """Ambient-adjusted rating: I ~ sqrt(Tconductor_max - Tambient), relative to the ambient the case ratings assume.
    Air temperature only; wind cooling and solar heating (dynamic line rating) are not modelled."""
    P = C.WEATHER
    t = np.asarray(temp_c, float)
    tc, tb = P["conductor_max_c"], P["rating_ambient_c"]
    lo, hi = P["line_rating_clip"]
    return np.clip(np.sqrt(np.clip(tc - t, 1.0, None) / (tc - tb)), lo, hi)


def _block_mean(a: np.ndarray, step: int) -> np.ndarray:
    """Average the last axis (24 hours) over each model period (the optimiser samples hour 0, step, 2*step ...)."""
    a = np.asarray(a, float)
    if step <= 1:
        return a
    return a.reshape(a.shape[:-1] + (24 // step, step)).mean(axis=-1).repeat(step, axis=-1)


# ---------------------------------------------------------------------------
# Where: weather cells
# ---------------------------------------------------------------------------
def grid_cells(lat, lon, weight=None, res: float = 0.25) -> dict:
    """Snap every node to a res-degree weather cell. Returns dict(cell (N,), lat (C,), lon (C,), w (C,), res)."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    w = np.ones(len(lat)) if weight is None else np.asarray(weight, float).clip(min=0)
    key = np.stack([np.round(lat / res).astype(int), np.round(lon / res).astype(int)], axis=1)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    return dict(cell=inv, lat=uniq[:, 0] * res, lon=uniq[:, 1] * res, w=np.bincount(inv, weights=w, minlength=len(uniq)) + 1e-9, res=float(res))


def one_cell(n_nodes: int, lat: float, lon: float) -> dict:
    return dict(cell=np.zeros(n_nodes, int), lat=np.array([float(lat)]), lon=np.array([float(lon)]), w=np.ones(1), res=0.0)


def case_centre(case: dict) -> tuple[float, float]:
    """Load-weighted centre of the case (the reference point that picks the dates and supplies the record)."""
    n = case["nodes"]
    w = np.asarray(case["load_mw"], float).clip(min=0) + 1e-6
    return round(float(np.average(n.lat, weights=w)), 2), round(float(np.average(n.lon, weights=w)), 2)


def grid_options(case: dict) -> list[dict]:
    """The grid resolutions worth offering for this case, with the number of weather points each needs."""
    n = case["nodes"]
    if "lat" not in n.columns:
        return []
    out = []
    for res in GRID_CHOICES:
        k = len(grid_cells(n.lat, n.lon, None, res)["lat"])
        if k <= MAX_POINTS:
            out.append(dict(res=res, points=k, km=int(round(res * 111))))
    return out


# ---------------------------------------------------------------------------
# Sources of weather: the download, or one hourly table (your CSV / tests)
# ---------------------------------------------------------------------------
class OpenMeteoSource:
    """Weather from the Open-Meteo archive for a set of cells, with one reference point for dates and the record."""

    def __init__(self, cells: dict, ref_lat: float, ref_lon: float, cache_dir: Path | str | None = None,
                 record_start: int | None = None):
        self.cells, self.ref_lat, self.ref_lon = cells, round(float(ref_lat), 2), round(float(ref_lon), 2)
        self.offset_h = std_offset_hours(self.ref_lon)                  # one clock for the whole case
        self.cache = Path(cache_dir) if cache_dir else CACHE_DIR
        self.record_years = (int(record_start or C.WEATHER["record_start_year"]), last_full_year())
        self.label = SOURCE

    def ref_year(self, year: int) -> pd.DataFrame:
        return fetch_hourly(self.ref_lat, self.ref_lon, year, self.cache, self.offset_h)

    def record(self) -> pd.Series:
        """Daily mean temperature at the reference point over the whole record (one cached file per year)."""
        y0, y1 = self.record_years
        parts = []
        for y in range(y0, y1 + 1):
            _progress(f"Reading the temperature record at the reference point: {y} ({y0}-{y1})…")
            parts.append(_daily_mean(self.ref_year(y)))
        return pd.concat(parts)

    def window(self, start, ndays: int, what: str = "weather") -> dict:
        """{var: array (C, ndays, 24)} for local days start .. start+ndays-1 at every cell (cached per window)."""
        start = pd.Timestamp(start).normalize()
        end = start + pd.Timedelta(days=ndays - 1)
        if end.date() > _dt.date.today() - _dt.timedelta(days=7):
            raise WeatherError(f"{end.date()} is too recent: the weather archive runs about a week behind.")
        lat, lon = self.cells["lat"], self.cells["lon"]
        sig = hashlib.sha1(np.round(np.r_[lat, lon], 3).tobytes()).hexdigest()[:10]
        f = self.cache / f"grid_{len(lat)}pt_{sig}_{start.date()}_{ndays}d_utc{self.offset_h:+d}.npz"
        if f.exists():
            z = np.load(f)
            return {c: z[c] for c in COLS}
        frames = fetch_range(lat, lon, start, end, self.offset_h, what)
        out = {c: np.empty((len(lat), ndays, 24)) for c in COLS}
        for i, df in enumerate(frames):
            if len(df) != ndays * 24:
                raise WeatherError(f"The weather service returned incomplete data for {start.date()} at {lat[i]:.2f}, {lon[i]:.2f}.")
            for c in COLS:
                out[c][i] = df[c].to_numpy().reshape(ndays, 24)
        try:
            self.cache.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(f, **{c: out[c].astype(np.float32) for c in COLS})
        except OSError:
            pass
        return out


class FrameSource:
    """Weather from one hourly table (your CSV, or a test fixture). The same table is used for every cell;
    `cell_temp_offset` (deg C per cell) can add a spatial pattern for tests."""

    def __init__(self, hourly: pd.DataFrame, cells: dict | None = None, cell_temp_offset=None, label: str = "hourly CSV"):
        self.df, self.cells, self.label = hourly, cells or one_cell(1, 0.0, 0.0), label
        self.shift = np.zeros(len(self.cells["lat"])) if cell_temp_offset is None else np.asarray(cell_temp_offset, float)
        yrs = self.df.index.year
        self.record_years = (int(yrs.min()), int(yrs.max()))

    def ref_year(self, year: int | None) -> pd.DataFrame:
        df = self.df if year is None else self.df[self.df.index.year == int(year)]
        if df.index.normalize().nunique() < 300:
            raise WeatherError(f"The weather table has too few days in {year} (a full year is needed).")
        return df

    def record(self) -> pd.Series:
        return _daily_mean(self.df)

    def window(self, start, ndays: int, what: str = "weather") -> dict:
        start = pd.Timestamp(start).normalize()
        df = self.df[(self.df.index >= start) & (self.df.index < start + pd.Timedelta(days=ndays))]
        if len(df) != ndays * 24:
            raise WeatherError(f"No complete weather for {start.date()} (+{ndays - 1} days) in the data.")
        out = {c: np.repeat(df[c].to_numpy().reshape(1, ndays, 24), len(self.shift), axis=0) for c in COLS}
        out["temp_c"] = out["temp_c"] + self.shift[:, None, None]
        return out


def _daily_mean(hourly: pd.DataFrame) -> pd.Series:
    return hourly.temp_c.groupby(hourly.index.normalize()).mean()


# ---------------------------------------------------------------------------
# Which days: design spells and real past events
# ---------------------------------------------------------------------------
def _season_of(day: pd.Timestamp) -> str:
    return MONTH_SEASON.get(day.month, "shoulder")


def design_spells(daily: pd.Series, n: int | None = None, exclude=()) -> dict:
    """{season: first day of its design spell}. Hottest n-day run in summer, coldest in winter, the spring/autumn run
    closest to the median. Runs are consecutive days inside the season. Runs containing a day in `exclude` are skipped,
    so a rare event that is modelled as its own day does not also become the everyday design day."""
    n = int(n or C.WEATHER["design_spell_days"])
    days = daily.index
    t = daily.to_numpy()
    seas = np.array([_season_of(d) for d in days])
    bad = np.isin(days, pd.DatetimeIndex(list(exclude))) if len(exclude) else np.zeros(len(days), bool)
    runs = {s: [] for s in W.SEASONS}
    for i in range(len(days) - n + 1):
        s = seas[i]
        if (seas[i:i + n] == s).all() and (days[i + n - 1] - days[i]).days == n - 1 and not bad[i:i + n].any():
            runs[s].append((float(t[i:i + n].mean()), i))
    out = {}
    for s, r in runs.items():
        if not r:
            raise WeatherError(f"The weather data has no complete {n}-day {s} spell; a full year is needed.")
        r.sort()
        out[s] = days[r[-1][1] if s == "summer" else r[0][1] if s == "winter" else r[len(r) // 2][1]]
    return out


def event_frequency(record: pd.Series, day, kind: str | None = None) -> dict:
    """How often the record saw a day at least as severe as `day`: dict(kind, mean_c, n_days, years, days_per_year).
    Cold events count days at least as cold, hot events days at least as hot (daily mean at the reference point)."""
    day = pd.Timestamp(day).normalize()
    if day not in record.index:
        raise WeatherError(f"{day.date()} is not in the temperature record ({record.index[0].date()} to {record.index[-1].date()}).")
    m = float(record[day])
    kind = kind or ("cold" if m < C.WEATHER["balance_temp_c"] else "hot")
    n = int((record <= m).sum() if kind == "cold" else (record >= m).sum())
    years = max(len(record) / 365.25, 1.0)
    return dict(kind=kind, mean_c=round(m, 1), n_days=n, years=round(years, 1), days_per_year=max(n, 1) / years)


def _binned_events(record: pd.Series, event_list: list) -> list:
    """[(key, day, frequency dict)] for several selected past events. Each event's weight is the number of record days
    at least as severe as it, MINUS those already claimed by a more severe selected event of the same kind, so
    selecting several cold events never counts the same days twice."""
    out, seen = [], set()
    for kind in ("cold", "hot"):
        sel = []
        for e in event_list:
            d = pd.Timestamp(e["day"]).normalize()
            if d in seen or d not in record.index:
                if d not in record.index:
                    raise WeatherError(f"{d.date()} is not in the temperature record.")
                continue
            k = e.get("kind") if e.get("kind") in ("cold", "hot") else ("cold" if record[d] < C.WEATHER["balance_temp_c"] else "hot")
            if k == kind:
                sel.append((e, d, event_frequency(record, d, kind)))
                seen.add(d)
        sel.sort(key=lambda x: x[2]["n_days"])                 # most severe (fewest days as severe) first
        claimed = 0
        for e, d, f in sel:
            f["bin_days"] = max(f["n_days"] - claimed, 1)
            claimed = max(claimed, f["n_days"])
            f["days_per_year"] = f["bin_days"] / f["years"]
            f["name"], f["source"] = e.get("name"), e.get("source")
            out.append((str(e["id"]), d, f))
    order = {str(e["id"]): i for i, e in enumerate(event_list)}
    return sorted(out, key=lambda x: order[x[0]])


def severity_scenarios(record: pd.Series, event_list: list, max_level: int | None = None) -> dict:
    """Past events turned into severity scenarios.

    The record's cold days and hot days are each split into levels by return period (config WEATHER["severity_levels"]).
    A day's return period is the years of record divided by the number of years whose coldest (hottest) day was at least
    as severe. Each level is represented by ONE real past day from `event_list` whose temperature falls in the level, and
    it counts for every record day in that level (days per year), so the levels never overlap. A level with no bundled
    day is reported with event=None, and levels above `max_level` are left out; their days stay with the design day.

    Returns dict(levels=[...], unused=[...], years). Each level: kind, level, name, rp_min, rp_max, temp_from_c,
    temp_to_c, n_days, days_per_year, event (dict or None)."""
    levels = list(C.WEATHER["severity_levels"])
    years_idx = record.index.year
    n_years = len(np.unique(years_idx))
    span = max(len(record) / 365.25, 1.0)
    out, used = [], set()
    cand = []
    for e in event_list:
        d = pd.Timestamp(e["day"]).normalize()
        if d not in record.index:
            raise WeatherError(f"{d.date()} is not in the temperature record.")
        k = e.get("kind") if e.get("kind") in ("cold", "hot") else ("cold" if record[d] < C.WEATHER["balance_temp_c"] else "hot")
        cand.append((e, d, k, float(record[d])))
    for kind in ("cold", "hot"):
        sgn = 1.0 if kind == "cold" else -1.0                     # work on "severity" = sgn * temperature, smaller = worse
        sev = sgn * record.to_numpy(float)
        ann = np.sort((sgn * record).groupby(years_idx).min().to_numpy(float))        # each year's worst day, worst first
        thr = []                                                  # severity threshold of each level (None = no such level)
        for _, rp in levels:
            k = int(np.floor(n_years / rp + 1e-9))
            thr.append(float(ann[k - 1]) if k >= 1 else None)
        for i, (name, rp) in enumerate(levels):
            if thr[i] is None or (max_level is not None and i + 1 > max_level):
                continue
            nxt = next((t for t in thr[i + 1:] if t is not None), None)
            nxt = nxt if (nxt is not None and nxt < thr[i]) else None
            inside = (sev <= thr[i]) & ((sev > nxt) if nxt is not None else True)
            n = int(inside.sum())
            mid = float(np.median(sev[inside])) if n else thr[i]
            fits = [(abs(sgn * m - mid), e, d, m) for e, d, k, m in cand
                    if k == kind and sgn * m <= thr[i] and (nxt is None or sgn * m > nxt)]
            fits.sort(key=lambda x: x[0])
            ev = None
            if fits:
                _, e, d, m = fits[0]
                used.add(str(e["id"]))
                yrs_as_bad = int((ann <= sgn * m).sum())
                ev = dict(id=str(e["id"]), day=str(d.date()), mean_c=round(m, 1), name=e.get("name"), source=e.get("source"),
                          return_period_years=round(n_years / max(yrs_as_bad, 1), 1))
            out.append(dict(kind=kind, level=i + 1, name=name, rp_min=rp,
                            rp_max=levels[i + 1][1] if (nxt is not None and i + 1 < len(levels)) else None,
                            temp_from_c=round(sgn * thr[i], 1), temp_to_c=None if nxt is None else round(sgn * nxt, 1),
                            n_days=n, days_per_year=n / span, event=ev))
    unused = [dict(id=str(e["id"]), name=e.get("name"), day=str(d.date()), kind=k, mean_c=round(m, 1)) for e, d, k, m in cand
              if str(e["id"]) not in used]
    return dict(levels=out, unused=unused, years=n_years)


def named_events() -> pd.DataFrame:
    """Past events with sources (data/historic_events.csv). `modelled` = this LP can represent the mechanism."""
    if not EVENTS_CSV.exists():
        return pd.DataFrame(columns=["name", "start", "end", "kind", "modelled", "source", "note"])
    df = pd.read_csv(EVENTS_CSV, parse_dates=["start", "end"])
    df["modelled"] = df.modelled.astype(str).str.lower().isin(["1", "true", "yes"])
    return df


def record_events(record: pd.Series, top: int = 6, gap_days: int = 5) -> dict:
    """The worst real days in the record, for the "past event" list: `top` coldest and hottest days that are at least
    `gap_days` apart (so one cold spell shows once), each with its frequency; plus the sourced named events."""
    def extremes(kind):
        order = record.sort_values(ascending=(kind == "cold"))
        picked = []
        for d in order.index:
            if all(abs((d - p).days) >= gap_days for p in picked):
                picked.append(d)
            if len(picked) >= top:
                break
        return picked

    named = named_events()

    def name_of(d):
        hit = named[(named.start - pd.Timedelta(days=1) <= d) & (d <= named.end + pd.Timedelta(days=1))]
        return str(hit.name.iloc[0]) if len(hit) else None

    events = []
    for kind in ("cold", "hot"):
        for rank, d in enumerate(extremes(kind), 1):
            f = event_frequency(record, d, kind)
            events.append(dict(date=str(d.date()), kind=kind, rank=rank, mean_c=f["mean_c"], n_days=f["n_days"],
                               days_per_year=round(f["days_per_year"], 3), name=name_of(d)))
    have = {e["date"] for e in events}
    skipped = []
    for r in named.itertuples():
        if not r.modelled:
            skipped.append(dict(name=r.name, start=str(r.start.date()), end=str(r.end.date()), note=str(r.note), source=str(r.source)))
            continue
        win = record[(record.index >= r.start) & (record.index <= r.end)]
        if not len(win):
            continue
        d = win.idxmin() if r.kind == "cold" else win.idxmax()                 # the worst day of the event at this location
        if str(d.date()) not in have:
            f = event_frequency(record, d, r.kind)
            events.append(dict(date=str(d.date()), kind=r.kind, rank=None, mean_c=f["mean_c"], n_days=f["n_days"],
                               days_per_year=round(f["days_per_year"], 3), name=str(r.name)))
    return dict(events=events, not_modelled=skipped,
                record=[str(record.index[0].date()), str(record.index[-1].date())], years=round(len(record) / 365.25, 1))


# ---------------------------------------------------------------------------
# Weather -> the planner's representative days
# ---------------------------------------------------------------------------
def build_weather_profiles(src, year: int | None = None, pick: str = "design", date: str | None = None, step_h: int = 1,
                           event_days: float | None = None, line_ratings: bool = True, cell_of_node=None,
                           meta: dict | None = None, event_list: list | None = None, spells: dict | None = None,
                           max_level: int | None = None) -> tuple[dict, dict]:
    """Turn real weather into the planner's days.

    src           OpenMeteoSource or FrameSource (has .cells, .ref_year, .window, .record)
    cell_of_node  (N,) weather cell of every network node (default: src.cells["cell"])
    event_days    days per year an event day stands for; None = measured from the record
    event_list    with pick="events": [dict(id, day, kind, name, source)], the past events to add as extra days
    spells        {season: first day of its design spell}; None = pick them from the weather year

    Returns (custom, info). `custom` goes to weather.build_profiles(custom=...); its keys are the day names to put in
    Scenario.seasons. `info` is a JSON-ready record of exactly which days and numbers were used."""
    if pick not in PICKS:
        raise WeatherError(f"Unknown choice of days {pick!r}; use one of {', '.join(PICKS)}.")
    if step_h not in (1, 2, 3, 4):
        raise WeatherError("Time resolution must be 1, 2, 3 or 4 hours.")
    cells = src.cells
    cell_of_node = np.asarray(cells["cell"] if cell_of_node is None else cell_of_node, int)
    wts = cells["w"] / cells["w"].sum()
    n = int(C.WEATHER["design_spell_days"])
    daily = None if spells is not None else _daily_mean(src.ref_year(year))

    # ---- which real days are added as events, and how much each counts
    events, severity = [], None                              # (key, day, frequency dict)
    if pick == "events":
        record = src.record()
        events = _binned_events(record, event_list or [])
    elif pick == "severity":
        record = src.record()
        severity = severity_scenarios(record, event_list or [], max_level)
        for lv in severity["levels"]:
            e = lv["event"]
            if e is None or lv["n_days"] < 1:
                continue
            rng = (f"{lv['temp_from_c']:g} C or {'colder' if lv['kind'] == 'cold' else 'hotter'}" if lv["temp_to_c"] is None
                   else f"{lv['temp_from_c']:g} to {lv['temp_to_c']:g} C")
            rp = f"{lv['rp_min']:g} years or rarer" if lv["rp_max"] is None else f"{lv['rp_min']:g} to {lv['rp_max']:g} years"
            f = dict(kind=lv["kind"], mean_c=e["mean_c"], n_days=lv["n_days"], years=round(len(record) / 365.25, 1),
                     days_per_year=lv["days_per_year"], name=e["name"], source=e["source"],
                     prefix=f"{lv['name']} {'cold' if lv['kind'] == 'cold' else 'heat'} (level {lv['level']}): ",
                     basis=(f"return period {rp}: {lv['n_days']} day(s) in {severity['years']} years of record had a daily mean "
                            f"of {rng} at the load centre; this real day ({e['mean_c']:g} C, about once in "
                            f"{e['return_period_years']:g} years) stands for all of them"),
                     extra=dict(severity_level=lv["level"], severity_name=lv["name"], return_period_years=e["return_period_years"]))
            events.append((f"{lv['kind']}_L{lv['level']}", pd.Timestamp(e["day"]), f))
    elif pick != "design":
        record = src.record()
        if pick == "record":
            for key, kind, d in (("cold_event", "cold", record.idxmin()), ("heat_event", "hot", record.idxmax())):
                events.append((key, d, event_frequency(record, d, kind)))
        else:
            try:
                d = pd.Timestamp(date).normalize()
            except Exception:
                d = pd.NaT
            if date is None or pd.isna(d):
                raise WeatherError("Give the event date as YYYY-MM-DD.")
            if d not in record.index:                        # a date outside the record: add that year to it
                extra = _daily_mean(src.ref_year(d.year))
                if d not in extra.index:
                    raise WeatherError(f"No weather data for {d.date()}.")
                record = pd.concat([record, extra]).sort_index()
            events.append(("event", d, event_frequency(record, d)))
    for _, _, f in events:
        f["measured_days_per_year"] = round(f["days_per_year"], 3)
        if event_days is not None:
            f["days_per_year"] = float(min(max(event_days, 0.01), 30.0))
        f["days_per_year"] = float(min(f["days_per_year"], 30.0))
    if spells is None:
        spells = design_spells(daily, n, exclude=[d for _, d, _ in events])    # an event day is never part of a design spell
    spells = {s: pd.Timestamp(d).normalize() for s, d in spells.items()}

    # ---- weather at every cell on those days
    def cell_day(wx):                                        # dict of (C, ndays, 24) -> dict of (C, 24): the mean day
        return {c: wx[c].mean(axis=1) for c in COLS}

    design = {s: cell_day(src.window(spells[s], n, f"the {s} design spell")) for s in W.SEASONS}
    r3 = lambda a, d=3: np.round(np.asarray(a, float), d).tolist()      # noqa: E731

    def day_record(base: str, wx: dict, label: str, n_days: float, is_event: bool, extra: dict | None = None):
        t, t_ref = wx["temp_c"], design[base]["temp_c"]      # (C, 24)
        sol = _block_mean(solar_cf(wx["ghi_wm2"], t), step_h)
        wnd = _block_mean(wind_cf(wx["wind_ms"]), step_h)
        one = np.ones_like(t)
        lo, hi = C.WEATHER["load_factor_clip"]
        lf = np.clip(_block_mean(load_index(t) / load_index(t_ref), step_h), lo, hi) if is_event else one
        gas = _block_mean(gas_index(t) / gas_index(t_ref), step_h) if is_event else one
        coal = _block_mean(coal_index(t) / coal_index(t_ref), step_h) if is_event else one
        line = _block_mean(line_rating_mult(t), step_h) if line_ratings else None
        sys = lambda a: (wts[:, None] * a).sum(axis=0)       # noqa: E731  load-weighted mean over the cells -> (24,)
        prof = dict(base=base, days=float(n_days), cell=cell_of_node, solar_c=sol, wind_c=wnd, load_c=lf,
                    fuel_c={"Natural Gas": gas, "Coal": coal}, line_c=line, load=W.LOAD_SHAPE[base],
                    solar={r: sys(sol) for r in W._SOLAR_REGION}, wind=sys(wnd))
        ln = one if line is None else line
        rec = dict(base=base, label=label, days_per_year=round(float(n_days), 3), is_event=is_event,
                   temp_c=r3(sys(t), 1), temp_min_c=round(float(t.min()), 1), temp_max_c=round(float(t.max()), 1),
                   solar_cf_peak=round(float(sys(sol).max()), 3), wind_cf_mean=round(float(sys(wnd).mean()), 3),
                   load_factor_max=round(float(lf.max()), 3), gas_factor_min=round(float(gas.min()), 3),
                   coal_factor_min=round(float(coal.min()), 3), line_rating_min=round(float(ln.min()), 3),
                   line_rating_max=round(float(ln.max()), 3),
                   cells=dict(temp_mean=r3(t.mean(axis=1), 1), temp_min=r3(t.min(axis=1), 1), temp_max=r3(t.max(axis=1), 1),
                              solar_peak=r3(sol.max(axis=1), 2), wind_mean=r3(wnd.mean(axis=1), 2),
                              load_max=r3(lf.max(axis=1), 2), gas_min=r3(gas.min(axis=1), 2), line_min=r3(ln.min(axis=1), 2)))
        rec.update(extra or {})
        return prof, rec

    custom, info_days = {}, {}
    for s in W.SEASONS:
        taken = sum(f["days_per_year"] for _, d, f in events if _season_of(d) == s)
        a, b = spells[s].date(), (spells[s] + pd.Timedelta(days=n - 1)).date()
        what = {"summer": "hottest", "winter": "coldest", "shoulder": "median spring/autumn"}[s]
        custom[s], info_days[s] = day_record(s, design[s], f"Design {s} day ({what} {n}-day spell, {a} to {b})",
                                             W.DAYS[s] - taken, False, dict(dates=[str(a), str(b)]))
    names = named_events()
    for key, d, f in events:
        wx = {c: v[:, 0, :] for c, v in src.window(d, 1, f"the event day {d.date()}").items()}
        hit = names[(names.start - pd.Timedelta(days=1) <= d) & (d <= names.end + pd.Timedelta(days=1))]
        name = f.get("name") or (str(hit.name.iloc[0]) if len(hit) else None)
        source = f.get("source") or (str(hit.source.iloc[0]) if len(hit) else None)
        nm = f"{name}, " if name else ""
        yrs = f["years"]
        basis = (f"{f['n_days']} day(s) at least this {f['kind']} in {yrs:g} years of record" if event_days is None
                 else f"set by hand; the record has {f['n_days']} day(s) at least this {f['kind']} in {yrs:g} years")
        if event_days is None and f.get("bin_days", f["n_days"]) != f["n_days"]:
            basis += f"; {f['bin_days']} of them counted here, the rest under a more severe selected event"
        if f.get("basis") and event_days is None:
            basis = f["basis"]
        custom[key], info_days[key] = day_record(
            _season_of(d), wx, f"{f.get('prefix', '')}{nm}{d.date()} (actual day)", f["days_per_year"], True,
            dict(dict(date=str(d.date()), kind=f["kind"], record_mean_c=f["mean_c"], record_n_days=f["n_days"], record_years=yrs,
                      measured_days_per_year=f["measured_days_per_year"], frequency_basis=basis, name=name, source=source),
                 **f.get("extra", {})))
    info = dict(source=src.label, pick=pick, pick_label=PICKS[pick], step_h=step_h, line_ratings=bool(line_ratings),
                order=list(custom), days=info_days, n_points=int(len(cells["lat"])), res=float(cells["res"]),
                cells=dict(lat=r3(cells["lat"], 3), lon=r3(cells["lon"], 3)),
                record=list(getattr(src, "record_years", (None, None))) if pick != "design" else None,
                assumptions={k: v for k, v in C.WEATHER.items()})
    if severity is not None:
        info["severity"] = severity
    info.update(meta or {})
    return custom, info


def profiles_for_case(case: dict, year: int | None = None, cover: float | str = 0.25, lat: float | None = None,
                      lon: float | None = None, pick: str = "design", date: str | None = None, step_h: int = 1,
                      event_days: float | None = None, line_ratings: bool = True, csv: str | Path | None = None) -> tuple[dict, dict]:
    """One call for the CLI and the website. `cover` = grid size in degrees (0.25, 0.5, 1) or "single" (then lat/lon,
    default the case centre). Returns (profiles, info); use `tuple(profiles)` as Scenario.seasons."""
    nodes = case["nodes"]
    has_map = "lat" in nodes.columns
    year = int(year or last_full_year())
    if csv:
        src = FrameSource(load_hourly_csv(csv), one_cell(len(nodes), 0.0, 0.0), label=f"CSV file {Path(csv).name}")
        yrs = src.df.index.year
        year = year if (yrs == year).sum() >= 300 * 24 else int(pd.Series(yrs).mode().iloc[0])
        meta = dict(cover="single", lat=None, lon=None, year=year)
    else:
        c_lat, c_lon = case_centre(case) if has_map else (lat, lon)
        if str(cover) == "single" or not has_map:
            lat, lon = (c_lat if lat is None else lat), (c_lon if lon is None else lon)
            if lat is None or lon is None:
                raise WeatherError("This case has no coordinates: give a latitude and longitude for the weather.")
            cells, ref = one_cell(len(nodes), lat, lon), (lat, lon)
        else:
            cells = grid_cells(nodes.lat, nodes.lon, case["load_mw"], float(cover))
            if len(cells["lat"]) > MAX_POINTS:
                raise WeatherError(f"That grid needs {len(cells['lat'])} weather points; choose a coarser one (limit {MAX_POINTS}).")
            ref = (c_lat, c_lon)
        src = OpenMeteoSource(cells, *ref)
        meta = dict(cover="single" if cells["res"] == 0 else cells["res"], lat=round(float(ref[0]), 2), lon=round(float(ref[1]), 2),
                    year=year, utc_offset_h=src.offset_h)
    custom, info = build_weather_profiles(src, year, pick, date, step_h, event_days, line_ratings, src.cells["cell"], meta)
    _progress("")
    return W.build_profiles("Normal weather", custom), info


def past_events_for_case(case: dict, lat: float | None = None, lon: float | None = None) -> dict:
    """The "past event" list for a case: worst real days at the reference point, with measured frequencies."""
    if lat is None or lon is None:
        lat, lon = case_centre(case)
    src = OpenMeteoSource(one_cell(1, lat, lon), lat, lon)
    out = record_events(src.record())
    out.update(lat=src.ref_lat, lon=src.ref_lon)
    _progress("")
    return out


# ---------------------------------------------------------------------------
# Bundled past-event weather (data/weather_events): real data shipped with the project, nothing downloads at run time
# ---------------------------------------------------------------------------
MAX_CELL_GAP = 2.0   # substations outside the bundled cells may use the nearest cell if it is within this many cell widths


class BundleSource:
    """Real hourly weather for a case's design spells and past events, read from data/weather_events/<case>.npz.

    Files per case (written by tools/build_weather_bundle.py, or the one-off browser fetch recorded in <case>.json):
      <case>.npz          lat, lon of the weather cells; T__/G__/W__<window> int16 arrays (cells, hours), GMT hours:
                          temperature x10 (deg C), irradiance (W/m2), 100 m wind speed x10 (m/s)
      <case>.json         what each window is (design spell or event day), the reference point, source, fetch date
      <case>_record.csv   daily mean temperature at the reference point, 2000 onward (for event frequencies)"""

    def __init__(self, case_name: str, case: dict | None = None, folder: Path | str | None = None):
        folder = Path(folder) if folder else BUNDLE_DIR
        f = folder / f"{case_name}.json"
        if not f.exists():
            raise WeatherError(f"No bundled past-event weather for the case {case_name!r} (looked for {f.name} in data/weather_events).")
        self.meta = json.loads(f.read_text())
        self.z = np.load(folder / f"{case_name}.npz")
        rec = pd.read_csv(folder / f"{case_name}_record.csv", parse_dates=["date"])
        self._record = pd.Series(rec.tmean_c.to_numpy(float), index=pd.DatetimeIndex(rec.date))
        self.offset_h = int(self.meta["utc_offset_h"])
        self.label = self.meta["source"]
        self.record_years = (int(self._record.index[0].year), int(self._record.index[-1].year))
        lat, lon = self.z["lat"].astype(float), self.z["lon"].astype(float)
        self.cells = dict(cell=np.zeros(0, int), lat=lat, lon=lon, w=np.ones(len(lat)), res=float(self.meta["res"]))
        if case is not None:
            self.attach(case)

    def attach(self, case: dict) -> "BundleSource":
        """Give every node of the case its weather cell in the bundle."""
        n, res = case["nodes"], self.cells["res"]
        key = {(int(round(a / res)), int(round(b / res))): i for i, (a, b) in enumerate(zip(self.cells["lat"], self.cells["lon"]))}
        cell = np.array([key.get((int(round(a / res)), int(round(b / res))), -1) for a, b in zip(n.lat, n.lon)], int)
        # Finer network detail (138 kV / 69 kV cases) has a few substations in grid cells where the bundle holds no weather (the
        # bundle was built around the 230 kV backbone). They take the nearest bundled cell, within MAX_CELL_GAP cell widths.
        self.nearest_cell_nodes = int((cell < 0).sum())
        if self.nearest_cell_nodes:
            la, lo = self.cells["lat"], self.cells["lon"]
            for j in np.where(cell < 0)[0]:
                a, b = float(n.lat.iloc[j]), float(n.lon.iloc[j])
                d = np.hypot(la - a, (lo - b) * np.cos(np.radians(a)))
                k = int(np.argmin(d))
                if d[k] > MAX_CELL_GAP * res:
                    raise WeatherError("The bundled weather does not cover every substation of this case (one is more than "
                                       f"{MAX_CELL_GAP:g} cells from any bundled cell); rebuild it with tools/build_weather_bundle.py.")
                cell[j] = k
        w = np.bincount(cell, weights=np.asarray(case["load_mw"], float).clip(min=0), minlength=len(self.cells["lat"])) + 1e-9
        self.cells = dict(self.cells, cell=cell, w=w)
        return self

    def record(self) -> pd.Series:
        return self._record

    def spells(self) -> dict:
        return {k.split(":", 1)[1]: pd.Timestamp(w["first_day"]) for k, w in self.meta["windows"].items() if k.startswith("design:")}

    def window(self, start, ndays: int, what: str = "") -> dict:
        """{var: (cells, ndays, 24)} in local standard time, hour-beginning, from the stored GMT hours.
        Same conversion as parse_open_meteo: shift by the UTC offset; irradiance is labelled at the end of its hour."""
        start = pd.Timestamp(start).normalize()
        for key, w in self.meta["windows"].items():
            first = pd.Timestamp(w["first_day"])
            if first <= start and start + pd.Timedelta(days=ndays - 1) <= first + pd.Timedelta(days=int(w["days"]) - 1):
                i0 = int((start - pd.Timestamp(w["start_gmt"])).days) * 24 - self.offset_h     # GMT index of local 00:00
                sl, sg = slice(i0, i0 + 24 * ndays), slice(i0 + 1, i0 + 1 + 24 * ndays)
                shape = (-1, ndays, 24)
                return dict(temp_c=(self.z["T__" + key][:, sl] / 10.0).reshape(shape),
                            ghi_wm2=self.z["G__" + key][:, sg].astype(float).reshape(shape),
                            wind_ms=(self.z["W__" + key][:, sl] / 10.0).reshape(shape))
        raise WeatherError(f"{start.date()} is not one of the bundled days.")

    def events(self) -> list[dict]:
        """The bundled past events for this case, each with its day, sourced description and measured frequency."""
        names = named_events().set_index("id") if "id" in named_events().columns else pd.DataFrame()
        out = []
        for key, w in self.meta["windows"].items():
            if not key.startswith("event:"):
                continue
            eid = key.split(":", 1)[1]
            row = names.loc[eid] if eid in names.index else None
            kind = str(row.kind) if row is not None and str(row.kind) in ("cold", "hot") else None
            f = event_frequency(self._record, w["first_day"], kind)
            out.append(dict(id=eid, day=w["first_day"], kind=f["kind"], mean_c=f["mean_c"], n_days=f["n_days"], years=f["years"],
                            days_per_year=round(f["days_per_year"], 3),
                            name=str(row["name"]) if row is not None else eid, source=str(row.source) if row is not None else None,
                            note=str(row.note) if row is not None else "", window=[str(row.start.date()), str(row.end.date())] if row is not None else None))
        return sorted(out, key=lambda e: e["day"])


def bundle_available(case_name: str) -> bool:
    return (BUNDLE_DIR / f"{case_name}.json").exists() and (BUNDLE_DIR / f"{case_name}.npz").exists()


def bundled_profiles(case: dict, case_name: str, events: list | None = None, step_h: int = 1, event_days: float | None = None,
                     line_ratings: bool = True, severity: bool = False, max_level: int | None = None) -> tuple[dict, dict]:
    """Profiles from the bundled real weather: the design days plus the selected past events (ids; None = all).
    With severity=True the bundled events are turned into severity scenarios instead (see severity_scenarios);
    max_level stops at that level. Returns (profiles, info); use `tuple(profiles)` as Scenario.seasons. No download."""
    src = BundleSource(case_name, case)
    have = src.events()
    ids = [e["id"] for e in have] if events is None else [str(x) for x in events]
    unknown = [x for x in ids if x not in {e["id"] for e in have}]
    if unknown:
        raise WeatherError(f"Unknown past event(s): {', '.join(unknown)}. Bundled for this case: {', '.join(e['id'] for e in have)}.")
    chosen = [e for e in have if e["id"] in ids]
    m = src.meta
    meta = dict(cover=m["res"], lat=m["ref"][0], lon=m["ref"][1], year=m["design_year"], utc_offset_h=src.offset_h,
                bundled=True, fetched=m.get("fetched"), dataset=m.get("dataset"))
    custom, info = build_weather_profiles(src, m["design_year"], "severity" if severity else "events", None, step_h,
                                          None if severity else event_days, line_ratings, src.cells["cell"], meta,
                                          event_list=chosen, spells=src.spells(), max_level=max_level)
    return W.build_profiles("Normal weather", custom), info
