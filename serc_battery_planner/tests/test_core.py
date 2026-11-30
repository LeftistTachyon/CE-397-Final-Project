"""Sanity tests for the LP formulation on toy systems with known answers.
Run:  python -m pytest -q tests     (or)   python tests/test_core.py
"""

import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import optimizer as O


def toy(limit=100.0, load_pattern=None, mc=(10.0, 100.0)):
    """Node 0: cheap gen (1000 MW). Node 1: expensive gen (1000 MW) + the load. One line 0-1."""
    nodes = pd.DataFrame(
        {
            "bus": [1, 2],
            "name": ["A", "B"],
            "kv": [230.0, 230.0],
            "state": ["Georgia", "Georgia"],
        }
    )
    lines = pd.DataFrame(
        {
            "a": [0],
            "b": [1],
            "x": [0.01],
            "rate": [limit],
            "limit": [limit],
            "flow_full": [0.0],
            "flow_reduced": [0.0],
        }
    )
    net = O.Network(nodes, lines)
    pat = (
        load_pattern
        if load_pattern is not None
        else np.r_[np.full(12, 50.0), np.full(12, 300.0)]
    )
    T = len(pat)
    load = np.zeros((T, 2))
    load[:, 1] = pat
    gens = pd.DataFrame(
        {
            "node": [0, 1],
            "fuel": ["Natural Gas", "Natural Gas"],
            "state": ["Georgia"] * 2,
            "mc": list(mc),
            "pmax": [1000.0, 1000.0],
            "pg": [0.0, 0.0],
        }
    )
    sc = O.Scenario(year=2026, seasons=("summer",), congestion_value=1000.0)
    return O.Inputs(
        net=net,
        periods=[("summer", h) for h in range(T)],
        weights=np.ones(T),
        day_len=T,
        load=load,
        bi=np.zeros(2),
        gens=gens,
        pmax=np.tile([1000.0, 1000.0], (T, 1)),
        pmin=np.zeros((T, 2)),
        limit=np.array([limit]),
        scenario=sc,
        dt=1.0,
    )


def free_spec(**kw):
    return O.BatterySpec(capex_per_kwh=0.0, capex_per_kw=0.0, fom_per_kw_year=0.0, **kw)


def test_congestion_sets_lmp_and_flow_limit():
    inp = toy()
    r = O.solve(inp, verbose=False)
    assert np.all(np.abs(r.flows) <= 100.0 + 1e-3)
    # low-load hours: line not binding (needs 50 MW) -> LMP = cheap gen at both nodes
    assert np.allclose(r.lmp[:12], 10.0, atol=1e-3)
    # high-load hours: line binding, local expensive gen marginal at node 1, cheap at node 0
    assert np.allclose(r.lmp[12:, 1], 100.0, atol=1e-3)
    assert np.allclose(r.lmp[12:, 0], 10.0, atol=1e-3)
    # production cost: 12h*50*10 + 12h*(100*10 + 200*100)
    assert abs(r.prod_cost - (12 * 50 * 10 + 12 * (100 * 10 + 200 * 100))) < 1.0


def test_battery_arbitrage_value_and_physics():
    inp = toy()
    spec = free_spec(duration_h=4.0, round_trip_eff=0.81)  # eta each way = 0.9
    base = O.solve(inp, spec=spec, verbose=False)
    r = O.solve(
        inp,
        cand=np.array([1]),
        spec=spec,
        p_site_max=200.0,
        p_total_max=200.0,
        verbose=False,
    )
    assert r.battery_mw[1] > 1.0
    b = r.batt[1]
    P = r.battery_mw[1]
    assert np.all(b["c"] <= P + 1e-4) and np.all(b["d"] <= P + 1e-4)
    assert np.all(b["s"] <= 4.0 * P + 1e-4)  # energy cap = duration x power
    eta = 0.9
    s_next = np.roll(b["s"], -1)  # cyclic SoC dynamics
    assert np.allclose(s_next, b["s"] + eta * b["c"] - b["d"] / eta, atol=1e-3)
    assert r.prod_cost < base.prod_cost  # arbitrage reduces cost
    assert b["d"].sum() <= eta * eta * b["c"].sum() + 1e-3  # losses respected
    assert (
        b["c"][:12].sum() > b["c"][12:].sum() and b["d"][12:].sum() > b["d"][:12].sum()
    )


def test_battery_not_built_when_too_expensive():
    inp = toy()
    pricey = O.BatterySpec(capex_per_kwh=5000.0, capex_per_kw=5000.0)
    r = O.solve(
        inp,
        cand=np.array([1]),
        spec=pricey,
        p_site_max=200.0,
        p_total_max=200.0,
        verbose=False,
    )
    assert r.battery_mw.get(1, 0.0) < 1e-3


def test_no_value_without_spread():
    inp = toy(load_pattern=np.full(24, 50.0))  # flat load, uncongested
    r = O.solve(
        inp,
        cand=np.array([1]),
        spec=O.BatterySpec(),
        p_site_max=200.0,
        p_total_max=200.0,
        verbose=False,
    )
    assert r.battery_mw.get(1, 0.0) < 1e-3


def test_battery_relieves_unresolved_overload():
    inp = toy(
        mc=(10.0, 5000.0)
    )  # local gen so dear that the overload penalty (1000) is cheaper -> overload happens
    base = O.solve(inp, verbose=False)
    assert base.overload_mwh > 0
    r = O.solve(
        inp,
        cand=np.array([1]),
        spec=free_spec(duration_h=4.0),
        p_site_max=300.0,
        p_total_max=300.0,
        verbose=False,
    )
    assert r.overload_mwh < base.overload_mwh


def test_economics_reconciles_with_lp_objective():
    import siting as S

    inp = toy(mc=(10.0, 5000.0))
    inp.weights = np.full(24, 365.0)  # the toy day stands for every day of the year
    spec = O.BatterySpec(capex_per_kwh=50.0, capex_per_kw=50.0)
    base = O.solve(inp, spec=spec, verbose=False)
    r = O.solve(
        inp,
        cand=np.array([1]),
        spec=spec,
        p_site_max=300.0,
        p_total_max=300.0,
        verbose=False,
    )
    eco = S.economics(base, r)
    assert (
        abs(eco["net_benefit_M"] * 1e6 - (base.objective - r.objective)) < 50.0
    )  # LP objective == prod + penalty + battery
    assert eco["congestion_relieved_GWh"] > 0
    # at the break-even congestion value the net benefit is zero by construction
    r.scenario.congestion_value = eco["breakeven_congestion_value"]
    assert abs(S.economics(base, r)["net_benefit_M"]) < 1e-6


def test_interconnection_ports():
    """Ties are priced import/export ports: imports cap the LMP at the import price, exports are
    limited by tie capacity, and allow_interchange=False reproduces the fixed-boundary behaviour.
    """
    inp = toy()  # node 1 short of cheap power in peak hours (line limit 100)
    inp.tie_cap = np.array([150.0, 300.0])
    inp.scenario.tie_use_frac = 1.0
    inp.scenario.import_price, inp.scenario.export_price = 45.0, 25.0
    r = O.solve(inp, verbose=False)
    # peak hours: node 1 imports 200 MW over its tie (cap 300) instead of burning $100 gas -> LMP = 45
    assert np.allclose(r.lmp[12:, 1], 45.0, atol=1e-3)
    assert np.all(np.abs(r.net_import) <= inp.tie_cap[None, :] + 1e-6)
    # node 0 (cheap $10 gen) exports to the $25 market up to its tie capacity (150 MW); the export is capacity-limited,
    # so the marginal MW at node 0 is still the $10 generator
    assert np.allclose(r.net_import[:, 0], -150.0, atol=1e-3)
    assert np.allclose(r.lmp[:12, 0], 10.0, atol=1e-3)
    # reconciles: prod_cost includes net interchange cost
    gen_cost = float(
        (inp.weights[:, None] * r.gen_dispatch * inp.gens.mc.to_numpy()[None, :]).sum()
    )
    assert abs(r.prod_cost - (gen_cost + r.interchange_cost)) < 1e-3
    # switching ports off restores the closed-boundary answer (LMP 100 in peak hours)
    inp.scenario.allow_interchange = False
    r0 = O.solve(inp, verbose=False)
    assert np.allclose(r0.lmp[12:, 1], 100.0, atol=1e-3)


def test_net_import_cap():
    inp = toy()
    inp.tie_cap = np.array([0.0, 300.0])
    inp.scenario.tie_use_frac = 1.0
    inp.scenario.max_net_import_mw = 60.0
    r = O.solve(inp, verbose=False)
    assert np.all(r.net_import.sum(axis=1) <= 60.0 + 1e-6)


def test_reliability_benefit_reconciles():
    """Supply-short node: batteries cut unserved energy; economics must include it and match the LP objective."""
    import siting as S

    inp = toy(
        mc=(10.0, 100.0), load_pattern=np.r_[np.full(12, 50.0), np.full(12, 300.0)]
    )
    inp.gens.loc[1, "pmax"] = 50.0  # node-1 gen can only supply 50 MW
    inp.pmax[:, 1] = 50.0
    inp.weights = np.full(24, 365.0)
    inp.scenario.voll = 2000.0
    spec = O.BatterySpec(capex_per_kwh=50.0, capex_per_kw=50.0)
    base = O.solve(inp, spec=spec, verbose=False)
    assert base.unserved_mwh > 0 or base.overload_mwh > 0
    r = O.solve(
        inp,
        cand=np.array([1]),
        spec=spec,
        p_site_max=300.0,
        p_total_max=300.0,
        verbose=False,
    )
    eco = S.economics(base, r)
    assert eco["unserved_relieved_GWh"] + eco["congestion_relieved_GWh"] > 0
    assert abs(eco["net_benefit_M"] * 1e6 - (base.objective - r.objective)) < 100.0


def test_annual_cost_formula():
    s = O.BatterySpec(
        capex_per_kwh=300,
        capex_per_kw=200,
        fom_per_kw_year=10,
        life_years=15,
        discount_rate=0.07,
        duration_h=4,
    )
    capex = (200 + 300 * 4) * 1000
    crf = 0.07 * 1.07**15 / (1.07**15 - 1)
    assert abs(s.annual_cost_per_mw - (capex * crf + 10_000)) < 1.0


# ---------------------------------------------------------------------------
# Real hourly weather (weather_data.py). No internet needed: a synthetic record stands in for the download.
# ---------------------------------------------------------------------------
def fake_year(year=2022, cold_snap=None, heat_day=None):
    """A made-up but plausible hourly year (FOR TESTS ONLY): seasonal + daily temperature cycle, clear-sky-like sun,
    noisy wind, optionally one hard freeze and one very hot day."""
    idx = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h")
    doy, hr = idx.day_of_year.to_numpy(), idx.hour.to_numpy()
    rng = np.random.default_rng(year)
    temp = (
        17
        - 12 * np.cos(2 * np.pi * (doy - 20) / 365)
        + 5 * np.sin(2 * np.pi * (hr - 9) / 24)
        + np.repeat(rng.normal(0, 2.5, len(idx) // 24), 24)
    )
    daylen = 12 + 2.2 * np.sin(2 * np.pi * (doy - 80) / 365)
    x = (hr + 0.5 - (12 - daylen / 2)) / daylen
    ghi = np.where((x > 0) & (x < 1), 950 * np.sin(np.pi * np.clip(x, 0, 1)), 0.0) * (
        0.75 + 0.2 * np.sin(2 * np.pi * (doy - 80) / 365)
    )
    wind = np.clip(
        6 + 2 * np.cos(2 * np.pi * hr / 24) + rng.normal(0, 1.5, len(idx)), 0, None
    )
    df = pd.DataFrame({"temp_c": temp, "ghi_wm2": ghi, "wind_ms": wind}, index=idx)
    if cold_snap:
        df.loc[cold_snap, "temp_c"] = np.linspace(-12, -17, 24)
    if heat_day:
        df.loc[heat_day, "temp_c"] = 41 + 7 * np.sin(
            2 * np.pi * (np.arange(24) - 9) / 24
        )
    return df


def fake_record():
    """Four made-up years; the only hard freeze is 2022-12-23 and the hottest day is 2020-07-20."""
    return pd.concat(
        [
            fake_year(2019),
            fake_year(2020, heat_day="2020-07-20"),
            fake_year(2021),
            fake_year(2022, cold_snap="2022-12-23"),
        ]
    )


def test_weather_design_days_keep_calibration():
    """Design days: real sun, wind and line ratings, but demand and thermal plant are exactly the stock model's."""
    import weather as W, weather_data as WD

    custom, info = WD.build_weather_profiles(
        WD.FrameSource(fake_record()), 2022, "design"
    )
    assert list(custom) == ["summer", "winter", "shoulder"]
    assert abs(sum(d["days"] for d in custom.values()) - 365) < 1e-9
    for s, d in custom.items():
        assert np.allclose(d["load"], W.LOAD_SHAPE[s]) and np.allclose(d["load_c"], 1.0)
        assert np.allclose(d["fuel_c"]["Natural Gas"], 1.0) and np.allclose(
            d["fuel_c"]["Coal"], 1.0
        )
        sol = d["solar_c"]
        assert (
            sol.shape == (1, 24)
            and sol.min() >= 0
            and sol.max() <= 1
            and sol[0, 0] == 0
            and sol[0, 12] > 0.3
        )
        assert np.all((d["wind_c"] >= 0) & (d["wind_c"] <= 1))
        a, b = pd.Timestamp(info["days"][s]["dates"][0]), pd.Timestamp(
            info["days"][s]["dates"][1]
        )
        assert (
            (b - a).days == 4
            and a.year == 2022
            and WD._season_of(a) == s == WD._season_of(b)
        )  # a real 5-day spell
    # ambient-adjusted ratings: cold design day carries more than the hot one; summer afternoon below summer night
    assert custom["winter"]["line_c"].min() > custom["summer"]["line_c"].max()
    assert custom["summer"]["line_c"][0, 15] < custom["summer"]["line_c"][0, 4]
    assert info["days"]["summer"]["temp_max_c"] > info["days"]["winter"]["temp_max_c"]


def test_event_weight_is_measured_from_the_record():
    """An event day counts for as many days a year as the record saw days at least that severe - no hand-set number."""
    import weather_data as WD

    src = WD.FrameSource(fake_record())
    custom, info = WD.build_weather_profiles(src, 2022, "date", date="2022-12-23")
    ev, rec = custom["event"], info["days"]["event"]
    assert (
        list(custom) == ["summer", "winter", "shoulder", "event"]
        and ev["base"] == "winter"
    )
    assert (
        rec["record_n_days"] == 1 and abs(ev["days"] - 1 / 4.0) < 0.01
    )  # 1 such day in 4 years of record
    assert abs(custom["winter"]["days"] - (90 - ev["days"])) < 1e-9
    assert (
        abs(sum(d["days"] for d in custom.values()) - 365) < 1e-9
    )  # the year is still 365 days
    assert rec["load_factor_max"] > 1.1  # a hard freeze raises demand
    assert (
        ev["fuel_c"]["Natural Gas"].min() < 0.95 and ev["fuel_c"]["Coal"].min() < 0.95
    )
    assert "Winter Storm Elliott" in rec["label"] and rec["source"].startswith(
        "https://www.ferc.gov"
    )
    a, b = (pd.Timestamp(x) for x in info["days"]["winter"]["dates"])
    assert not (
        a <= pd.Timestamp("2022-12-23") <= b
    )  # the event is not also the design day
    plain = WD.design_spells(WD._daily_mean(fake_year(2022, cold_snap="2022-12-23")))
    assert (
        plain["winter"]
        <= pd.Timestamp("2022-12-23")
        <= plain["winter"] + pd.Timedelta(days=4)
    )  # it would have been
    by_hand, _ = WD.build_weather_profiles(
        src, 2022, "date", date="2022-12-23", event_days=2
    )
    assert by_hand["event"]["days"] == 2 and by_hand["winter"]["days"] == 88
    worst, info2 = WD.build_weather_profiles(
        src, 2021, "record"
    )  # design year 2021, events from the record
    assert (
        info2["days"]["cold_event"]["date"] == "2022-12-23"
        and info2["days"]["heat_event"]["date"] == "2020-07-20"
    )
    assert (
        worst["heat_event"]["base"] == "summer"
        and worst["heat_event"]["fuel_c"]["Natural Gas"].min() < 1.0
    )
    try:
        WD.build_weather_profiles(src, 2022, "date", date="not a date")
        raise AssertionError("bad date accepted")
    except WD.WeatherError:
        pass


def test_past_event_list_and_what_is_not_modelled():
    import weather_data as WD

    out = WD.record_events(WD._daily_mean(fake_record()), top=3)
    cold = [e for e in out["events"] if e["kind"] == "cold"]
    assert (
        cold[0]["date"] == "2022-12-23"
        and cold[0]["name"] == "Winter Storm Elliott"
        and cold[0]["n_days"] == 1
    )
    assert all(
        abs((pd.Timestamp(a["date"]) - pd.Timestamp(b["date"])).days) >= 5
        for a in cold
        for b in cold
        if a is not b
    )
    assert {e["name"] for e in out["not_modelled"]} == {
        "Hurricane Helene",
        "Hurricane Michael",
        "Hurricane Irma",
        "Hurricane Ian",
    }
    assert all(e["source"].startswith("https://") for e in out["not_modelled"])


def test_weather_block_average_matches_time_step():
    import weather_data as WD

    c1, _ = WD.build_weather_profiles(
        WD.FrameSource(fake_record()), 2022, "design", step_h=1
    )
    c3, _ = WD.build_weather_profiles(
        WD.FrameSource(fake_record()), 2022, "design", step_h=3
    )
    a, b = c1["summer"]["solar_c"][0], c3["summer"]["solar_c"][0]
    assert np.allclose(
        b[::3], a.reshape(8, 3).mean(axis=1)
    )  # 3-hour run keeps the same solar energy
    assert abs(a.sum() - b.sum()) < 1e-9


def test_open_meteo_reply_is_shifted_to_local_time():
    """The service answers in GMT with irradiance labelled at the end of its hour."""
    import weather_data as WD

    t = pd.date_range("2022-06-30 00:00", "2022-07-03 00:00", freq="h")
    reply = {
        "hourly": {
            "time": [x.strftime("%Y-%m-%dT%H:%M") for x in t],
            "temperature_2m": list(range(len(t))),
            "shortwave_radiation": [1000.0 if x.hour == 18 else 0.0 for x in t],
            "wind_speed_100m": [5.0] * len(t),
        }
    }
    df = WD.parse_open_meteo(reply, lon=-90.05)  # Memphis: UTC-6
    assert WD.std_offset_hours(-90.05) == -6
    assert list(df.index.normalize().unique().strftime("%Y-%m-%d")) == [
        "2022-06-30",
        "2022-07-01",
    ]  # whole local days only
    day = df.loc["2022-07-01"]
    assert len(day) == 24 and day.ghi_wm2.idxmax().hour == 11  # 17-18 GMT = 11-12 local
    assert day.temp_c.iloc[0] == 30  # 00:00 local is 06:00 GMT on Jul 1
    assert (
        abs(WD.wind_cf(12.0) - 1.0) < 1e-12
        and WD.wind_cf(2.0) == 0
        and WD.wind_cf(30.0) == 0
    )
    assert WD.solar_cf(0, 20) == 0 and 0.6 < WD.solar_cf(1000, 30) < 0.9


def test_grid_download_batches_points_and_caches(tmp=None):
    """Many weather points travel in one request, come back in order, and a window is downloaded only once."""
    import tempfile, weather_data as WD

    calls = []

    def fake_get(
        url, params, timeout=60.0, waits=8
    ):  # stands in for the weather service
        calls.append(params)
        t = pd.date_range(
            params["start_date"],
            pd.Timestamp(params["end_date"]) + pd.Timedelta(hours=23),
            freq="h",
        )
        lats = [float(x) for x in params["latitude"].split(",")]
        one = lambda la: {
            "hourly": {
                "time": [x.strftime("%Y-%m-%dT%H:%M") for x in t],
                "temperature_2m": [la] * len(t),
                "shortwave_radiation": [0.0] * len(t),
                "wind_speed_100m": [5.0] * len(t),
            }
        }
        return [one(la) for la in lats] if len(lats) > 1 else one(lats[0])

    real, WD._get_json = WD._get_json, fake_get
    try:
        lat = np.repeat(np.arange(34.0, 38.0, 0.25), 8)
        lon = np.tile(np.arange(-92.0, -90.0, 0.25), 16)
        cells = WD.grid_cells(lat, lon, None, 0.25)
        assert len(cells["lat"]) == 128 and cells["cell"].shape == (128,)
        with tempfile.TemporaryDirectory() as d:
            src = WD.OpenMeteoSource(cells, 36.0, -91.0, cache_dir=d)
            w = src.window("2022-12-23", 2)
            assert (
                w["temp_c"].shape == (128, 2, 24) and len(calls) == 3
            )  # 128 points -> 3 requests of <= 50
            assert np.allclose(
                w["temp_c"][:, 0, 0], cells["lat"]
            )  # each cell got its own data, in order
            assert (
                calls[0]["start_date"] == "2022-12-22"
                and calls[0]["end_date"] == "2022-12-25"
            )  # one spare day each side
            src.window("2022-12-23", 2)
            assert len(calls) == 3  # second time: read from the cache
    finally:
        WD._get_json = real


def test_hourly_line_ratings_bind_in_the_lp():
    """A weather multiplier on the line limit is a real constraint: flow follows the derated rating hour by hour."""
    inp = toy()
    inp.limit_mult = np.r_[
        np.ones(18), np.full(6, 0.8)
    ]  # last 6 hours: hot afternoon, -20% rating
    r = O.solve(inp, verbose=False)
    assert np.all(np.abs(r.flows[:, 0]) <= 100.0 * inp.limit_mult + 1e-3)
    assert np.allclose(np.abs(r.flows[18:, 0]), 80.0, atol=1e-3) and np.allclose(
        np.abs(r.flows[12:18, 0]), 100.0, atol=1e-3
    )
    base = O.solve(toy(), verbose=False)
    assert (
        abs((r.prod_cost - base.prod_cost) - 6 * 20 * (100 - 10)) < 1.0
    )  # 20 MW moves from $10 to $100 gas for 6 h
    import siting as S

    assert S.worst_lines(r, inp).empty  # no overload once the rating is respected
    inp2 = toy()
    inp2.limit_mult = inp.limit_mult[:, None]  # same thing given per line: (T, L)
    assert abs(O.solve(inp2, verbose=False).prod_cost - r.prod_cost) < 1e-6


def test_weather_varies_across_the_grid_in_the_model_inputs():
    """End to end on the shipped Memphis case with a weather grid: each node, plant and line uses its own cell."""
    import case_loader as CL, weather as W, weather_data as WD

    case = CL.load_case(
        os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data",
            "memphis_case.json.gz",
        )
    )
    nodes = case["nodes"]
    cells = WD.grid_cells(nodes.lat, nodes.lon, case["load_mw"], 0.5)
    assert len(cells["lat"]) == 79 and cells["cell"].max() == 78
    north = (cells["lat"] - cells["lat"].min()) / (
        cells["lat"].max() - cells["lat"].min()
    )  # 0 south .. 1 north
    src = WD.FrameSource(
        fake_record(), cells, cell_temp_offset=-8 * north
    )  # the north is 8 C colder
    custom, info = WD.build_weather_profiles(
        src, 2022, "date", date="2022-12-23", step_h=3
    )
    prof = W.build_profiles("Normal weather", custom)
    inp = O.build_inputs(
        case, O.Scenario(year=2030, step_h=3, seasons=tuple(prof)), prof
    )
    stock = O.build_inputs(case, O.Scenario(year=2030, step_h=3))
    assert (
        len(inp.periods) == 4 * 8
        and len(stock.periods) == 3 * 8
        and stock.limit_mult is None
    )
    assert (
        abs(inp.weights.sum() - 8760) < 1e-6 and abs(stock.weights.sum() - 8760) < 1e-6
    )
    day = np.array([p[0] for p in inp.periods])
    assert np.allclose(
        inp.load[day == "summer"], stock.load[:8]
    )  # design days: demand unchanged everywhere
    # event day: demand rises everywhere, by a different amount in each part of the map. The response is relative
    # to each cell's own design day, so the already-cold north rises a little less than the south.
    growth = inp.load[day == "event"].sum(axis=0) / np.maximum(
        inp.load[day == "winter"].sum(axis=0), 1e-9
    )
    has_load = inp.load[day == "winter"].sum(axis=0) > 1
    n_north = north[cells["cell"]]
    g_n, g_s = (
        growth[has_load & (n_north > 0.8)].mean(),
        growth[has_load & (n_north < 0.2)].mean(),
    )
    assert g_s > 1.05 and g_n > 1.05 and abs(g_s - g_n) > 1e-3
    assert (
        custom["event"]["load_c"][north < 0.2].mean()
        > custom["event"]["load_c"][north > 0.8].mean()
        > 1.1
    )
    # gas plants lose capability in the freeze, by an amount that depends on where they are
    g = inp.gens
    gas = (g.fuel == "Natural Gas").to_numpy()
    gn = n_north[g.node.to_numpy()]
    ratio = inp.pmax[day == "event"].sum(axis=0) / np.maximum(
        inp.pmax[day == "winter"].sum(axis=0), 1e-9
    )
    assert ratio[gas].max() < 0.97 and ratio[gas].max() - ratio[gas].min() > 0.01
    # line ratings: one value per period AND line, higher in the cold, set by the hotter end of the line
    assert inp.limit_mult.shape == (32, inp.net.L) and inp.limits_t().shape == (
        32,
        inp.net.L,
    )
    ln = np.minimum(n_north[inp.net.a], n_north[inp.net.b])
    m = inp.limit_mult[day == "summer"].mean(axis=0)
    assert m[ln > 0.8].mean() > m[ln < 0.2].mean()
    assert inp.limit_mult[day == "event"].min() > inp.limit_mult[day == "summer"].max()
    assert (
        len(info["cells"]["lat"]) == 79
        and len(info["days"]["event"]["cells"]["temp_mean"]) == 79
    )


# ---------------------------------------------------------------------------
# Bundled real past-event weather (data/weather_events). These tests read the shipped ERA5 data.
# ---------------------------------------------------------------------------
def _case(name):
    import case_loader as CL

    f = {"memphis": "memphis_case.json.gz", "serc": "serc_reduced_case.json.gz"}[name]
    return CL.load_case(
        os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", f
        )
    )


def test_bundled_weather_is_real_complete_and_offline():
    """The SERC case loads its past-event weather from files, covers every substation, and never touches the network."""
    import weather_data as WD

    def no_network(*a, **k):
        raise AssertionError("the bundled weather must not download anything")

    real, WD._get_json = WD._get_json, no_network
    try:
        case = _case("serc")
        src = WD.BundleSource("serc", case)
        assert len(src.cells["lat"]) == 165 and len(src.cells["cell"]) == len(
            case["nodes"]
        )
        ev = src.events()
        assert [e["id"] for e in ev] == [
            "heat2012",
            "pv2014",
            "sc2018",
            "uri2021",
            "elliott2022",
            "gerri_heather2024",
        ]
        assert all(e["source"].startswith("https://") for e in ev)
        assert src.record_years == (2000, 2025) and len(src.record()) > 9400
        for s, d in src.spells().items():
            w = src.window(d, 5)
            assert w["temp_c"].shape == (165, 5, 24) and WD._season_of(d) == s
            assert (
                w["ghi_wm2"][:, :, 0:4].max() < 5
                and w["ghi_wm2"][:, :, 11:14].mean() > 150
            )  # dark at night, light at noon
            assert 0 <= w["wind_ms"].min() and w["wind_ms"].max() < 45
        prof, info = WD.bundled_profiles(case, "serc", events=["elliott2022"], step_h=3)
        assert (
            list(prof) == ["summer", "winter", "shoulder", "elliott2022"]
            and info["n_points"] == 165
        )
        assert abs(sum(prof[k]["days"] for k in prof) - 365) < 1e-9
        ell = src.window("2022-12-24", 1)[
            "temp_c"
        ]  # Winter Storm Elliott: hard freeze in the north of the footprint
        assert ell.min() < -15 and np.median(ell.mean(axis=(1, 2))) < 0
        assert src.window(src.spells()["summer"], 5)["temp_c"].max() > 35
        assert (
            abs(src.record()["2022-12-24"] - (-7.5)) < 0.5
        )  # the load-centre daily mean, as in the fetched record
        assert not WD.bundle_available(
            "memphis"
        )  # only the SERC case has bundled weather
        try:
            src.window("2019-05-05", 1)
            raise AssertionError("a day that is not bundled was served")
        except WD.WeatherError:
            pass
    finally:
        WD._get_json = real


def test_bundled_events_never_count_the_same_days_twice():
    """SERC record at the load centre: the 2014 polar vortex is the coldest day (1 day that cold), Elliott next (2),
    January 2018 after (8)."""
    import weather_data as WD

    case = _case("serc")
    by_id = {e["id"]: e for e in WD.BundleSource("serc", case).events()}
    assert (
        by_id["pv2014"]["n_days"],
        by_id["elliott2022"]["n_days"],
        by_id["sc2018"]["n_days"],
    ) == (1, 2, 8)
    prof, info = WD.bundled_profiles(
        case, "serc", events=["sc2018", "elliott2022", "pv2014"]
    )
    yrs = info["days"]["pv2014"]["record_years"]
    d = {k: prof[k]["days"] * yrs for k in ("pv2014", "elliott2022", "sc2018")}
    assert (
        abs(d["pv2014"] - 1) < 1e-6
        and abs(d["elliott2022"] - 1) < 1e-6
        and abs(d["sc2018"] - 6) < 1e-6
    )  # 1 + 1 + 6 = 8 days
    assert abs(sum(prof[k]["days"] for k in prof) - 365) < 1e-9
    alone, _ = WD.bundled_profiles(case, "serc", events=["sc2018"])
    assert (
        abs(alone["sc2018"]["days"] * yrs - 8) < 1e-6
    )  # on its own it stands for all 8 days
    hot, _ = WD.bundled_profiles(case, "serc", events=["heat2012", "elliott2022"])
    assert (
        hot["heat2012"]["base"] == "summer" and hot["elliott2022"]["base"] == "winter"
    )
    try:
        WD.bundled_profiles(case, "serc", events=["no_such_event"])
        raise AssertionError("unknown event accepted")
    except WD.WeatherError:
        pass


def test_bundled_events_change_the_model_inputs():
    """Elliott and the 2012 heat wave in the SERC model: demand, gas capability, line limits, solar and wind all move."""
    import weather_data as WD

    case = _case("serc")
    prof, info = WD.bundled_profiles(
        case, "serc", events=["elliott2022", "heat2012"], step_h=3
    )
    inp = O.build_inputs(
        case, O.Scenario(year=2030, step_h=3, seasons=tuple(prof)), prof
    )
    stock = O.build_inputs(case, O.Scenario(year=2030, step_h=3))
    day = np.array([p[0] for p in inp.periods])
    assert len(inp.periods) == 5 * 8 and abs(inp.weights.sum() - 8760) < 1e-6
    assert np.allclose(
        inp.load[day == "summer"], stock.load[:8]
    )  # design days keep the calibrated demand
    assert inp.load[day == "elliott2022"].sum() > 1.02 * inp.load[day == "winter"].sum()
    assert inp.load[day == "heat2012"].sum() > 1.0 * inp.load[day == "summer"].sum()
    fuel = inp.gens.fuel.to_numpy()
    gas = fuel == "Natural Gas"
    sol = fuel == "Solar"
    assert (
        inp.pmax[day == "elliott2022"][:, gas].sum()
        < 0.995 * inp.pmax[day == "winter"][:, gas].sum()
    )
    assert (
        abs(inp.pmax[day == "summer"][:, sol].sum() / stock.pmax[:8][:, sol].sum() - 1)
        > 0.02
    )  # real sun differs from the stylised curve
    assert inp.limit_mult.shape == (40, inp.net.L)
    assert (
        inp.limit_mult[day == "elliott2022"].mean()
        > inp.limit_mult[day == "heat2012"].mean()
    )  # cold lines carry more than hot ones
    assert (
        info["days"]["elliott2022"]["temp_min_c"] < -15
        and info["days"]["heat2012"]["temp_max_c"] > 38
    )


def test_severity_levels_use_real_days_and_never_overlap():
    """Severity scenarios on the SERC record: each level is one real bundled day, weighted by the record days in its
    return-period band; bands do not overlap; a level with no bundled day is left to the design day.
    """
    import weather_data as WD

    case = _case("serc")
    src = WD.BundleSource("serc", case)
    sev = WD.severity_scenarios(src.record(), src.events())
    cold = [l for l in sev["levels"] if l["kind"] == "cold"]
    assert [l["event"]["id"] for l in cold] == [
        "gerri_heather2024",
        "sc2018",
        "elliott2022",
        "pv2014",
    ]
    for l in cold:  # each real day lies inside its own level
        lo = l["rp_min"]
        hi = l["rp_max"] or 1e9
        assert lo <= l["event"]["return_period_years"] < hi
    rec = src.record()
    assert sum(l["n_days"] for l in cold) == int(
        (rec <= cold[0]["temp_from_c"]).sum()
    )  # bands tile the cold tail exactly
    hot = {l["level"]: l for l in sev["levels"] if l["kind"] == "hot"}
    assert hot[4]["event"]["id"] == "heat2012" and hot[1]["event"] is None
    assert [u["id"] for u in sev["unused"]] == [
        "uri2021"
    ]  # an ordinary winter day at this location
    prof, info = WD.bundled_profiles(case, "serc", severity=True, step_h=3)
    assert set(prof) == {
        "summer",
        "winter",
        "shoulder",
        "cold_L1",
        "cold_L2",
        "cold_L3",
        "cold_L4",
        "hot_L4",
    }
    assert abs(sum(prof[k]["days"] for k in prof) - 365) < 1e-9
    assert prof["cold_L1"]["days"] > prof["cold_L2"]["days"] > prof["cold_L3"]["days"]
    assert (
        info["days"]["cold_L3"]["date"] == "2022-12-24"
        and info["days"]["cold_L3"]["severity_level"] == 3
    )
    capped, _ = WD.bundled_profiles(case, "serc", severity=True, max_level=2)
    assert set(capped) == {"summer", "winter", "shoulder", "cold_L1", "cold_L2"}
    assert (
        abs(capped["cold_L2"]["days"] - prof["cold_L2"]["days"]) < 1e-12
    )  # a cap never re-weights a level


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("PASS", k)
