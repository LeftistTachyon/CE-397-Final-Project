"""Tests for the battery catalogue and the 'optimal battery at each site' choice.  Run:  python tests/test_batteries.py

The key properties (all on small systems whose right answer can be worked out by hand):
  1. one technology passed through the multi-technology path gives exactly the old single-technology answer;
  2. 'optimal' can never cost more than the best single technology (it may use any of them);
  3. sites with different needs get DIFFERENT technologies (short spike -> short battery, long plateau -> long battery);
  4. the site cap is shared by all technologies at a site;
  5. the books balance: MW, MWh and cost add up across the (site, technology) rows.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tests"))
import numpy as np
import pandas as pd

import config as C
import optimizer as O
import siting as S


def three_node(spike_hours=(18,), plateau_hours=tuple(range(8, 20)), local_mc=500.0):
    """Hub node 0 has cheap power ($10). Nodes 1 and 2 hang off it on 100 MW lines and burn expensive local gas.
    Node 1's load has a one-hour spike; node 2's has a long 12-hour plateau."""
    nodes = pd.DataFrame({"bus": [1, 2, 3], "name": ["Hub", "Spike", "Plateau"], "kv": [230.0] * 3, "state": ["Georgia"] * 3})
    lines = pd.DataFrame({"a": [0, 0], "b": [1, 2], "x": [0.01, 0.01], "rate": [100.0, 100.0], "limit": [100.0, 100.0],
                          "flow_full": [0.0, 0.0], "flow_reduced": [0.0, 0.0]})
    net = O.Network(nodes, lines)
    T = 24
    load = np.zeros((T, 3)); load[:, 1] = 50.0; load[:, 2] = 50.0
    load[list(spike_hours), 1] = 300.0
    load[list(plateau_hours), 2] = 300.0
    gens = pd.DataFrame({"node": [0, 1, 2], "fuel": ["Natural Gas"] * 3, "state": ["Georgia"] * 3,
                         "mc": [10.0, local_mc, local_mc], "pmax": [3000.0, 1000.0, 1000.0], "pg": [0.0] * 3})
    sc = O.Scenario(year=2026, seasons=("summer",), congestion_value=1000.0)
    return O.Inputs(net=net, periods=[("summer", h) for h in range(T)], weights=np.full(T, 365.0), day_len=T, load=load,
                    bi=np.zeros(3), gens=gens, pmax=np.tile([3000.0, 1000.0, 1000.0], (T, 1)), pmin=np.zeros((T, 3)),
                    limit=np.array([100.0, 100.0]), scenario=sc, dt=1.0)


# three technologies with realistic cost shapes (the catalogue's own 1 h Li-ion, 4 h Li-ion and 12 h iron-flow numbers, written
# out so this test does not change if someone edits the catalogue): cheapest per MW / mid / cheapest per MWh
SHORT = O.BatterySpec(name="Short 1h", family="Test", duration_h=1.0, capex_per_kw=250.0, capex_per_kwh=380.0, fom_per_kw_year=8.0,
                      life_years=15, round_trip_eff=0.86)
MID = O.BatterySpec(name="Mid 4h", family="Test", duration_h=4.0, capex_per_kw=250.0, capex_per_kwh=330.0, fom_per_kw_year=10.0,
                    life_years=15, round_trip_eff=0.86)
LONG = O.BatterySpec(name="Long 12h", family="Test", duration_h=12.0, capex_per_kw=700.0, capex_per_kwh=170.0, fom_per_kw_year=15.0,
                     life_years=20, round_trip_eff=0.68)


def solve(inp, **kw):
    return O.solve(inp, cand=np.array([1, 2]), p_site_max=2000.0, p_total_max=5000.0, verbose=False, **kw)


def test_one_technology_through_the_multi_path_equals_the_single_path():
    inp = three_node()
    a = solve(inp, spec=MID)
    b = solve(inp, spec=MID, techs=[MID])
    assert abs(a.objective - b.objective) < 1e-3 * abs(a.objective) + 1.0
    assert {k: round(v, 3) for k, v in a.battery_mw.items()} == {k: round(v, 3) for k, v in b.battery_mw.items()}


def test_optimal_is_never_worse_than_the_best_single_technology():
    inp = three_node()
    singles = {t.name: solve(inp, spec=t).objective for t in (SHORT, MID, LONG)}
    opt = solve(inp, spec=MID, techs=[SHORT, MID, LONG])
    assert opt.objective <= min(singles.values()) + 1e-6 * abs(min(singles.values())) + 1.0
    assert opt.objective < min(singles.values()) - 1.0            # and here it is strictly better: the two sites want different batteries


def test_sites_with_different_needs_get_different_technologies():
    inp = three_node()
    opt = solve(inp, spec=MID, techs=[SHORT, MID, LONG])
    by_site = {}
    for u in opt.units:
        by_site.setdefault(u["node"], {})
        by_site[u["node"]][u["tech"]] = by_site[u["node"]].get(u["tech"], 0.0) + u["MW"]
    main = {n: max(t, key=t.get) for n, t in by_site.items()}
    assert main[1] != main[2]                                       # different sites, different technology
    assert main[1] == "Short 1h"                                    # the one-hour spike is served by the cheapest-per-MW battery
    dur = {n: next(u["duration_h"] for u in opt.units if u["node"] == n and u["tech"] == main[n]) for n in main}
    assert dur[2] > dur[1]                                          # the 12-hour plateau gets a longer-duration battery
    # (the optimizer picks the 4 h battery for the plateau, not the 12 h one: the flow battery's 68 % efficiency wastes enough
    #  energy to cancel its cheaper storage - a trade-off a fixed single-technology run cannot find)
    e = lambda node: sum(u["MW"] * u["duration_h"] for u in opt.units if u["node"] == node)
    assert e(2) > e(1)                                              # and it holds more energy


def test_site_cap_is_shared_by_all_technologies_at_a_site():
    inp = three_node()
    opt = O.solve(inp, cand=np.array([1, 2]), techs=[SHORT, MID, LONG], p_site_max=120.0, p_total_max=5000.0, verbose=False)
    for node in (1, 2):
        assert sum(u["MW"] for u in opt.units if u["node"] == node) <= 120.0 + 1e-6


def test_books_balance_across_site_technology_rows():
    inp = three_node()
    techs = [SHORT, MID, LONG]
    opt = solve(inp, spec=MID, techs=techs)
    assert abs(sum(u["MW"] for u in opt.units) - sum(opt.battery_mw.values())) < 1e-6
    cost = sum(u["MW"] * {t.name: t for t in techs}[u["tech"]].annual_cost_per_mw for u in opt.units)
    assert abs(cost - opt.batt_annual_cost) < 1e-3 * cost + 1.0
    sites = S.describe_sites(opt, inp, MID, techs=techs)
    assert len(sites) == len(opt.units) and abs(sites.power_MW.sum() - sum(opt.battery_mw.values())) < 1e-6
    assert (sites.energy_MWh.to_numpy() >= sites.power_MW.to_numpy() * sites.duration_h.to_numpy() - 1e-6).all()
    mix = S.technology_mix(sites)
    assert abs(mix.share_MW.sum() - 1.0) < 1e-9 and set(mix.tech) <= {t.name for t in techs}
    # per-unit physics: charging/discharging never exceeds the unit's power, stored energy never exceeds duration x power
    for u in opt.units:
        assert u["c"].max() <= u["MW"] + 1e-6 and u["d"].max() <= u["MW"] + 1e-6 and u["s"].max() <= u["duration_h"] * u["MW"] + 1e-6


def test_catalogue_and_palettes_resolve():
    assert len(C.BATTERY_TYPES) >= 20
    for name in C.BATTERY_TYPES:
        spec, techs = S.resolve_battery(name)
        assert techs is None and spec.name == name and spec.annual_cost_per_mw > 0 and 0.5 < spec.round_trip_eff < 1
    for name, members in C.BATTERY_PALETTES.items():
        spec, techs = S.resolve_battery(name)
        kept, dropped = S.prune_dominated([O.BatterySpec.from_type(n) for n in members])
        assert [t.name for t in techs] == [k.name for k in kept] and spec.name == name
        assert set(dropped) | {k.name for k in kept} == set(members)
    assert set(C.BATTERY_PALETTES[C.OPTIMAL_LI]) <= set(C.BATTERY_PALETTES[C.OPTIMAL_ALL])
    assert all(C.BATTERY_TYPES[n]["duration_h"] >= 6 for n in C.BATTERY_PALETTES[C.OPTIMAL_LONG])


def test_pruning_dominated_technologies_changes_no_answer():
    """A technology beaten on cost, duration and efficiency is never chosen, so leaving it out gives the same optimum."""
    inp = three_node()
    worse = O.BatterySpec(name="Worse 4h", family="Test", duration_h=4.0, capex_per_kw=300.0, capex_per_kwh=400.0, fom_per_kw_year=12.0,
                          life_years=12, round_trip_eff=0.80)          # costlier and less efficient than MID at the same duration
    kept, dropped = S.prune_dominated([SHORT, MID, LONG, worse])
    assert dropped == {"Worse 4h": "Mid 4h"} and [k.name for k in kept] == ["Short 1h", "Mid 4h", "Long 12h"]
    full = solve(inp, spec=MID, techs=[SHORT, MID, LONG, worse])
    pruned = solve(inp, spec=MID, techs=kept)
    assert abs(full.objective - pruned.objective) < 1e-4 * abs(full.objective) + 1.0
    assert all(u["tech"] != "Worse 4h" for u in full.units)


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("PASS", k)
