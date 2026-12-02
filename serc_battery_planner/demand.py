"""10-year demand scenarios for the SERC footprint (2026 -> 2035).

Load growth is split into two components per state:
  * ORGANIC   - residential/commercial/EV/electrification growth, spread over existing load
  * LARGE LOAD - data centres + new industrial, added at a few load-centre nodes, flat 24/7 shape

Sources (see RESEARCH_BRIEF.md) - [src] = taken from public documents, [assump] = placeholder:
  * NERC 2025 LTRA: US summer peak +224 GW (+24%) over 10 yrs; winter +245 GW; data centres
    drive most of it.  SERC-Central rated HIGH risk, SERC-East elevated.
  * Georgia Power 2025 IRP: ~8.2 GW growth by 2030, ~9.4 GW over 10 yrs; ~7 GW of it large load.
  * Dominion / PJM-Dominion zone: ~5.5%/yr peak growth, data centres >2x by 2030.
  * SERC-Florida Peninsula (LTRA 2025): 48.6 GW (2025/26) -> 54.9 GW (2034/35), ~+13%.
  * Duke Energy Carolinas / Progress: load forecast ~8x higher than two years earlier.
The state-level GW splits below are ENGINEERING JUDGEMENT anchored on those figures, not
official forecasts - override them in the app.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BASE_YEAR = 2026
HORIZON_YEAR = 2035

# organic CAGR (peak load) and large-load additions by HORIZON_YEAR (GW)
STATE_SCENARIO = {
    #  state:          (organic CAGR, large-load GW by 2035, evidence tag)
    "Georgia":        (0.010, 7.0,  "src: Georgia Power 2025 IRP (9.4 GW/10y, ~7 GW large load)"),
    "Virginia":       (0.010, 8.0,  "src: Dominion/PJM zone 5.5%/yr; DC load >2x by 2030"),
    "Florida":        (0.009, 2.0,  "src: LTRA 2025 FL peninsula +13% over 9y"),
    "North Carolina": (0.010, 3.5,  "assump: Duke Carolinas forecast ~8x prior growth"),
    "South Carolina": (0.010, 2.0,  "assump: Duke/Dominion SC/Santee Cooper pipeline"),
    "Tennessee":      (0.008, 3.0,  "assump: TVA large-load requests (SERC-Central HIGH risk)"),
    "Alabama":        (0.006, 1.5,  "assump"),
    "Mississippi":    (0.006, 1.5,  "assump"),
    "Louisiana":      (0.010, 3.5,  "assump: industrial/LNG + hyperscale campuses"),
    "Arkansas":       (0.008, 1.0,  "assump"),
    "Missouri":       (0.006, 1.0,  "assump"),
    "Kentucky":       (0.006, 0.5,  "assump"),
}

# new utility-scale solar by 2035 (GW nameplate) - the 2020-vintage case has almost none
SOLAR_ADD_GW = {
    "Georgia": 8.0, "Florida": 18.0, "North Carolina": 6.0, "South Carolina": 3.0,
    "Virginia": 6.0, "Alabama": 2.5, "Tennessee": 2.5, "Mississippi": 1.5,
    "Louisiana": 2.0, "Arkansas": 1.5, "Missouri": 1.0, "Kentucky": 1.0,
}   # [assump] anchored on IRP renewable targets (e.g. Georgia Power +10 GW renewables by 2035)

# new firm gas (CC/CT) by 2035 (GW)  [assump] anchored on IRPs: Duke Carolinas ~9 GW gas by 2033,
# Georgia Power up to ~1.4 GW new gas + uprates, Dominion Chesterfield ~1 GW, others judgement
GAS_ADD_GW = {
    "Georgia": 3.0, "North Carolina": 4.5, "South Carolina": 2.0, "Virginia": 3.5, "Florida": 4.0,
    "Tennessee": 2.5, "Alabama": 1.5, "Mississippi": 1.0, "Louisiana": 2.5, "Arkansas": 0.5,
    "Missouri": 0.5, "Kentucky": 0.5,
}
NEW_GAS_HEAT_RATE = 6.9          # MMBtu/MWh (modern combined cycle)

# transmission build-out: backbone limits grow this fraction per year [assump] - utilities are planning
# large expansions (e.g. Georgia Power 10-yr plan: ~1,000 miles of new lines)
TX_GROWTH_PER_YEAR = 0.03

COAL_RETIRE_FRAC_2035 = 0.30   # [assump] share of coal capacity retired by 2035 (LTRA: >105 GW US retirements)


def ramp(year: int, shape: str = "linear") -> float:
    """Fraction of the 2026->2035 change realised by `year`."""
    f = np.clip((year - BASE_YEAR) / (HORIZON_YEAR - BASE_YEAR), 0, 1.5)
    return float(f if shape == "linear" else f ** 1.3)   # 'back-loaded' option


def pick_hotspots(nodes: pd.DataFrame, load_mw: np.ndarray, state: str, k: int = 10, min_kv: float = 230.0):
    """Hotspot nodes = the k largest mapped-load backbone nodes in a state (existing load
    centres attract new large loads). Returns (node_idx array, weight array summing to 1)."""
    m = (nodes.state == state).to_numpy() & (nodes.kv.to_numpy() >= min_kv)
    idx = np.where(m)[0]
    if len(idx) == 0:
        return np.array([], int), np.array([])
    top = idx[np.argsort(-load_mw[idx])[:k]]
    w = load_mw[top] + 1.0
    return top, w / w.sum()


def build_load_scenario(case: dict, year: int, growth_mult: float = 1.0, large_load_mult: float = 1.0,
                        custom_large_loads: list[dict] | None = None, shape: str = "linear") -> pd.DataFrame:
    """Return per-node DataFrame with columns:
         organic_mw : base-case peak load grown organically to `year`
         large_mw   : added flat large-load (data-centre / industrial) MW
    custom_large_loads: [{'node': idx, 'gw': float}, ...] extra user-defined large loads.
    """
    nodes, base = case["nodes"], case["load_mw"].astype(float)
    n = len(nodes)
    organic, large = base.copy(), np.zeros(n)
    f = ramp(year, shape)
    share = case.get("state_share", {})          # fraction of each state's growth that falls inside this case
    min_kv = case.get("hotspot_min_kv", 230.0)
    # Finer network detail (138 kV / 69 kV cases) carry the local load on lower-voltage nodes, so the 230 kV+ nodes alone would be a poor
    # guide to where new large loads go. Those cases store the load each 230 kV+ node has in the backbone case; using it puts the new
    # data centers on the same buses, in the same amounts, at every level of detail.
    hs_load = case.get("hotspot_load_mw")
    hs_load = base if hs_load is None else np.asarray(hs_load, float)
    for st, (cagr, gw, _) in STATE_SCENARIO.items():
        m = (nodes.state == st).to_numpy()
        organic[m] = base[m] * (1 + cagr * growth_mult) ** (year - BASE_YEAR)
        idx, w = pick_hotspots(nodes, hs_load, st, min_kv=min_kv)
        if len(idx):
            large[idx] += gw * share.get(st, 1.0) * 1000.0 * f * large_load_mult * w
    for c in custom_large_loads or []:
        large[int(c["node"])] += float(c["gw"]) * 1000.0 * f
    return pd.DataFrame({"organic_mw": organic, "large_mw": large})


def scenario_summary(case: dict, years=range(2026, 2036), **kw) -> pd.DataFrame:
    """State-level peak-load trajectory for charts."""
    rows = []
    nodes = case["nodes"]
    for y in years:
        sc = build_load_scenario(case, y, **kw)
        tot = sc.organic_mw + sc.large_mw
        g = pd.DataFrame({"state": nodes.state, "mw": tot, "large": sc.large_mw}).groupby("state").sum()
        for st, r in g.iterrows():
            rows.append(dict(year=y, state=st, peak_mw=r.mw, large_mw=r.large))
    return pd.DataFrame(rows)


def retire_and_add(gens: pd.DataFrame, nodes: pd.DataFrame, year: int, solar_mult: float = 1.0,
                   coal_retire_mult: float = 1.0, seed: int = 7, gas_mult: float = 1.0,
                   gas_price: float = 3.5, share: dict | None = None) -> pd.DataFrame:
    """Return generator table for `year`: retire a share of coal (oldest-last / highest-cost first),
    and add solar PV at plausible nodes (existing generation nodes in each state, seeded)."""
    rng = np.random.default_rng(seed)
    share = share or {}
    g = gens.copy()
    f = ramp(year)
    # coal retirements: highest marginal-cost coal first, within each state
    frac = min(COAL_RETIRE_FRAC_2035 * coal_retire_mult * f, 0.95)
    for st in g.state.unique():
        m = (g.state == st) & (g.fuel == "Coal")
        if not m.any():
            continue
        sub = g[m].sort_values("mc", ascending=False)
        target = frac * sub.pmax.sum()
        cum = sub.pmax.cumsum()
        drop = sub.index[cum <= target]
        g.loc[drop, "pmax"] = 0.0
    g = g[g.pmax > 0].copy()
    # new solar
    new = []
    for st, gw in SOLAR_ADD_GW.items():
        mw = gw * share.get(st, 1.0) * 1000 * f * solar_mult
        if mw <= 0:
            continue
        cand = nodes.index[(nodes.state == st)].to_numpy()
        if len(cand) == 0:
            continue
        # sites: prefer 230/345 kV nodes that already host generation (interconnection exists)
        hostgen = g[g.state == st].groupby("node").pmax.sum()
        pool = hostgen.index.to_numpy() if len(hostgen) else cand
        k = int(np.clip(mw / 150, 3, 40))
        sel = rng.choice(pool, size=min(k, len(pool)), replace=False)
        for nd in sel:
            new.append(dict(bus=int(nodes.bus[nd]), id="PV", pg=0.0, status=1, pmax=mw / len(sel), pmin=0.0,
                            fuel="Solar", unit="PV", iob=0.0, pos=-1, node=int(nd), state=st, mc=0.0))
    # new gas: brownfield - at existing gas/coal plant nodes (interconnection + fuel already there)
    for st, gw in GAS_ADD_GW.items():
        mw = gw * share.get(st, 1.0) * 1000 * f * gas_mult
        if mw <= 0:
            continue
        host = g[(g.state == st) & g.fuel.isin(["Natural Gas", "Coal"])].groupby("node").pmax.sum()
        if len(host) == 0:
            continue
        top = host.sort_values(ascending=False).index[:8]
        for nd in top:
            new.append(dict(bus=int(nodes.bus[nd]), id="NG", pg=0.0, status=1, pmax=mw / len(top), pmin=0.0,
                            fuel="Natural Gas", unit="CC", iob=NEW_GAS_HEAT_RATE, pos=-1, node=int(nd), state=st,
                            mc=gas_price * NEW_GAS_HEAT_RATE + 2.5))
    if new:
        g = pd.concat([g, pd.DataFrame(new)], ignore_index=True)
    return g.reset_index(drop=True)
