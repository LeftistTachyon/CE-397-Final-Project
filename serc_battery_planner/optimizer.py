"""Multi-period DC-OPF with battery siting/sizing (sparse LP on SciPy's HiGHS).

Model (per representative day, hourly, weighted by days/yr)
-----------------------------------------------------------
  min   sum_t w_t [ sum_i mc_i g_{i,t} + VOLL*shed_t + PEN*overload_{l,t} ]
        + sum_k  AnnualCost * P_k                          (battery capex annuity + FOM)
  s.t.  nodal balance:  sum g + d - c + shed - B*theta = load - boundary_import      (all n,t)
        line limits  |b_l (theta_a - theta_b)| <= limit_{l,t} + overload  (generated lazily; limit_{l,t} = rating x
                     ambient-temperature multiplier when real weather is used, see weather_data.py)
        battery:  s_{t+1} = s_t + eta_c c_t - d_t/eta_d  (cyclic per day),  c,d <= P_k,  s <= dur*P_k
        sum_k P_k <= PowerBudget,  P_k <= SiteCap
        generator bounds: availability x weather (solar/wind capacity factors; hourly gas/coal derates with
                     real weather), nuclear must-run
Batteries are chosen from a candidate node set (screened by LMP spread/congestion) and sized by
the LP itself. LMPs are recovered from the duals of the nodal balance rows, so consumer payments
(sum LMP x load) can be reported next to production cost.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import OptimizeResult, linprog

import config as C
import demand as D
import weather as W

BASE_MVA = 100.0


# ---------------------------------------------------------------------------
@dataclass
class Scenario:
    year: int = 2035
    growth_mult: float = 1.0
    large_load_mult: float = 1.0
    stress: str = "Normal weather"
    solar_mult: float = 1.0
    coal_retire_mult: float = 1.0
    fuel_price: dict = field(default_factory=dict)  # overrides $/MMBtu
    custom_large_loads: list = field(default_factory=list)  # [{'node': idx, 'gw': x}]
    seasons: tuple = ("summer", "winter", "shoulder")
    step_h: int = 1  # time resolution: 1 = hourly, 2/3/4 = faster, coarser
    congestion_value: float = (
        500.0  # $/MWh value of relieving a line overload (= cost of the
    )
    # fix you cannot build in time: redispatch/curtail/upgrade)
    voll: float = (
        C.VOLL
    )  # $/MWh value of lost load (reliability value of avoided shedding)
    nodal_shed: bool = (
        True  # lost load can occur at each load node (False = one system-wide slack)
    )
    allow_interchange: bool = True  # keep ties as priced import/export ports
    tie_use_frac: float = (
        0.3  # share of tie thermal capacity usable (neighbours' limits)
    )
    import_price: float = (
        60.0  # $/MWh paid for extra imports (neighbour marginal cost + wheeling)
    )
    export_price: float = (
        25.0  # $/MWh credited for extra exports (must be <= import_price)
    )
    max_net_import_mw: float | None = (
        None  # optional cap on the region's total net import
    )
    gas_mult: float = 1.0  # scale new-gas additions
    tx_growth: float | None = (
        None  # per-year backbone growth (default demand.TX_GROWTH_PER_YEAR)
    )
    line_rating_mult: float | None = (
        None  # None -> case default (1.15 for the reduced SERC case, 1.0 for a full case)
    )
    # (SERC case: 1.15 allowance for omitted lower-voltage paths,
    #  calibrated so the 2026 base case is overload-free)


@dataclass
class BatterySpec:
    duration_h: float = C.BATTERY["duration_h"]
    capex_per_kwh: float = C.BATTERY["capex_per_kwh"]
    capex_per_kw: float = C.BATTERY["capex_per_kw"]
    fom_per_kw_year: float = C.BATTERY["fom_per_kw_year"]
    life_years: int = C.BATTERY["life_years"]
    discount_rate: float = C.BATTERY["discount_rate"]
    round_trip_eff: float = C.BATTERY["round_trip_eff"]

    name: str = "Li-ion LFP 4h"
    family: str = "Lithium-ion"

    @classmethod
    def from_type(cls, name: str, **overrides) -> "BatterySpec":
        p = dict(C.BATTERY_TYPES[name])
        p.update(overrides)
        return cls(name=name, **p)

    @property
    def crf(self):
        r, n = self.discount_rate, self.life_years
        return r * (1 + r) ** n / ((1 + r) ** n - 1)

    @property
    def annual_cost_per_mw(self) -> float:
        capex = (
            self.capex_per_kw + self.capex_per_kwh * self.duration_h
        ) * 1000.0  # $/MW
        return capex * self.crf + self.fom_per_kw_year * 1000.0

    @property
    def capex_per_mw(self) -> float:
        return (self.capex_per_kw + self.capex_per_kwh * self.duration_h) * 1000.0


# ---------------------------------------------------------------------------
# Network + inputs
# ---------------------------------------------------------------------------
class Network:
    def __init__(self, nodes, lines):
        self.nodes, self.lines = nodes, lines
        self.N, self.L = len(nodes), len(lines)
        self.a, self.b = lines.a.to_numpy(), lines.b.to_numpy()
        self.bsus = 1.0 / lines.x.to_numpy()  # pu susceptance
        A = sp.coo_matrix(
            (
                np.r_[np.ones(self.L), -np.ones(self.L)],
                (np.r_[np.arange(self.L), np.arange(self.L)], np.r_[self.a, self.b]),
            ),
            shape=(self.L, self.N),
        ).tocsr()
        self.A = A
        self.Bmw = (A.T @ sp.diags(self.bsus * BASE_MVA) @ A).tocsr()  # MW / rad
        self.ref = 0


@dataclass
class Inputs:
    net: Network
    periods: list  # [(season, hour)]
    weights: np.ndarray  # days/yr per period
    day_len: int
    load: np.ndarray  # (T, N) MW
    bi: np.ndarray  # (N,) boundary inflow MW
    gens: pd.DataFrame  # aggregated gens (node, fuel, state, mc, pmax_nameplate)
    pmax: np.ndarray  # (T, G)
    pmin: np.ndarray  # (T, G)
    limit: np.ndarray  # (L,)
    scenario: Scenario
    dt: float = 1.0  # hours per period
    tie_cap: np.ndarray | None = (
        None  # (N,) thermal capacity of interconnections at each node (MW)
    )
    limit_mult: np.ndarray | None = (
        None  # weather multiplier on line limits (ambient-adjusted ratings):
    )
    # (T,) one value per period, or (T, L) one per period and line

    def limits_t(self) -> np.ndarray:
        """(T, L) line limits in each period (static limit x that period's weather multiplier)."""
        if self.limit_mult is None:
            return np.repeat(self.limit[None, :], len(self.periods), axis=0)
        m = np.asarray(self.limit_mult, float)
        return self.limit[None, :] * (m[:, None] if m.ndim == 1 else m)


def aggregate_gens(g: pd.DataFrame) -> pd.DataFrame:
    g = g.copy()
    g["w"] = g.pmax.clip(lower=1e-6)
    g["mcw"] = g.mc * g.w
    agg = g.groupby(["node", "fuel"], as_index=False).agg(
        pmax=("pmax", "sum"),
        mcw=("mcw", "sum"),
        w=("w", "sum"),
        state=("state", "first"),
        pg=("pg", "sum"),
    )
    agg["mc"] = agg.mcw / agg.w
    return agg[["node", "fuel", "state", "mc", "pmax", "pg"]].reset_index(drop=True)


def build_inputs(case: dict, scen: Scenario, profiles: dict | None = None) -> Inputs:
    net = Network(case["nodes"], case["lines"])
    nodes = case["nodes"]
    # --- generator fleet for this year
    import case_loader as CL

    gens = case["gens"].copy()
    gens["mc"] = CL.marginal_cost(gens, scen.fuel_price)
    gprice = scen.fuel_price.get("Natural Gas", C.FUEL_PRICE["Natural Gas"])
    gens = D.retire_and_add(
        gens,
        nodes,
        scen.year,
        scen.solar_mult,
        scen.coal_retire_mult,
        gas_mult=scen.gas_mult,
        gas_price=gprice,
        share=case.get("state_share"),
    )
    gens["mc"] = np.where(gens.fuel == "Solar", 0.0, gens.mc)
    txg = D.TX_GROWTH_PER_YEAR if scen.tx_growth is None else scen.tx_growth
    tx_mult = (1 + txg) ** max(scen.year - D.BASE_YEAR, 0)
    agg = aggregate_gens(gens)
    # --- load scenario
    sc = D.build_load_scenario(
        case, scen.year, scen.growth_mult, scen.large_load_mult, scen.custom_large_loads
    )
    base = case["load_mw"].astype(float)
    organic, large = sc.organic_mw.to_numpy(), sc.large_mw.to_numpy()
    prof = profiles or W.build_profiles(scen.stress)
    hours = list(range(0, 24, scen.step_h))
    dt = float(scen.step_h)
    periods, rows_load, wts, pm, pn, lmult = [], [], [], [], [], []
    node_region = np.array([W.region_of_state(s) for s in nodes.state])
    g_region = np.array([W.region_of_state(s) for s in agg.state])
    for season in scen.seasons:
        p = prof[season]
        bs = p.get("base", season)  # extra weather days (events) inherit a base season
        # real weather (weather_data.py): every node has a weather cell; arrays below are (cells, 24)
        cell = p.get("cell")
        if cell is not None:
            cell = np.asarray(cell, int)
            gcell = cell[agg.node.to_numpy()]  # weather cell of each generator block
            ca, cb = cell[net.a], cell[net.b]  # ... and of both ends of each line
        fuel_c = (p.get("fuel_c") or {}) if cell is not None else {}
        org_s = base + (organic - base) * (
            W.WINTER_GROWTH_BONUS if bs == "winter" else 1.0
        )
        state_shapes = p.get("organic_load_by_state")
        organic_shape = (
            p["peak_ratio"] * p["load"]
            if state_shapes is None
            else np.stack([state_shapes[state] for state in nodes.state], axis=1)
        )
        for h in hours:
            periods.append((season, h))
            lf = (
                p["load_c"][cell, h]
                if cell is not None and p.get("load_c") is not None
                else 1.0
            )  # demand response by node
            ld = (org_s * organic_shape[h] * lf + large * p["large"][h]) * p[
                "load_mult"
            ]
            rows_load.append(ld)
            wts.append(p["days"] * dt)
            av = C.AVAILABILITY[bs]
            # a line is limited by its hotter end (the lower of the two ambient-adjusted ratings)
            lmult.append(
                np.minimum(p["line_c"][ca, h], p["line_c"][cb, h])
                if cell is not None and p.get("line_c") is not None
                else None
            )
            cap = np.zeros(len(agg))
            mn = np.zeros(len(agg))
            for k, (fuel, pmx, reg) in enumerate(zip(agg.fuel, agg.pmax, g_region)):
                if fuel == "Solar":
                    cap[k] = (
                        pmx
                        * (
                            p["solar_c"][gcell[k], h]
                            if cell is not None
                            else p["solar"][reg][h]
                        )
                        * p["solar_mult"]
                    )
                elif fuel == "Wind":
                    cap[k] = pmx * (
                        p["wind_c"][gcell[k], h] if cell is not None else p["wind"][h]
                    )
                else:
                    cap[k] = (
                        pmx
                        * av.get(fuel, 0.8)
                        * p["thermal_mult"]
                        * (fuel_c[fuel][gcell[k], h] if fuel in fuel_c else 1.0)
                    )
                    if fuel == "Nuclear":
                        mn[k] = C.NUCLEAR_MUST_RUN * cap[k]
            pm.append(cap)
            pn.append(mn)
    T = len(periods)
    day_len = len(hours)
    return Inputs(
        net=net,
        periods=periods,
        weights=np.array(wts, float),
        day_len=day_len,
        load=np.vstack(rows_load),
        bi=case["boundary_mw"].astype(float),
        gens=agg,
        pmax=np.vstack(pm),
        pmin=np.vstack(pn),
        limit=case["lines"].limit.to_numpy()
        * (
            scen.line_rating_mult
            if scen.line_rating_mult is not None
            else case.get("line_rating_mult", 1.15)
        )
        * tx_mult,
        scenario=scen,
        dt=dt,
        tie_cap=case.get("tie_cap_mw"),
        limit_mult=(
            np.vstack([np.ones(net.L) if m is None else m for m in lmult])
            if any(m is not None for m in lmult)
            else None
        ),
    )


# ---------------------------------------------------------------------------
# LP assembly + solve
# ---------------------------------------------------------------------------
@dataclass
class Result:
    status: str
    objective: float  # $/yr incl. congestion penalty
    prod_cost: float  # $/yr (fuel + VOM)
    unserved_mwh: float  # MWh/yr
    overload_mwh: float
    batt_annual_cost: float
    consumer_payment: float  # $/yr  sum LMP x load
    lmp: np.ndarray  # (T, N)
    battery_mw: dict  # node -> MW
    gen_dispatch: np.ndarray  # (T, G)
    batt: dict  # node -> dict(c,d,s arrays)
    flows: np.ndarray  # (T, L)
    solve_s: float
    iters: int
    active_lines: int
    load_mwh: float
    interchange_cost: float = 0.0  # $/yr net cost of extra imports minus export credits
    net_import: np.ndarray | None = (
        None  # (T, N) net inflow over ties incl. base interchange
    )
    scenario: Scenario | None = None
    periods: list | None = None
    weights: np.ndarray | None = None
    active_line_indices: np.ndarray | None = None
    units: list | None = None  # one entry per (site, technology) that was built: node, tech, family, MW, series


def _solve_once(
    inp: Inputs,
    cand: np.ndarray,
    p_fixed: np.ndarray | None,
    spec: BatterySpec,
    p_site_max: float,
    p_total_max: float,
    active: np.ndarray,
    want_duals: bool,
    time_limit=900,
    p_existing: np.ndarray | None = None,
    unit_specs: list | None = None,
):
    net, T, G, N = inp.net, len(inp.periods), len(inp.gens), inp.net.N
    K = len(cand)
    # one battery 'unit' per (site, technology); with a single technology every unit shares `spec`
    us = unit_specs if unit_specs is not None else [spec] * K
    u_dur = np.array([u.duration_h for u in us], float)
    u_eta = np.sqrt(np.array([u.round_trip_eff for u in us], float))
    u_cost = np.array([u.annual_cost_per_mw for u in us], float)
    sc0 = inp.scenario
    shn = (
        np.where(inp.load.max(axis=0) > 0.5)[0]
        if sc0.nodal_shed
        else np.array([net.ref])
    )
    nsh = len(shn)
    nb = G + N + nsh  # per-period block: g, theta, shed (at load nodes)
    off_bat = T * nb  # c,d,s blocks
    nbat = 3 * K
    off_P = off_bat + T * nbat
    nP = K
    n_act = len(active)
    lim_t = (
        inp.limits_t()
    )  # (T, L): ratings can differ by hour and by line with real weather
    sc = inp.scenario
    use_ports = bool(
        sc.allow_interchange and inp.tie_cap is not None and (inp.tie_cap > 0).any()
    )
    pnodes = np.where(inp.tie_cap > 0)[0] if use_ports else np.array([], int)
    Q = len(pnodes)
    off_port = off_P + nP  # (import, export) per tie node per t
    off_ov = off_port + T * 2 * Q  # overload+ , overload- per active line per t
    nvar = off_ov + 2 * n_act * T

    def vg(t):
        return t * nb

    def vth(t):
        return t * nb + G

    def vsh(t):
        return t * nb + G + N

    def vc(t):
        return off_bat + t * nbat

    def vd(t):
        return off_bat + t * nbat + K

    def vs(t):
        return off_bat + t * nbat + 2 * K

    def vip(t):
        return off_port + t * 2 * Q

    def vex(t):
        return off_port + t * 2 * Q + Q

    # --- objective & bounds
    cost = np.zeros(nvar)
    lb = np.zeros(nvar)
    ub = np.full(nvar, np.inf)
    mc = inp.gens.mc.to_numpy()
    w = inp.weights
    for t in range(T):
        cost[vg(t) : vg(t) + G] = w[t] * mc
        lb[vg(t) : vg(t) + G] = inp.pmin[t]
        ub[vg(t) : vg(t) + G] = inp.pmax[t]
        lb[vth(t) : vth(t) + N] = -np.inf
        lb[vth(t) + net.ref] = 0.0
        ub[vth(t) + net.ref] = 0.0
        cost[vsh(t) : vsh(t) + nsh] = w[t] * sc0.voll
        if sc0.nodal_shed:
            ub[vsh(t) : vsh(t) + nsh] = inp.load[
                t, shn
            ]  # cannot shed more than the node's load
    if K:
        if p_fixed is None:
            cost[off_P : off_P + K] = u_cost
            ex = np.zeros(K) if p_existing is None else p_existing
            lb[off_P : off_P + K] = ex
            ub[off_P : off_P + K] = ex + p_site_max
        else:
            lb[off_P : off_P + K] = p_fixed
            ub[off_P : off_P + K] = p_fixed
            cost[off_P : off_P + K] = 0.0
    if Q:
        u = sc.tie_use_frac * inp.tie_cap[pnodes]
        b0 = inp.bi[pnodes]
        for t in range(T):
            ub[vip(t) : vip(t) + Q] = np.maximum(0.0, u - b0)
            ub[vex(t) : vex(t) + Q] = np.maximum(0.0, u + b0)
            cost[vip(t) : vip(t) + Q] = w[t] * sc.import_price
            cost[vex(t) : vex(t) + Q] = -w[t] * sc.export_price
    if n_act:
        for t in range(T):
            o = off_ov + 2 * n_act * t
            cost[o : o + 2 * n_act] = w[t] * inp.scenario.congestion_value

    # --- equality rows: nodal balance (T*N) + battery soc (T*K)
    M = sp.coo_matrix(
        (np.ones(G), (inp.gens.node.to_numpy(), np.arange(G))), shape=(N, G)
    ).tocsr()
    Dk = (
        sp.coo_matrix((np.ones(K), (cand, np.arange(K))), shape=(N, K)).tocsr()
        if K
        else None
    )
    eye_ref = sp.coo_matrix(
        (np.ones(nsh), (shn, np.arange(nsh))), shape=(N, nsh)
    ).tocsr()
    Dq = (
        sp.coo_matrix((np.ones(Q), (pnodes, np.arange(Q))), shape=(N, Q)).tocsr()
        if Q
        else None
    )
    Bneg = -net.Bmw
    blocks_r, blocks_c, blocks_v = [], [], []
    beq = np.zeros(T * N + T * K)

    def add(r0, c0, mat):
        mat = mat.tocoo()
        blocks_r.append(mat.row + r0)
        blocks_c.append(mat.col + c0)
        blocks_v.append(mat.data)

    for t in range(T):
        r0 = t * N
        add(r0, vg(t), M)
        add(r0, vth(t), Bneg)
        add(r0, vsh(t), eye_ref)
        if K:
            add(r0, vd(t), Dk)
            add(r0, vc(t), -Dk)
        if Q:
            add(r0, vip(t), Dq)
            add(r0, vex(t), -Dq)
        beq[r0 : r0 + N] = inp.load[t] - inp.bi
    if K:
        dl = inp.day_len
        for t in range(T):
            day, h = divmod(t, dl)
            tn = day * dl + (h + 1) % dl
            r0 = T * N + t * K
            ik = sp.identity(K, format="coo")
            add(r0, vs(tn), ik)
            add(r0, vs(t), -ik)
            add(r0, vc(t), -inp.dt * sp.diags(u_eta, format="coo"))
            add(r0, vd(t), inp.dt * sp.diags(1.0 / u_eta, format="coo"))
    Aeq = sp.coo_matrix(
        (
            np.concatenate(blocks_v),
            (np.concatenate(blocks_r), np.concatenate(blocks_c)),
        ),
        shape=(T * N + T * K, nvar),
    ).tocsr()

    # --- inequality rows: battery power/energy links (3*T*K), budget (1), line limits (2*n_act*T)
    ir, ic, iv, bub = [], [], [], []
    nrow = 0
    if K:
        for t in range(T):
            for blk, (fn, coef) in enumerate([(vc, 1.0), (vd, 1.0), (vs, 1.0)]):
                rows = nrow + np.arange(K)
                ir.append(rows)
                ic.append(fn(t) + np.arange(K))
                iv.append(np.full(K, 1.0))
                ir.append(rows)
                ic.append(off_P + np.arange(K))
                iv.append(-u_dur if blk == 2 else -np.ones(K))
                bub.append(np.zeros(K))
                nrow += K
        if p_fixed is None:
            ir.append(np.full(K, nrow))
            ic.append(off_P + np.arange(K))
            iv.append(np.ones(K))
            bub.append(np.array([p_total_max]))
            nrow += 1
            # several technologies can share a site: their power together stays within the site cap
            if len(np.unique(cand)) < K:
                for nd in np.unique(cand):
                    idx = np.where(cand == nd)[0]
                    if len(idx) > 1:
                        ir.append(np.full(len(idx), nrow))
                        ic.append(off_P + idx)
                        iv.append(np.ones(len(idx)))
                        ex_sum = 0.0 if p_existing is None else float(np.asarray(p_existing)[idx].sum())
                        bub.append(np.array([p_site_max + ex_sum]))
                        nrow += 1
    if Q and sc.max_net_import_mw is not None:
        for t in range(T):
            ir.append(np.full(2 * Q, nrow))
            ic.append(np.r_[vip(t) + np.arange(Q), vex(t) + np.arange(Q)])
            iv.append(np.r_[np.ones(Q), -np.ones(Q)])
            bub.append(np.array([sc.max_net_import_mw - inp.bi[pnodes].sum()]))
            nrow += 1
    n_batt_rows = nrow
    if n_act:
        ba = net.bsus[active] * BASE_MVA
        for t in range(T):
            o = off_ov + 2 * n_act * t
            rows_p = nrow + np.arange(n_act)
            rows_m = nrow + n_act + np.arange(n_act)
            # +flow - ov+ <= limit
            for rws, sgn, ovo in ((rows_p, 1.0, 0), (rows_m, -1.0, n_act)):
                ir.append(rws)
                ic.append(vth(t) + net.a[active])
                iv.append(sgn * ba)
                ir.append(rws)
                ic.append(vth(t) + net.b[active])
                iv.append(-sgn * ba)
                ir.append(rws)
                ic.append(o + ovo + np.arange(n_act))
                iv.append(np.full(n_act, -1.0))
                bub.append(lim_t[t, active])
            nrow += 2 * n_act
    if nrow:
        Aub = sp.coo_matrix(
            (np.concatenate(iv), (np.concatenate(ir), np.concatenate(ic))),
            shape=(nrow, nvar),
        ).tocsr()
        bub = np.concatenate(bub)
    else:
        Aub, bub = None, None

    bounds = np.column_stack((lb, ub))
    t0 = time.time()
    options = dict(time_limit=time_limit, presolve=True)
    if K or T == 1:
        res = linprog(cost / 1e3, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq,
                      bounds=bounds, method="highs-ipm", options=options)
    else:
        # The original matrix stores dispatch, ties, and overloads in separate
        # blocks. Collect the columns and inequality rows owned by each period.
        columns = [
            np.r_[vg(t):vg(t) + nb, vip(t):vip(t) + 2 * Q,
                  off_ov + 2 * n_act * t:off_ov + 2 * n_act * (t + 1)]
            for t in range(T)
        ]
        inequality_rows = [
            np.r_[([t] if n_batt_rows else []),
                  np.arange(n_batt_rows + 2 * n_act * t,
                            n_batt_rows + 2 * n_act * (t + 1))].astype(int)
            for t in range(T)
        ]
        res = _solve_independent_periods(
            cost / 1e3, bounds, Aeq, beq, Aub, bub, columns, inequality_rows, time_limit
        )
    dt = time.time() - t0
    return (
        res,
        dt,
        dict(
            T=T,
            G=G,
            N=N,
            K=K,
            Q=Q,
            nsh=nsh,
            pnodes=pnodes,
            vip=vip,
            vex=vex,
            vg=vg,
            vth=vth,
            vsh=vsh,
            vc=vc,
            vd=vd,
            vs=vs,
            off_P=off_P,
            off_ov=off_ov,
            n_act=n_act,
        ),
    )


def _solve_independent_periods(cost, bounds, aeq, beq, aub, bub, columns, inequality_rows,
                               time_limit):
    """Without storage, the network, tie limits, and objective separate by period."""
    result = OptimizeResult(status=0, fun=0.0, x=np.empty(len(cost)),
                            eqlin=OptimizeResult(marginals=np.empty(len(beq))))
    deadline = time.monotonic() + time_limit
    buses = len(beq) // len(columns)
    for t, (cols, limits) in enumerate(zip(columns, inequality_rows)):
        rows = slice(t * buses, (t + 1) * buses)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return OptimizeResult(status=1, message="Time limit reached in baseline periods.")
        current = linprog(
            cost[cols], A_eq=aeq[rows][:, cols], b_eq=beq[rows], bounds=bounds[cols],
            A_ub=aub[limits][:, cols] if len(limits) else None,
            b_ub=bub[limits] if len(limits) else None,
            method="highs-ds", options=dict(time_limit=remaining, presolve=True),
        )
        if current.status:
            return current
        result.x[cols] = current.x
        result.fun += current.fun
        result.eqlin.marginals[rows] = current.eqlin.marginals
    return result


def _mw_by_node(cand, Pk) -> dict:
    out: dict = {}
    for j, nd in enumerate(cand):
        if Pk[j] > 1e-3:
            out[int(nd)] = out.get(int(nd), 0.0) + float(Pk[j])
    return out


def solve(
    inp: Inputs,
    cand=None,
    p_fixed=None,
    spec: BatterySpec | None = None,
    p_site_max=500.0,
    p_total_max=5000.0,
    max_iter=10,
    verbose=True,
    p_existing=None,
    initial_active_lines=None,
    techs=None,
) -> Result:
    """Solve the co-optimisation. `cand` = candidate battery nodes (array of node idx).
    If `p_fixed` (MW per candidate) is given, batteries are fixed and only operation is optimised.
    """
    spec = spec or BatterySpec()
    cand = np.array(cand if cand is not None else [], int)
    unit_specs = None
    if techs:  # 'optimal battery': every site may use any of these technologies (the LP picks)
        unit_specs = [t for _ in range(len(cand)) for t in techs]
        cand = np.repeat(cand, len(techs))
        if p_existing is not None:
            p_existing = np.repeat(np.asarray(p_existing, float), len(techs))
    net = inp.net
    T, G, N = len(inp.periods), len(inp.gens), net.N

    # initial active lines: those loaded > 70% in the calibrated base case
    lines = net.lines
    base_f = (
        np.abs(lines.flow_reduced.to_numpy())
        if "flow_reduced" in lines
        else np.zeros(net.L)
    )
    lim_t = inp.limits_t()  # (T, L): weather can change ratings hour by hour
    active = np.where(base_f > 0.7 * lim_t.min(axis=0))[0]
    if initial_active_lines is not None:
        active = np.union1d(active, initial_active_lines)
    t_total = 0.0
    for it in range(1, max_iter + 1):
        solved_active = active
        res, dt, ix = _solve_once(
            inp,
            cand,
            p_fixed,
            spec,
            p_site_max,
            p_total_max,
            active,
            True,
            p_existing=p_existing,
            unit_specs=unit_specs,
        )
        t_total += dt
        if res.status != 0:
            raise RuntimeError(f"LP failed: {res.message}")
        x = res.x
        th = np.vstack([x[ix["vth"](t) : ix["vth"](t) + N] for t in range(T)])
        flows = (th[:, net.a] - th[:, net.b]) * net.bsus * BASE_MVA
        viol = np.abs(flows) - lim_t * (1 + 1e-4)
        vmax = viol.max(axis=0)
        newv = np.where(vmax > 1.0)[0]
        newv = np.setdiff1d(newv, active)
        if verbose:
            print(
                f"    iter {it}: obj={res.fun*1e3/1e6:,.1f} M$  active_lines={len(active)}  new_violations={len(newv)}  ({dt:.1f}s)"
            )
        if len(newv) == 0:
            break
        newv = newv[np.argsort(-vmax[newv])][:250]
        active = np.union1d(active, newv)

    # --- extract
    K, w = len(cand), inp.weights
    g = np.vstack([x[ix["vg"](t) : ix["vg"](t) + G] for t in range(T)])
    shed = np.array(
        [x[ix["vsh"](t) : ix["vsh"](t) + ix["nsh"]].sum() for t in range(T)]
    )
    Pk = x[ix["off_P"] : ix["off_P"] + K] if K else np.array([])
    batt, units = {}, []
    us = unit_specs if unit_specs is not None else [spec] * K
    for j, nd in enumerate(cand):
        if Pk[j] > 1e-3:
            ser = dict(
                c=np.array([x[ix["vc"](t) + j] for t in range(T)]),
                d=np.array([x[ix["vd"](t) + j] for t in range(T)]),
                s=np.array([x[ix["vs"](t) + j] for t in range(T)]),
            )
            units.append(dict(node=int(nd), tech=us[j].name, family=us[j].family, MW=float(Pk[j]), duration_h=us[j].duration_h, **ser))
            if int(nd) in batt:  # several technologies at one site: the site's series is their sum
                for key in ("c", "d", "s"):
                    batt[int(nd)][key] = batt[int(nd)][key] + ser[key]
            else:
                batt[int(nd)] = {k: v.copy() for k, v in ser.items()}
    ov = 0.0
    if ix["n_act"]:
        for t in range(T):
            o = ix["off_ov"] + 2 * ix["n_act"] * t
            ov += w[t] * x[o : o + 2 * ix["n_act"]].sum()
    # LMPs: duals of nodal balance rows (res.eqlin.marginals, in k$ per MW-period-weight) -> $/MWh
    marg = res.eqlin.marginals[: T * N].reshape(T, N)
    lmp = marg * 1e3 / w[:, None]
    mcv = inp.gens.mc.to_numpy()
    sc = inp.scenario
    Q, pn = ix["Q"], ix["pnodes"]
    net_imp = np.zeros((T, N))
    net_imp[:] = inp.bi[None, :]
    ic_cost = 0.0
    if Q:
        ip = np.vstack([x[ix["vip"](t) : ix["vip"](t) + Q] for t in range(T)])
        ex = np.vstack([x[ix["vex"](t) : ix["vex"](t) + Q] for t in range(T)])
        net_imp[:, pn] += ip - ex
        ic_cost = float(
            (w[:, None] * (ip * sc.import_price - ex * sc.export_price)).sum()
        )
    prod = (
        float((w[:, None] * g * mcv[None, :]).sum()) + ic_cost
    )  # fuel/O&M + net purchases over ties
    consumer = float((w[:, None] * lmp * inp.load).sum())
    load_mwh = float((w * inp.load.sum(axis=1)).sum())
    return Result(
        status="optimal",
        objective=res.fun * 1e3,
        prod_cost=prod,
        unserved_mwh=float((w * shed).sum()),
        overload_mwh=ov,
        batt_annual_cost=float(sum(Pk[j] * us[j].annual_cost_per_mw for j in range(K))) if K else 0.0,
        consumer_payment=consumer,
        lmp=lmp,
        battery_mw=_mw_by_node(cand, Pk),
        units=units,
        gen_dispatch=g,
        batt=batt,
        flows=flows,
        solve_s=t_total,
        iters=it,
        interchange_cost=ic_cost,
        net_import=net_imp,
        active_lines=len(solved_active),
        active_line_indices=solved_active,
        load_mwh=load_mwh,
        scenario=inp.scenario,
        periods=inp.periods,
        weights=inp.weights,
    )
