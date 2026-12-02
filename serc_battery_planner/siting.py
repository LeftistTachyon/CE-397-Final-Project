"""Battery siting workflow: screen -> co-optimise -> evaluate -> (optionally) sequential greedy.

1. baseline   : multi-period DC-OPF with no new batteries  -> LMPs, congestion
2. screening  : rank nodes by LMP spread (arbitrage value) + congestion premium, with a per-state cap
3. sizing LP  : co-optimise battery MW at candidate nodes against operations (optimizer.solve)
4. evaluation : production cost, consumer payments (LMP x load), unresolved overload, net benefit
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import config as C
import optimizer as O


def screen_candidates(
    base: O.Result,
    inp: O.Inputs,
    k: int = 40,
    per_state_cap: float = 0.30,
    min_mw: float = 25.0,
) -> pd.DataFrame:
    """Score every node: value = weighted mean of (daily max LMP - daily min LMP)  [arbitrage]
                           + congestion premium (peak-period LMP above system average).
    Only nodes with real load or generation nearby are eligible (batteries need an interconnection).
    """
    T, N = base.lmp.shape
    dl = inp.day_len
    nd = T // dl
    lm = base.lmp.reshape(nd, dl, N)
    w_day = inp.weights.reshape(nd, dl)[:, 0] / inp.dt
    spread = ((lm.max(axis=1) - lm.min(axis=1)) * w_day[:, None]).sum(
        axis=0
    ) / w_day.sum()
    sys_mean = base.lmp.mean(axis=1, keepdims=True)
    peak_t = inp.load.sum(axis=1) >= np.quantile(inp.load.sum(axis=1), 0.75)
    premium = np.clip(base.lmp[peak_t] - sys_mean[peak_t], 0, None).mean(axis=0)
    score = spread + premium
    load_n = inp.load.max(axis=0)
    gen_n = np.zeros(N)
    np.add.at(gen_n, inp.gens.node.to_numpy(), inp.pmax.max(axis=0))
    eligible = (load_n + gen_n) > min_mw
    df = pd.DataFrame(
        {
            "node": np.arange(N),
            "bus": inp.net.nodes.bus,
            "name": inp.net.nodes.name.str.strip(),
            "state": inp.net.nodes.state,
            "kv": inp.net.nodes.kv,
            "spread": spread,
            "premium": premium,
            "score": np.where(eligible, score, -1),
            "peak_load_mw": load_n,
        }
    )
    nn = inp.net.nodes
    if "batt_ok" in nn:  # only real substation buses may host a battery
        df = df[nn.batt_ok.to_numpy()[df.node.to_numpy()]]
    df = df[df.score > 0].sort_values("score", ascending=False)
    if "sub" in nn:  # one candidate per substation (keep the best-scoring bus)
        sub = nn["sub"].to_numpy()[df.node.to_numpy()]
        df = df[~pd.Series(sub, index=df.index).duplicated() | (sub < 0)]
    cap = max(1, int(np.ceil(k * per_state_cap)))
    picks, cnt = [], {}
    for i, r in df.iterrows():
        if cnt.get(r.state, 0) >= cap:
            continue
        picks.append(i)
        cnt[r.state] = cnt.get(r.state, 0) + 1
        if len(picks) >= k:
            break
    return df.loc[picks].reset_index(drop=True)


@dataclass
class StudyResult:
    scenario: O.Scenario
    base: O.Result
    opt: O.Result
    candidates: pd.DataFrame
    sites: pd.DataFrame
    summary: pd.DataFrame
    inp: O.Inputs
    spec: O.BatterySpec
    techs: list | None = None  # technologies the optimizer could pick from at every site ('optimal battery' runs)


def summarize(base: O.Result, opt: O.Result, spec: O.BatterySpec) -> pd.DataFrame:
    def row(name, r):
        return dict(
            case=name,
            production_cost_M=r.prod_cost / 1e6,
            battery_annual_cost_M=r.batt_annual_cost / 1e6,
            total_system_cost_M=(r.prod_cost + r.batt_annual_cost) / 1e6,
            consumer_payment_M=r.consumer_payment / 1e6,
            consumer_cost_per_MWh=r.consumer_payment / r.load_mwh,
            system_cost_per_MWh=(r.prod_cost + r.batt_annual_cost) / r.load_mwh,
            unresolved_overload_GWh=r.overload_mwh / 1e3,
            unserved_GWh=r.unserved_mwh / 1e3,
            battery_MW=sum(r.battery_mw.values()),
        )

    return pd.DataFrame(
        [row("No new batteries", base), row("With optimised batteries", opt)]
    )


def economics(base: O.Result, opt: O.Result) -> dict:
    """Decompose the value of the battery plan. All $/yr (the sum reconciles exactly with the LP objective).
    production_saving   = drop in fuel + O&M (+ net interchange purchases)
    congestion_benefit  = relieved line overload x congestion value
    reliability_benefit = avoided unserved energy x value of lost load
    breakeven_congestion_value = $/MWh of relieved overload at which the plan exactly pays for itself,
                                 after counting fuel and reliability benefits (0 if those already cover the cost).
    """
    prod_saving = base.prod_cost - opt.prod_cost
    relieved = base.overload_mwh - opt.overload_mwh
    unserved_rel = base.unserved_mwh - opt.unserved_mwh
    cost = opt.batt_annual_cost
    sc = opt.scenario
    v_cong = sc.congestion_value if sc else 0.0
    voll = sc.voll if sc else C.VOLL
    rel_benefit = unserved_rel * voll
    gap = cost - prod_saving - rel_benefit
    be = (gap / relieved) if relieved > 1e-6 else (0.0 if gap <= 0 else float("inf"))
    return dict(
        production_saving_M=prod_saving / 1e6,
        battery_cost_M=cost / 1e6,
        congestion_relieved_GWh=relieved / 1e3,
        congestion_value_used=v_cong,
        congestion_benefit_M=relieved * v_cong / 1e6,
        unserved_relieved_GWh=unserved_rel / 1e3,
        voll_used=voll,
        reliability_benefit_M=rel_benefit / 1e6,
        net_benefit_M=(prod_saving + relieved * v_cong + rel_benefit - cost) / 1e6,
        energy_only_net_M=(prod_saving - cost) / 1e6,
        breakeven_congestion_value=max(be, 0.0),
    )


def prune_dominated(specs: list) -> tuple[list, dict]:
    """Drop technologies that another one beats on every count: cost per MW-year no higher, duration no shorter, round-trip
    efficiency no lower (and strictly better in at least one). A site never needs a beaten technology, so removing it changes no
    answer; it only makes the LP smaller. Returns (kept, {dropped name: name that beats it}). Re-evaluated on every call, so
    editing costs in config.py changes what is dropped."""
    def beats(b, a):
        ge = (b.annual_cost_per_mw <= a.annual_cost_per_mw + 1e-9 and b.duration_h >= a.duration_h - 1e-9
              and b.round_trip_eff >= a.round_trip_eff - 1e-9)
        strict = (b.annual_cost_per_mw < a.annual_cost_per_mw - 1e-9 or b.duration_h > a.duration_h + 1e-9
                  or b.round_trip_eff > a.round_trip_eff + 1e-9)
        return ge and strict
    kept, dropped = [], {}
    for a in specs:
        by = next((b.name for b in specs if b is not a and beats(b, a)), None)
        if by is None:
            kept.append(a)
        else:
            dropped[a.name] = by
    return kept, dropped


def resolve_battery(name: str) -> tuple[O.BatterySpec, list | None]:
    """A battery choice by name -> (spec, techs).
    A catalogue name (e.g. "Li-ion LFP 4h") is ONE technology: techs is None.
    An "Optimal: ..." name returns the palette the optimizer may use at EVERY site: it picks the cheapest technology (or mix of
    technologies) per site. Technologies beaten on every count by another in the palette are left out (see prune_dominated).
    `spec` is then a stand-in carrying the palette's name."""
    if name in C.BATTERY_PALETTES:
        techs, _ = prune_dominated([O.BatterySpec.from_type(n) for n in C.BATTERY_PALETTES[name]])
        from dataclasses import replace as _rep
        return _rep(techs[0], name=name, family="Mixed"), techs
    return O.BatterySpec.from_type(name), None


def palette_info(name: str) -> dict | None:
    """What an 'Optimal: ...' choice considers: the technologies kept and those skipped (with what beats them)."""
    if name not in C.BATTERY_PALETTES:
        return None
    kept, dropped = prune_dominated([O.BatterySpec.from_type(n) for n in C.BATTERY_PALETTES[name]])
    return dict(name=name, considered=[t.name for t in kept], skipped=dropped)


def run_study(
    case: dict,
    scen: O.Scenario,
    spec: O.BatterySpec | None = None,
    n_candidates: int = 40,
    total_mw: float = 4000.0,
    site_cap_mw: float = 600.0,
    profiles=None,
    verbose=True,
    forced_nodes: list[int] | None = None,
    techs: list | None = None,
) -> StudyResult:
    spec = spec or O.BatterySpec()
    inp = O.build_inputs(case, scen, profiles)
    if verbose:
        print(
            f"[1/3] baseline operation: T={len(inp.periods)} periods, {inp.net.N} nodes, {len(inp.gens)} generator blocks"
        )
    base = O.solve(inp, spec=spec, verbose=verbose)
    cands = screen_candidates(
        base,
        inp,
        n_candidates,
        min_mw=case.get("screen_min_mw", 25.0),
        per_state_cap=case.get("per_state_cap", 0.30),
    )
    nodes = cands.node.to_numpy()
    if forced_nodes:
        nodes = np.unique(np.r_[nodes, forced_nodes])
    if verbose:
        print(
            f"[2/3] screened {len(nodes)} candidate nodes (top: {', '.join(cands.name.head(3))})"
        )
        print("[3/3] co-optimising battery sizes ...")
    opt = (
        O.solve(
            inp,
            cand=nodes,
            spec=spec,
            p_site_max=site_cap_mw,
            p_total_max=total_mw,
            verbose=verbose,
            initial_active_lines=base.active_line_indices,
            techs=techs,
        )
        if len(nodes) and total_mw != 0
        else base
    )
    sites = describe_sites(opt, inp, spec, cands, techs=techs)
    return StudyResult(
        scen, base, opt, cands, sites, summarize(base, opt, spec), inp, spec, techs
    )


def describe_sites(
    opt: O.Result,
    inp: O.Inputs,
    spec: O.BatterySpec,
    cands: pd.DataFrame | None = None,
    techs: list | None = None,
) -> pd.DataFrame:
    """One row per (site, technology) that was built, largest first. With an 'optimal battery' run a site can appear
    twice if the optimizer mixed two technologies there."""
    rows = []
    nodes = inp.net.nodes
    w = opt.weights
    specs = {t.name: t for t in (techs or [])}
    specs.setdefault(spec.name, spec)
    for u in sorted(opt.units or [], key=lambda u: -u["MW"]):
        sp_ = specs.get(u["tech"]) or O.BatterySpec.from_type(u["tech"])
        nd, mw, c, d = u["node"], u["MW"], u["c"], u["d"]
        rev = float((w * (d - c) * opt.lmp[:, nd]).sum())  # LMP revenue (energy arbitrage) $/yr
        cyc = float((w * d).sum() / max(mw * sp_.duration_h, 1e-9))  # full-equivalent cycles per year
        rows.append(
            dict(
                node=nd,
                bus=int(nodes.bus[nd]),
                name=str(nodes.name[nd]).strip(),
                state=nodes.state[nd],
                kv=nodes.kv[nd],
                tech=sp_.name,
                family=sp_.family,
                duration_h=sp_.duration_h,
                power_MW=mw,
                energy_MWh=mw * sp_.duration_h,
                capex_M=mw * sp_.capex_per_mw / 1e6,
                annual_cost_M=mw * sp_.annual_cost_per_mw / 1e6,
                lmp_revenue_M=rev / 1e6,
                cycles_per_year=cyc,
                avg_lmp_charge=float((w * c * opt.lmp[:, nd]).sum() / max((w * c).sum(), 1e-9)),
                avg_lmp_discharge=float((w * d * opt.lmp[:, nd]).sum() / max((w * d).sum(), 1e-9)),
            )
        )
    df = pd.DataFrame(rows)
    if len(df):
        df["rank"] = np.arange(1, len(df) + 1)
    return df


def technology_mix(sites: pd.DataFrame) -> pd.DataFrame:
    """MW, MWh and share by technology across all sites (what the 'optimal battery' option chose)."""
    if not len(sites):
        return pd.DataFrame(columns=["tech", "family", "duration_h", "sites", "power_MW", "energy_MWh", "share_MW"])
    g = sites.groupby(["tech", "family", "duration_h"], as_index=False).agg(
        sites=("node", "nunique"), power_MW=("power_MW", "sum"), energy_MWh=("energy_MWh", "sum"))
    g["share_MW"] = g.power_MW / g.power_MW.sum()
    return g.sort_values("power_MW", ascending=False).reset_index(drop=True)


def sequential_siting(
    case: dict,
    scen: O.Scenario,
    spec: O.BatterySpec | None = None,
    n_steps: int = 4,
    step_mw: float = 400.0,
    n_candidates: int = 40,
    site_cap_mw: float = 800.0,
    profiles=None,
    verbose=True,
) -> pd.DataFrame:
    """Greedy 'where does the NEXT battery go' loop. Each round the LP may add at most `step_mw`
    on top of everything chosen so far; the new MW placed in that round are logged with the
    resulting drop in system cost. Answers the question in the task directly."""
    spec = spec or O.BatterySpec()
    inp = O.build_inputs(case, scen, profiles)
    base = O.solve(inp, spec=spec, verbose=False)
    cands = screen_candidates(
        base,
        inp,
        n_candidates,
        min_mw=case.get("screen_min_mw", 25.0),
        per_state_cap=case.get("per_state_cap", 0.30),
    )
    nodes = cands.node.to_numpy()
    existing = np.zeros(len(nodes))
    prev_obj = base.objective
    log = []
    for step in range(1, n_steps + 1):
        r = O.solve(
            inp,
            cand=nodes,
            spec=spec,
            p_site_max=site_cap_mw,
            p_total_max=existing.sum() + step_mw,
            p_existing=existing,
            verbose=False,
        )
        new = np.array([r.battery_mw.get(int(n), 0.0) for n in nodes])
        added = new - existing
        for j in np.where(added > 1e-3)[0]:
            nd = int(nodes[j])
            log.append(
                dict(
                    step=step,
                    node=nd,
                    bus=int(inp.net.nodes.bus[nd]),
                    name=inp.net.nodes.name[nd].strip(),
                    state=inp.net.nodes.state[nd],
                    added_MW=float(added[j]),
                    total_MW_at_site=float(new[j]),
                )
            )
        if verbose:
            print(
                f"  step {step}: +{added.sum():.0f} MW, objective {r.objective/1e6:,.1f} M$ (delta {(prev_obj - r.objective)/1e6:+.1f} M$)"
            )
        log.append(
            dict(
                step=step,
                node=-1,
                bus=-1,
                name="(step total)",
                state="",
                added_MW=float(added.sum()),
                total_MW_at_site=float(new.sum()),
                objective_drop_M=(prev_obj - r.objective) / 1e6,
            )
        )
        prev_obj, existing = r.objective, new
    return pd.DataFrame(log)


# ---------------------------------------------------------------------------
# Analysis helpers (used by the app and the CLI)
# ---------------------------------------------------------------------------
def congestion_by_state(res: O.Result, inp: O.Inputs) -> pd.DataFrame:
    """Unresolved overload (GWh/yr) attributed to the state of each overloaded line's 'from' node,
    plus load-weighted average LMP per state."""
    net = inp.net
    over = (np.abs(res.flows) - inp.limits_t()).clip(min=0)  # (T, L) MW
    gwh = (res.weights[:, None] * over).sum(axis=0) / 1e3
    st_line = net.nodes.state.to_numpy()[net.a]
    d = (
        pd.DataFrame({"state": st_line, "overload_GWh": gwh})
        .groupby("state")
        .overload_GWh.sum()
    )
    w = res.weights[:, None] * inp.load
    pay = (w * res.lmp).sum(axis=0)
    mwh = w.sum(axis=0)
    ln = (
        pd.DataFrame({"state": net.nodes.state, "pay": pay, "mwh": mwh})
        .groupby("state")
        .sum()
    )
    ln["avg_lmp"] = ln.pay / ln.mwh
    out = (
        pd.concat([d, ln[["avg_lmp"]]], axis=1)
        .fillna(0)
        .reset_index()
        .rename(columns={"index": "state"})
    )
    return out


def worst_lines(res: O.Result, inp: O.Inputs, n: int = 15) -> pd.DataFrame:
    net, nodes = inp.net, inp.net.nodes
    over = (np.abs(res.flows) - inp.limits_t()).clip(min=0)
    gwh = (res.weights[:, None] * over).sum(axis=0) / 1e3
    idx = np.argsort(-gwh)[:n]
    return pd.DataFrame(
        [
            dict(
                from_name=str(nodes.name[net.a[i]]).strip(),
                to_name=str(nodes.name[net.b[i]]).strip(),
                state=nodes.state[net.a[i]],
                kv=nodes.kv[net.a[i]],
                limit_MW=inp.limit[i],
                peak_flow_MW=np.abs(res.flows[:, i]).max(),
                overload_GWh=gwh[i],
            )
            for i in idx
            if gwh[i] > 0
        ]
    )


def trajectory(
    case: dict,
    years=(2026, 2028, 2030, 2032, 2035),
    base_scen: O.Scenario | None = None,
) -> pd.DataFrame:
    """10-year baseline (no new batteries) trajectory: demand, cost, congestion by year."""
    from dataclasses import replace

    base_scen = base_scen or O.Scenario(step_h=3)
    rows = []
    for y in years:
        sc = replace(base_scen, year=y)
        inp = O.build_inputs(case, sc)
        r = O.solve(inp, verbose=False)
        peak = inp.load.sum(axis=1).max()
        rows.append(
            dict(
                year=y,
                peak_GW=peak / 1e3,
                energy_TWh=r.load_mwh / 1e6,
                production_cost_B=r.prod_cost / 1e9,
                cost_per_MWh=r.prod_cost / r.load_mwh,
                overload_GWh=r.overload_mwh / 1e3,
                unserved_GWh=r.unserved_mwh / 1e3,
            )
        )
    return pd.DataFrame(rows)


def compare_battery_types(
    case: dict, scen: O.Scenario, types=None, **study_kw
) -> tuple[pd.DataFrame, dict]:
    """Run the full study once per battery technology so a customer can see the optimal sites and the
    economics of each. Returns (comparison table, {type: StudyResult})."""
    types = types or (list(C.BATTERY_TYPES) + [C.OPTIMAL_ALL])
    out, rows = {}, []
    for t in types:
        spec_t, techs_t = resolve_battery(t)
        res = run_study(case, scen, spec_t, verbose=False, techs=techs_t, **study_kw)
        out[t] = res
        eco = economics(res.base, res.opt)
        top = res.sites.iloc[0] if len(res.sites) else None
        rows.append(
            dict(
                battery=t,
                built_MW=sum(res.opt.battery_mw.values()),
                sites=len(res.sites),
                energy_MWh=float(res.sites.energy_MWh.sum()) if len(res.sites) else 0.0,
                net_benefit_M=eco["net_benefit_M"],
                energy_only_net_M=eco["energy_only_net_M"],
                breakeven_congestion_value=eco["breakeven_congestion_value"],
                top_site=f"{top['name']} ({top.state})" if top is not None else "-",
                mix="; ".join(f"{r.tech} {r.power_MW:.0f} MW" for r in technology_mix(res.sites).itertuples()) if len(res.sites) else "-",
            )
        )
    return pd.DataFrame(rows), out
