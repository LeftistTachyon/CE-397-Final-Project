"""Streamlit app:  SERC battery siting planner.

    pip install -r requirements.txt
    streamlit run app.py

Users set demand, weather, fuel, battery and congestion assumptions in the sidebar, press RUN, and get:
recommended battery sites + sizes, system / consumer cost before vs after, congestion relief, hourly
battery operation, and downloadable CSVs (including the hand-off files for PowerWorld validation).
"""

from __future__ import annotations

import io
import zipfile
from dataclasses import replace

import numpy as np
import pandas as pd
import streamlit as st

import case_loader as CL
import config as C
import demand as D
import optimizer as O
import siting as S
import weather as W

try:
    import plotly.express as px
    import plotly.graph_objects as go

    HAVE_PLOTLY = True
except ImportError:  # fall back to streamlit native charts
    HAVE_PLOTLY = False

st.set_page_config(page_title="SERC Battery Siting Planner", layout="wide")


@st.cache_resource(show_spinner="Loading reduced SERC network ...")
def get_case():
    return CL.load_case()


@st.cache_data(show_spinner=False)
def demand_traj(_case, growth_mult, large_mult, custom_key):
    return D.scenario_summary(
        _case, growth_mult=growth_mult, large_load_mult=large_mult
    )


case = get_case()
nodes = case["nodes"]

# ------------------------------------------------------------------ sidebar
sb = st.sidebar
sb.title("Inputs")
sb.header("1 · Demand")
year = sb.slider("Study year", 2026, 2035, 2035)
growth_pre = sb.select_slider("Demand growth scenario", ["Low", "Base", "High"], "Base")
gm, lm = {"Low": (0.5, 0.5), "Base": (1.0, 1.0), "High": (1.4, 1.6)}[growth_pre]
sb.caption(
    "Low/High scale organic growth and the data-centre / large-load pipeline "
    "(Low = pipeline half-realised; High = 1.6×)."
)
custom = []
with sb.expander("Add your own large load (data centre / plant)"):
    bus_in = sb.number_input("Bus number (from case)", min_value=0, value=0, step=1)
    gw_in = sb.number_input("Size by 2035 (GW)", 0.0, 10.0, 0.0, 0.1)
    if bus_in and gw_in > 0:
        hit = nodes.index[nodes.bus == bus_in]
        if len(hit):
            custom.append({"node": int(hit[0]), "gw": gw_in})
            sb.success(
                f"Mapped to {nodes.name[hit[0]].strip()} ({nodes.state[hit[0]]})"
            )
        else:
            sb.warning(
                "Bus not in the 230 kV+ SERC backbone - use its nearest high-voltage bus."
            )

sb.header("2 · Weather")
stress = sb.selectbox("Weather scenario", list(W.STRESS))
solar_mult = sb.slider("Solar build-out (× plan)", 0.0, 2.0, 1.0, 0.1)
sb.caption(
    "Default profiles are stylised regional climatology; load real NSRDB/ERA5 profiles via "
    "weather.load_weather_csv (see README)."
)

sb.header("3 · Fuel & fleet")
gas = sb.slider("Natural gas ($/MMBtu)", 2.0, 8.0, 3.5, 0.1)
coal = sb.slider("Coal ($/MMBtu)", 1.5, 4.0, 2.3, 0.1)
coal_ret = sb.slider("Coal retirements (× 30% by 2035)", 0.0, 2.0, 1.0, 0.1)
gas_mult = sb.slider("New gas build (× plan)", 0.0, 2.0, 1.0, 0.1)
tx_g = sb.slider("Transmission build-out (%/yr)", 0.0, 8.0, 3.0, 0.5) / 100

sb.header("4 · Batteries")
opts = list(C.BATTERY_PALETTES) + list(C.BATTERY_TYPES) + ["Custom"]
btype = sb.selectbox("Battery technology", opts, index=opts.index("Li-ion LFP 4h"))
techs = None
if btype in C.BATTERY_PALETTES:
    spec, techs = S.resolve_battery(btype)
    sb.caption(f"The model picks the best of {len(techs)} technologies at each site and may mix them. Placeholder costs.")
elif btype == "Custom":
    dur = sb.select_slider("Duration (hours)", [1, 2, 4, 6, 8, 10], 4)
    cap_kwh = sb.number_input("Energy cost ($/kWh)", 50, 1000, 330, 10)
    cap_kw = sb.number_input("Power cost ($/kW)", 50, 1500, 250, 10)
    rte = sb.slider("Round-trip efficiency", 0.60, 0.95, 0.86, 0.01)
    spec = O.BatterySpec(
        duration_h=float(dur),
        capex_per_kwh=float(cap_kwh),
        capex_per_kw=float(cap_kw),
        round_trip_eff=rte,
        name="Custom",
    )
else:
    spec, techs = S.resolve_battery(btype)
    sb.caption(
        f"{spec.duration_h:.0f} h · ${spec.capex_per_kw:.0f}/kW + ${spec.capex_per_kwh:.0f}/kWh · "
        f"{spec.round_trip_eff:.0%} round-trip · {spec.life_years}-yr life  \n"
        "Placeholder costs - verify against NREL ATB / vendor quotes."
    )
total_mw = sb.number_input("Total new battery power (MW)", 100, 20000, 4000, 100)
site_cap = sb.number_input("Max per site (MW)", 50, 2000, 600, 50)
ncand = sb.slider("Candidate sites screened", 10, 80, 40, 5)

sb.header("5 · Model")
cong_val = sb.slider(
    "Value of relieving congestion ($/MWh)",
    50,
    3000,
    500,
    50,
    help="What an overloaded line costs you if you can't fix it in time "
    "(curtailment / emergency redispatch / delayed projects). Higher = batteries valued more.",
)
sb.subheader("Interconnections to neighbouring systems")
allow_ic = sb.checkbox(
    "Allow imports/exports over the real tie lines",
    True,
    help="Off = old behaviour: flows to the rest of the Eastern Interconnect frozen at base case.",
)
tie_frac = (
    sb.slider("Usable share of tie capacity", 0, 100, 30, 5, disabled=not allow_ic)
    / 100
)
imp_price = sb.slider("Import price ($/MWh)", 20, 200, 60, 5, disabled=not allow_ic)
res_choice = sb.radio(
    "Time resolution", ["Fast (3-hour)", "Balanced (2-hour)", "Detailed (hourly)"], 0
)
step_h = {"Fast (3-hour)": 3, "Balanced (2-hour)": 2, "Detailed (hourly)": 1}[
    res_choice
]
sb.caption(
    "Fast ≈ 1–2 min · Balanced ≈ 3–6 min · Detailed ≈ 10–25 min (laptop, 1 core)."
)
run = sb.button("▶ Run optimisation", type="primary", width="stretch")

# ------------------------------------------------------------------ header
st.title("⚡ SERC battery siting planner")
st.caption(
    "Multi-period DC-OPF with storage co-optimisation on a reduced 2,044-node SERC network derived from "
    "the PowerWorld Eastern Interconnect case. Minimises production cost + battery annuity + the cost of "
    "unresolved congestion."
)

t_dem, t_res, t_sites, t_ops, t_cong, t_dl = st.tabs(
    [
        "📈 Demand outlook",
        "💰 Cost to consumers",
        "📍 Where to build",
        "🔋 Battery operation",
        "🚧 Congestion",
        "⬇ Downloads",
    ]
)

with t_dem:
    traj = demand_traj(case, gm, lm, str(custom))
    piv = traj.pivot(index="year", columns="state", values="peak_mw") / 1e3
    gr = (piv.loc[2035] - piv.loc[2026]).sort_values(ascending=False)
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("Peak demand by state (GW)")
        if HAVE_PLOTLY:
            st.plotly_chart(
                px.area(piv, labels={"value": "GW", "year": ""}), width="stretch"
            )
        else:
            st.area_chart(piv)
    with c2:
        st.subheader("Growth 2026 → 2035 (GW)")
        g = pd.DataFrame({"GW": gr, "%": 100 * gr / piv.loc[2026][gr.index]}).round(1)
        st.dataframe(g, width="stretch")
    st.info(
        "Fastest-growing pockets are where batteries get screened first. Large-load additions are placed at each "
        "state's highest-load 230 kV+ nodes (the case has no coordinates). Sources: NERC 2025 LTRA, Georgia Power 2025 IRP, "
        "Dominion/PJM, Duke - see RESEARCH_BRIEF.md."
    )

if run:
    scen = O.Scenario(
        year=year,
        growth_mult=gm,
        large_load_mult=lm,
        stress=stress,
        solar_mult=solar_mult,
        coal_retire_mult=coal_ret,
        gas_mult=gas_mult,
        tx_growth=tx_g,
        step_h=step_h,
        fuel_price={"Natural Gas": gas, "Coal": coal},
        custom_large_loads=custom,
        congestion_value=float(cong_val),
        allow_interchange=allow_ic,
        tie_use_frac=tie_frac,
        import_price=float(imp_price),
        export_price=float(min(25, imp_price)),
    )
    with st.status("Running optimisation ...", expanded=True) as status:
        st.write("Building scenario inputs (demand, fleet, weather) ...")
        inp = O.build_inputs(case, scen)
        st.write(
            f"Baseline operation: {len(inp.periods)} periods × {inp.net.N:,} nodes ..."
        )
        base = O.solve(inp, spec=spec, verbose=False)
        cands = S.screen_candidates(base, inp, ncand)
        st.write(
            f"Screened {len(cands)} candidate sites. Co-optimising battery sizes ..."
        )
        opt = O.solve(
            inp,
            cand=cands.node.to_numpy(),
            spec=spec,
            p_site_max=float(site_cap),
            p_total_max=float(total_mw),
            verbose=False,
            techs=techs,
        )
        sites = S.describe_sites(opt, inp, spec, cands, techs=techs)
        status.update(label=f"Done - {opt.solve_s:.0f}s solver time", state="complete")
    st.session_state["study"] = S.StudyResult(
        scen, base, opt, cands, sites, S.summarize(base, opt, spec), inp, spec, techs
    )

study = st.session_state.get("study")
if study is None:
    for t in (t_res, t_sites, t_ops, t_cong, t_dl):
        with t:
            st.info("Set your inputs in the sidebar and press **Run optimisation**.")
else:
    sm, sites, inp, opt, base, spec = (
        study.summary,
        study.sites,
        study.inp,
        study.opt,
        study.base,
        study.spec,
    )
    b, o = sm.iloc[0], sm.iloc[1]
    with t_res:
        st.subheader(f"{study.scenario.year} · {study.scenario.stress}")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "System cost ($/MWh)",
            f"{o.system_cost_per_MWh:.2f}",
            f"{o.system_cost_per_MWh - b.system_cost_per_MWh:+.2f} vs none",
            delta_color="inverse",
        )
        k2.metric(
            "Consumer LMP cost ($/MWh)",
            f"{o.consumer_cost_per_MWh:.1f}",
            f"{o.consumer_cost_per_MWh - b.consumer_cost_per_MWh:+.1f}",
            delta_color="inverse",
        )
        k3.metric(
            "Unresolved congestion (GWh/yr)",
            f"{o.unresolved_overload_GWh:,.0f}",
            f"{o.unresolved_overload_GWh - b.unresolved_overload_GWh:+,.0f}",
            delta_color="inverse",
        )
        eco = S.economics(base, opt)
        k4.metric(
            "Net annual benefit ($M)",
            f"{eco['net_benefit_M']:,.0f}",
            help="Fuel savings + (relieved congestion × your congestion value) − battery annuity",
        )
        st.markdown(
            f"**Why these batteries?** Energy-only value (fuel savings − battery cost): **{eco['energy_only_net_M']:+,.0f} $M/yr**. "
            f"Relieving **{eco['congestion_relieved_GWh']:,.0f} GWh** of line overload at your ${eco['congestion_value_used']:,.0f}/MWh adds "
            f"**{eco['congestion_benefit_M']:,.0f} $M/yr**. The plan breaks even if relieved congestion is worth "
            f"**${eco['breakeven_congestion_value']:,.0f}/MWh** or more."
        )
        st.dataframe(sm.set_index("case").T.round(2), width="stretch")
        st.caption(
            "**Consumer LMP cost** = Σ(LMP × load) / MWh. It includes congestion charges, which are inflated while lines are "
            "overloaded (LMPs rise toward the congestion value). **System cost** = fuel+O&M plus the battery annuity - it is "
            "the cleaner measure of the *resource* cost of serving load. Neither includes transmission, distribution or "
            "retail margins, so this is not a retail rate forecast."
        )
    with t_sites:
        if sites.empty:
            st.warning(
                "No batteries are economic under these inputs - try a higher congestion value, lower battery cost or a later year."
            )
        else:
            st.subheader(
                f"{sites.power_MW.sum():,.0f} MW / {sites.energy_MWh.sum():,.0f} MWh across {len(sites)} sites"
            )
            if HAVE_PLOTLY:
                by_state = sites.groupby("state").power_MW.sum().reset_index()
                by_state["lat"] = by_state.state.map(lambda s: C.STATE_CENTROID[s][0])
                by_state["lon"] = by_state.state.map(lambda s: C.STATE_CENTROID[s][1])
                fig = px.scatter_geo(
                    by_state,
                    lat="lat",
                    lon="lon",
                    size="power_MW",
                    hover_name="state",
                    scope="usa",
                    size_max=45,
                    color="power_MW",
                    color_continuous_scale="Blues",
                )
                fig.update_geos(
                    center=dict(lat=33.5, lon=-85),
                    projection_scale=3.2,
                    showsubunits=True,
                )
                fig.update_layout(height=420, margin=dict(l=0, r=0, t=0, b=0))
                st.plotly_chart(fig, width="stretch")
                st.caption(
                    "Map shows state totals only (the case has no substation coordinates)."
                )
            show = sites[
                [
                    "rank",
                    "name",
                    "bus",
                    "state",
                    "tech",
                    "kv",
                    "power_MW",
                    "energy_MWh",
                    "capex_M",
                    "annual_cost_M",
                    "lmp_revenue_M",
                    "cycles_per_year",
                    "avg_lmp_charge",
                    "avg_lmp_discharge",
                ]
            ].round(1)
            st.dataframe(show, width="stretch", hide_index=True)
            st.markdown(
                f"**Next battery:** build at **{sites.iloc[0]['name']}** ({sites.iloc[0].state}, bus {sites.iloc[0].bus}) - "
                f"{sites.iloc[0].power_MW:,.0f} MW / {sites.iloc[0].energy_MWh:,.0f} MWh."
            )
    with t_ops:
        if sites.empty:
            st.info("No batteries to show.")
        else:
            c1, c2 = st.columns(2)
            pick = c1.selectbox(
                "Site", [f"{r['name']} ({r.state})" for _, r in sites.iterrows()]
            )
            season = c2.selectbox("Representative day", list(study.scenario.seasons))
            r = sites.iloc[
                [f"{x['name']} ({x.state})" for _, x in sites.iterrows()].index(pick)
            ]
            bt = opt.batt[int(r.node)]
            idx = [i for i, p in enumerate(inp.periods) if p[0] == season]
            hrs = [inp.periods[i][1] for i in idx]
            df = pd.DataFrame(
                {
                    "hour": hrs,
                    "discharge_MW": bt["d"][idx],
                    "charge_MW": -bt["c"][idx],
                    "LMP_$/MWh": opt.lmp[idx, int(r.node)],
                    "SoC_MWh": bt["s"][idx],
                }
            ).set_index("hour")
            st.bar_chart(df[["discharge_MW", "charge_MW"]])
            st.line_chart(df[["LMP_$/MWh"]])
            st.line_chart(df[["SoC_MWh"]])
    with t_cong:
        cb, ca = S.congestion_by_state(base, inp), S.congestion_by_state(opt, inp)
        m = cb.merge(ca, on="state", suffixes=("_before", "_after")).round(1)
        st.subheader("Unresolved overload & average LMP by state")
        st.dataframe(m, width="stretch", hide_index=True)
        st.subheader("Most overloaded corridors (before batteries)")
        st.dataframe(
            S.worst_lines(base, inp).round(1), width="stretch", hide_index=True
        )
        st.caption(
            "Unresolved overload = flow above the (calibrated) thermal limit that the model could not redispatch away. "
            "It is the signal for transmission upgrades, curtailment or more storage."
        )
    with t_dl:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("battery_sites.csv", sites.to_csv(index=False))
            z.writestr("summary.csv", sm.to_csv(index=False))
            z.writestr("candidate_screening.csv", study.candidates.to_csv(index=False))
            sc = D.build_load_scenario(
                case,
                study.scenario.year,
                study.scenario.growth_mult,
                study.scenario.large_load_mult,
                study.scenario.custom_large_loads,
            )
            basel = pd.Series(case["load_mw"]).groupby(nodes.state.to_numpy()).sum()
            orgs = (
                pd.Series(sc.organic_mw.to_numpy())
                .groupby(nodes.state.to_numpy())
                .sum()
            )
            z.writestr(
                "load_scale_by_state.csv",
                pd.DataFrame(
                    {"state": basel.index, "factor": (orgs / basel).values}
                ).to_csv(index=False),
            )
            ll = pd.DataFrame(
                {"bus": nodes.bus, "MW": sc.large_mw, "state": nodes.state}
            )
            z.writestr("large_loads.csv", ll[ll.MW > 1].to_csv(index=False))
        st.download_button(
            "⬇ Download all results (zip) - includes PowerWorld hand-off files",
            buf.getvalue(),
            "serc_battery_results.zip",
            "application/zip",
            type="primary",
        )
        st.caption(
            "Next step: run powerworld_validate.py on a machine with PowerWorld + SimAuto to AC-validate these sites."
        )
