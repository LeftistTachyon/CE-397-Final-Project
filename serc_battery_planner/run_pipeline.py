"""End-to-end CLI:  demand scenario -> weather profiles -> optimisation -> exports + figures.

python run_pipeline.py --year 2035 --total-mw 5000 --step-h 1 --out outputs
python run_pipeline.py --year 2030 --sequential 4 --step-mw 400        # "where does the NEXT battery go"
python run_pipeline.py --rebuild-case path/to/Base_Eastern_Interconnect_515GW.RAW path/to/...-sup.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import case_loader as CL
import config as C
import demand as D
import optimizer as O
import siting as S


def export(res: S.StudyResult, case: dict, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    inp = res.inp
    res.sites.to_csv(out / "battery_sites.csv", index=False)
    res.summary.to_csv(out / "summary.csv", index=False)
    res.candidates.to_csv(out / "candidate_screening.csv", index=False)
    S.congestion_by_state(res.base, inp).to_csv(
        out / "congestion_by_state_before.csv", index=False
    )
    S.congestion_by_state(res.opt, inp).to_csv(
        out / "congestion_by_state_after.csv", index=False
    )
    S.worst_lines(res.base, inp).to_csv(out / "worst_lines_before.csv", index=False)
    S.worst_lines(res.opt, inp).to_csv(out / "worst_lines_after.csv", index=False)
    # PowerWorld hand-off
    sc = D.build_load_scenario(
        case,
        res.scenario.year,
        res.scenario.growth_mult,
        res.scenario.large_load_mult,
        res.scenario.custom_large_loads,
    )
    nodes = case["nodes"]
    base = pd.Series(case["load_mw"]).groupby(nodes.state.to_numpy()).sum()
    org = pd.Series(sc.organic_mw.to_numpy()).groupby(nodes.state.to_numpy()).sum()
    pd.DataFrame({"state": base.index, "factor": (org / base).values}).to_csv(
        out / "load_scale_by_state.csv", index=False
    )
    ll = pd.DataFrame({"bus": nodes.bus, "MW": sc.large_mw, "state": nodes.state})
    ll[ll.MW > 1].to_csv(out / "large_loads.csv", index=False)
    # node-level price signals
    w = inp.weights[:, None]
    avg = (w * res.base.lmp).sum(0) / w.sum()
    pk = res.base.lmp.max(0)
    pd.DataFrame(
        {
            "bus": nodes.bus,
            "name": nodes.name,
            "state": nodes.state,
            "avg_lmp_before": avg,
            "max_lmp_before": pk,
            "avg_lmp_after": (w * res.opt.lmp).sum(0) / w.sum(),
        }
    ).to_csv(out / "lmp_by_node.csv", index=False)


def figures(res: S.StudyResult, case: dict, out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    traj = D.scenario_summary(
        case,
        years=[2026, res.scenario.year],
        growth_mult=res.scenario.growth_mult,
        large_load_mult=res.scenario.large_load_mult,
    )
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
    # (a) demand growth by state
    p = traj.pivot(index="state", columns="year", values="peak_mw") / 1e3
    p["growth"] = p.iloc[:, 1] - p.iloc[:, 0]
    p = p.sort_values("growth")
    ax[0].barh(p.index, p["growth"], color="#d9822b")
    ax[0].set_title(f"Peak-demand growth 2026 → {res.scenario.year} (GW)")
    for i, v in enumerate(p["growth"]):
        ax[0].text(v + 0.05, i, f"{v:.1f}", va="center", fontsize=8)
    # (b) batteries
    s = res.sites.head(15).iloc[::-1]
    if len(s):
        labels = [
            f"{r['name'][:14]} ({C.STATE_ABBR.get(r.state, r.state)})"
            for _, r in s.iterrows()
        ]
        ax[1].barh(labels, s.power_MW, color="#2b7bd9")
    else:  # no battery is economic for these inputs: say so instead of crashing
        ax[1].text(
            0.5,
            0.5,
            "No batteries built\nfor these inputs",
            ha="center",
            va="center",
            transform=ax[1].transAxes,
        )
        ax[1].set_xticks([])
        ax[1].set_yticks([])
    ax[1].set_title(
        "Where the batteries go — top sites (MW, "
        + ("mixed technologies" if res.techs else f"{res.spec.duration_h:.0f} h") + ")"
    )
    # (c) congestion before/after, with the cost story in the annotation
    sm = res.summary
    eco = S.economics(res.base, res.opt)
    ax[2].bar(
        ["No new\nbatteries", "Optimised\nbatteries"],
        sm.unresolved_overload_GWh / 1e3,
        color=["#999", "#2b7bd9"],
        width=0.55,
    )
    ax[2].set_ylabel("Unresolved line overload (TWh/yr)")
    ax[2].set_title("Congestion that batteries relieve")
    D_ = "\\$"  # escape $ so matplotlib does not treat it as math text
    txt = (
        f"Battery cost: {D_}{eco['battery_cost_M']:,.0f}M/yr\nFuel saving: {D_}{eco['production_saving_M']:,.0f}M/yr\n"
        f"Energy-only net: {D_}{eco['energy_only_net_M']:,.0f}M/yr\nBreak-even congestion value:\n"
        f"  {D_}{eco['breakeven_congestion_value']:,.0f}/MWh (used {D_}{eco['congestion_value_used']:,.0f})"
    )
    ax[2].text(
        0.97,
        0.97,
        txt,
        transform=ax[2].transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        bbox=dict(boxstyle="round", fc="white", ec="#bbb"),
    )
    fig.tight_layout()
    fig.savefig(out / "overview.png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--case",
        default="serc",
        choices=["serc", "memphis"],
        help="serc = reduced Eastern-Interconnect SERC case; memphis = Memphis-area case loaded via powerworld_aux",
    )
    ap.add_argument("--year", type=int, default=2035)
    ap.add_argument("--total-mw", type=float, default=5000)
    ap.add_argument("--site-cap-mw", type=float, default=600)
    ap.add_argument("--candidates", type=int, default=40)
    ap.add_argument(
        "--battery-type",
        default="Li-ion LFP 4h",
        choices=list(C.BATTERY_TYPES) + list(C.BATTERY_PALETTES) + ["optimal", "all"],
        help="a technology, an 'Optimal: ...' choice (the model picks the technology at each site), 'optimal' (= all options), or 'all' (run every option)",
    )
    ap.add_argument(
        "--tie-use-frac",
        type=float,
        default=0.3,
        help="share of interconnection capacity usable for imports/exports",
    )
    ap.add_argument("--import-price", type=float, default=60.0)
    ap.add_argument(
        "--no-interchange",
        action="store_true",
        help="old behaviour: fixed boundary flows",
    )
    ap.add_argument(
        "--step-h",
        type=int,
        default=1,
        help="time resolution in hours (1=hourly, 3=fast)",
    )
    ap.add_argument(
        "--stress", default="Normal weather", choices=list(__import__("weather").STRESS)
    )
    ap.add_argument(
        "--weather",
        default="stylised",
        choices=["stylised", "events", "severity", "real"],
        help="events = real past weather events bundled with the project (no download); "
        "severity = those events turned into severity levels by return period (no download); "
        "real = download other days from the weather archive (advanced, needs internet)",
    )
    ap.add_argument(
        "--weather-events",
        default="elliott2022,heat2012",
        help="with --weather events: comma-separated event ids from data/historic_events.csv, or 'all'",
    )
    ap.add_argument(
        "--weather-max-level",
        type=int,
        default=None,
        help="with --weather severity: stop at this severity level (1 = moderate ... 4 = extreme; default: all)",
    )
    ap.add_argument(
        "--weather-cover",
        default="0.25",
        choices=["0.25", "0.5", "1", "single"],
        help="weather grid in degrees (0.25 = about 25 km, county scale) or one location for the whole case",
    )
    ap.add_argument(
        "--weather-lat",
        type=float,
        help="with --weather-cover single: the location (default: the case's load centre)",
    )
    ap.add_argument("--weather-lon", type=float)
    ap.add_argument(
        "--weather-year",
        type=int,
        default=None,
        help="year the design days are taken from (default: last complete year)",
    )
    ap.add_argument(
        "--weather-days",
        default="design",
        choices=["design", "record", "date"],
        help="design = design days only; record = also the coldest and hottest day on record; date = also --weather-date",
    )
    ap.add_argument(
        "--weather-date",
        default=None,
        help="YYYY-MM-DD of a past event, with --weather-days date",
    )
    ap.add_argument(
        "--weather-event-days",
        type=float,
        default=None,
        help="days per year an event day stands for (default: measured from the record)",
    )
    ap.add_argument(
        "--weather-csv",
        default=None,
        help="your own hourly CSV (time,temp_c,ghi_wm2,wind_ms) instead of downloading; one location",
    )
    ap.add_argument(
        "--fixed-line-ratings",
        action="store_true",
        help="do not adjust line ratings for air temperature",
    )
    ap.add_argument("--growth-mult", type=float, default=1.0)
    ap.add_argument("--large-load-mult", type=float, default=1.0)
    ap.add_argument("--congestion-value", type=float, default=500.0)
    ap.add_argument("--tx-growth", type=float, default=None)
    ap.add_argument(
        "--sequential",
        type=int,
        default=0,
        help="run N greedy 'next battery' rounds instead",
    )
    ap.add_argument("--step-mw", type=float, default=400)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--rebuild-case", nargs=2, metavar=("RAW", "SUP_CSV"))
    a = ap.parse_args()

    if a.rebuild_case:
        CL.build_reduced_case(*a.rebuild_case)
    case = (
        CL.load_case()
        if a.case == "serc"
        else CL.load_case(Path(__file__).parent / "data" / f"{a.case}_case.json.gz")
    )
    scen = O.Scenario(
        year=a.year,
        step_h=a.step_h,
        stress=a.stress,
        growth_mult=a.growth_mult,
        large_load_mult=a.large_load_mult,
        congestion_value=a.congestion_value,
        tx_growth=a.tx_growth,
        allow_interchange=not a.no_interchange,
        tie_use_frac=a.tie_use_frac,
        import_price=a.import_price,
        export_price=min(25.0, a.import_price),
    )
    profiles = None
    if a.weather_csv or a.weather != "stylised":
        import json
        import weather_data as WD

        WD.set_progress(lambda m: m and print("  " + m))
        if a.weather == "severity" and not a.weather_csv:
            profiles, wx = WD.bundled_profiles(
                case,
                a.case,
                step_h=a.step_h,
                line_ratings=not a.fixed_line_ratings,
                severity=True,
                max_level=a.weather_max_level,
            )
        elif a.weather == "events" and not a.weather_csv:
            ids = (
                None
                if a.weather_events.strip().lower() == "all"
                else [x.strip() for x in a.weather_events.split(",") if x.strip()]
            )
            profiles, wx = WD.bundled_profiles(
                case,
                a.case,
                events=ids,
                step_h=a.step_h,
                event_days=a.weather_event_days,
                line_ratings=not a.fixed_line_ratings,
            )
        else:
            profiles, wx = WD.profiles_for_case(
                case,
                year=a.weather_year,
                cover=a.weather_cover,
                lat=a.weather_lat,
                lon=a.weather_lon,
                pick=a.weather_days,
                date=a.weather_date,
                step_h=a.step_h,
                event_days=a.weather_event_days,
                line_ratings=not a.fixed_line_ratings,
                csv=a.weather_csv,
            )
        scen.stress, scen.seasons = "Normal weather", tuple(profiles)
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "weather_used.json").write_text(json.dumps(wx, indent=1))
        print(
            f"Real weather at {wx['n_points']} point(s): "
            + "; ".join(
                f"{d['label']} [{d['temp_min_c']:.0f} to {d['temp_max_c']:.0f} C, {d['days_per_year']:g} days/yr]"
                for d in wx["days"].values()
            )
        )
    if a.battery_type == "all":
        Path(a.out).mkdir(parents=True, exist_ok=True)
        tab, _ = S.compare_battery_types(
            case,
            scen,
            n_candidates=a.candidates,
            total_mw=a.total_mw,
            site_cap_mw=a.site_cap_mw,
            profiles=profiles,
        )
        tab.to_csv(Path(a.out) / "battery_type_comparison.csv", index=False)
        print(tab.round(1).to_string(index=False))
        return
    spec, techs = S.resolve_battery(C.OPTIMAL_ALL if a.battery_type == "optimal" else a.battery_type)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.sequential and techs:
        ap.error("--sequential works with a single technology; pick one from the list instead of an Optimal choice")
    if a.sequential:
        log = S.sequential_siting(
            case,
            scen,
            spec,
            n_steps=a.sequential,
            step_mw=a.step_mw,
            n_candidates=a.candidates,
            site_cap_mw=a.site_cap_mw,
            profiles=profiles,
        )
        log.to_csv(out / "sequential_siting.csv", index=False)
        print(log.round(1).to_string(index=False))
        return
    res = S.run_study(
        case,
        scen,
        spec,
        n_candidates=a.candidates,
        total_mw=a.total_mw,
        site_cap_mw=a.site_cap_mw,
        profiles=profiles,
        techs=techs,
    )
    export(res, case, out)
    figures(res, case, out)
    pd.set_option("display.width", 200)
    print("\n" + res.summary.round(2).T.to_string())
    eco = S.economics(res.base, res.opt)
    pd.Series(eco).to_csv(out / "economics.csv", header=["value"])
    print(
        "\nEconomics ($M/yr unless noted): "
        + ", ".join(f"{k}={v:,.1f}" for k, v in eco.items())
    )
    print("\nTop sites:\n" + res.sites.round(1).head(10).to_string(index=False))
    print(f"\nOutputs written to {out.resolve()}")


if __name__ == "__main__":
    main()
