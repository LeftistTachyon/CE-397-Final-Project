# Grid Battery Optimizer for SERC Region

By: Ajay, Jed, Ritvick

Finds where to put the next grid batteries in the SERC footprint, given 10-year demand growth and
weather, by co-optimising dispatch and battery size/location on a reduced version of the PowerWorld
Eastern Interconnect case. Includes a Streamlit app for non-programmers.

## Quick start
```bash
pip install -r requirements.txt
python tests/test_detail_levels.py              # 5 tests of the 230 / 138 / 69 kV levels (no optimisation), ~10 s
python tests/test_batteries.py                 # 7 tests of the battery catalogue and the optimal choice, ~1 min
python tests/test_core.py                      # 18 sanity tests, ~15 s
python run_pipeline.py --year 2035 --step-h 3  # fast run (~1 min); --step-h 1 = hourly (~5 min)
streamlit run app.py                           # interactive app
```
`data/serc_reduced_case.json.gz` ships with the project, so you do not need the 215 MB PowerWorld files to
run anything. To rebuild it (different states, different voltage cut-off):
```bash
python run_pipeline.py --rebuild-case Base_Eastern_Interconnect_515GW.RAW Base_Eastern_Interconnect_515GW-sup.csv
```

## How to run it (step by step)
1. Install Python 3.10+ (3.12 tested). In the project folder: `python -m venv .venv`, activate it, `pip install -r requirements.txt`.
2. `python tests/test_core.py` - all 18 tests should print PASS.
3. One study from the command line: `python run_pipeline.py --year 2035 --battery-type "Li-ion LFP 4h" --step-h 3 --out results`
   - `--step-h 3` (~1 min) fast · `2` (~3 min) · `1` (~5 min, hourly). Needs ~1 GB RAM.
   - `--battery-type all` runs every technology and writes `battery_type_comparison.csv`.
   - `--sequential 4 --step-mw 400` answers "where does the NEXT battery go" one 400 MW step at a time.
4. Results land in `results/`: `battery_sites.csv`, `summary.csv`, `economics.csv`, congestion tables, `overview.png`.
5. The app: `streamlit run app.py`, then open the URL it prints.

## Interconnections to the rest of the Eastern Interconnect
The reduction keeps every tie line that leaves the study region: **181 tie branches at 79 nodes, 86.6 GW of
thermal capacity, to 10 neighbouring areas** (West Virginia, Maryland, Illinois, Texas, Kansas, DC, Ohio,
Oklahoma, Iowa, Nebraska) - see `ties` in the case file. In the optimiser each is a priced import/export
port: a share of the tie capacity (`tie_use_frac`, default 30%) can be used to import at `import_price`
(default $60/MWh) or export at `export_price` ($25/MWh); `max_net_import_mw` optionally caps total net import.
This matters: freezing the ties (`--no-interchange`) leaves 4.4 TWh of 2035 congestion, while allowing
them leaves roughly 1.0-1.6 TWh across a wide range of tie assumptions. Neighbours are assumed to have the
power - NERC rates PJM and MISO high-risk, so test lower `tie_use_frac` values.

## Battery technologies and the "Optimal" choice
`config.BATTERY_TYPES` holds **22 technologies** in 7 families: lithium-ion LFP (1, 2, 4, 6, 8, 10 h), lithium-ion NMC (2, 4 h),
sodium-ion (2, 4, 6 h), vanadium flow (4 to 12 h), iron flow (8, 10, 12 h), zinc flow (4, 6 h) and lead-carbon (4 h). Cost =
`capex_per_kw + capex_per_kwh x hours`, the same structure as NREL's ATB. **The lithium-ion shape follows NREL; every other cost is a
rough placeholder**: replace them with the PNNL Energy Storage Cost and Performance Database (or vendor quotes) before using a
technology comparison for a decision. Multi-day storage (iron-air, hydrogen, pumped hydro) is not offered because the model
optimises independent 24-hour days.

**Optimal choices** (`config.BATTERY_PALETTES`, first group in the website's dropdown): the optimizer may use ANY technology in a
list at EACH candidate site, so it chooses the cheapest way to meet the need at that site, even a mix of technologies. Three lists:
all options, lithium-ion durations, and long duration (6 h and up). The result shows the technology at every site and a summary of the
mix. Options that another option beats on cost, duration and efficiency are dropped first (`siting.prune_dominated`): that is exact, it
only makes the problem smaller (under the current placeholder costs 7 of the 22 are dropped). From the command line:
`python run_pipeline.py --case serc --battery-type optimal` (or any name from `--help`). An optimal run takes about 1.5 to 2 times
as long as a single technology (about 2 minutes for SERC at 3-hour resolution). Because it can only help, an optimal result is never
worse than the best single technology (tested in `tests/test_batteries.py`).

## Network detail: 230 kV, 138 kV, 69 kV
The SERC case can be run at three levels of network detail (website: **Network detail** under the Case list). Every level has the same
200,506 MW of demand, the same generators and the same 181 tie lines; only the number of nodes and lines changes, because buses below
the cutoff are no longer folded into their nearest backbone node.

| Level | Nodes | Lines | Study time (fast 3 h) | Memory | On the website |
|---|---|---|---|---|---|
| 230 kV and up (backbone) | 2,044 | 2,710 | about 1 minute | about 350 MB | runs, any resolution |
| 138 kV and up | 11,664 | 15,003 | about 5 minutes (measured: 298 s) | about 1.2 GB | runs, 3-hour resolution only |
| 69 kV and up (full network) | 26,631 | 36,639 | over an hour (the baseline alone took over 10 minutes and did not finish) | 2 GB or more | **view only**; set `ALLOW_FULL_DETAIL_RUNS=1` to run it |

The **lines down to** filter above the map (345 / 230 / 138 / 69 kV) chooses which lines and substations are drawn, at any level; it only
affects the picture, not the model. A line counts at a voltage when both of its ends are at least that voltage.

Things to know before trusting a finer run:
* **Results change with the level of detail.** Same settings (SERC, 2035, base growth, Li-ion 4 h, built-in demand shapes): the backbone
  places 970 MW at 7 sites for $191M net benefit; 138 kV places 179 MW at 2 sites (both 138 kV substations) for $45M, because its 2035
  line overload is much smaller (173 GWh against 1,029 GWh) once power can use the parallel 138 kV paths.
* **New data-center load goes on the same buses at every level** (`hotspot_load_mw` in the case files). Without this, the 230 kV nodes of the
  finer cases carry almost no load of their own, the placement rule piled up to 3.2 GW on one node, and the 2035 overload at 138 kV came out
  at 9,656 GWh, an artifact.
* **Weather:** the bundled weather has cells only where the backbone has nodes. About 2 to 3% of the finer cases' substations (249 at 138 kV,
  693 at 69 kV) fall in other cells and use the nearest bundled cell (never more than 2 cells away).
* The 138 kV and 69 kV lines come from the synthetic Texas A&M case; we have not checked their ratings against real data.
* Rebuild the finer cases from the PowerWorld export with `python build_detail_cases.py --raw ...RAW --sup ...-sup.csv`.

## Demand data for any DC-OPF
`python export_demand.py --scenario base|low|high --out demand_data` writes plain CSVs (by state-year and by
bus-year, plus the assumptions with evidence tags). Merge on the PowerWorld bus number.

## The website (Memphis-area case, real map)
Install the dependencies in `requirements-web.txt`. Easiest on Mac/Linux:
```bash
cd serc_battery_planner
bash run_web.sh            # makes a private .venv, installs the packages, runs tests, starts the server
# then open http://localhost:8000
```
On Windows, double-click `run_web.bat` (or run it from a Command Prompt in the project folder); it does the same steps.

Manual equivalent:
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-web.txt
python web/server.py --port 8000
```
If you use VS Code, pick the `.venv` interpreter (Command Palette: "Python: Select Interpreter") before pressing Run;
the macOS system Python has none of these packages, which gives `ModuleNotFoundError: No module named 'pandas'`.

A company chooses year, growth scenario, battery technology, power budget, weather (stylised days or real past weather events that vary
across the map, see below), fuel price and the two valuation inputs
(value of relieving an overloaded line, value of lost load); the server runs the same DC-OPF + storage model and the page
draws the grid from the case's substation coordinates over a real basemap (light/dark, OpenStreetMap, or none; needs internet,
see below): lines coloured by loading (before/after), new data-centre loads,
numbered battery sites, plus a ranked table, benefit breakdown and tooltips. ~10-20 s per run at 2-3 hour resolution.
`/api/meta` and `/api/run` are plain JSON, so any front end can reuse them. Before exposing it publicly add authentication,
rate limiting and a job queue (the server runs one solve at a time and caches identical requests).

### EIA-930 hourly demand

For API retrieval, place a local `.env` file beside `requirements-web.txt` in
`serc_battery_planner/`.
Copy `.env.example` and replace the placeholder with the server's EIA Open Data API key:

```dotenv
EIA_API_KEY=your_eia_api_key_here
```

The repository already ignores `.env`. Keep the key on the server. A process-level
`EIA_API_KEY` takes precedence over the local file. Reinstall `requirements-web.txt`
and restart the server. In the website, check **Demand → Hourly demand shape** and
choose **EIA-930 historical demand** and a complete historical year. The website
selects EIA-930 when a key or a pair of local BALANCE files is available. For a direct API call, set
`"demand_source": "eia930", "eia_year": 2025` in the run request.

The server fetches reported hourly balancing-authority demand, converts the
hour-ending UTC labels to interval starts, and averages complete days by season.
At coarser resolutions, each model interval uses the mean across its constituent
hours. It normalizes each authority's shapes to the highest hour across its three
representative days and applies them to modeled organic load. Memphis uses TVA as
a proxy. The SERC case uses the state-to-authority proxies in `eia930.py`.
These geographic proxies drive the shape, while the case sets the load scale,
growth, and large-load assumptions. Historical weather scenarios keep their
temperature adjustments and use the EIA shape for the corresponding season.
The historical EIA year and the forecast study year can differ.

Run results include the source, year, proxy assignments, and complete-day counts
in the `demand` field. If a selected series has fewer than 95% complete days in any
season, the server reports an error so you can choose another year or explicitly
select Built-in shapes. Returning to a cached year normally avoids repeated downloads.

To troubleshoot an EIA error, run this from `serc_battery_planner/` with the
same Python interpreter or virtual environment as the website:

```bash
python eia930.py --ba DUK --year 2025 --full-year
```

Use `--ba TVA` for Memphis and `--ba DUK` to check the Duke Energy Carolinas
series used by the SERC case. The command reports where it loaded the key,
checks one day for that authority, then checks
coverage for the full year. It keeps the key, request URL, and response body
out of the output. If a process environment variable takes precedence and you
intend to use the local file, clear that variable from the server's environment.
For TLS certificate errors, repair the interpreter's trusted certificate store.
If a quarterly request keeps timing out or returns a truncated response, the
server retries that quarter in weekly windows. The optimizer still uses the
chosen time resolution after the hourly observations have been retrieved.

If a weekly request also times out, open the
[EIA Hourly Electric Grid Monitor](https://www.eia.gov/electricity/gridmonitor/),
choose **Download Data → Six-Month Files**, and download both **Balance** CSVs for
the historical year you selected. For 2025, place
`EIA930_BALANCE_2025_Jan_Jun.csv` and `EIA930_BALANCE_2025_Jul_Dec.csv` in
`serc_battery_planner/data/eia930/`. Leave the filenames and contents as downloaded.
When both files exist for the selected year, EIA mode reads their reported hourly
demand from disk without making an EIA API request. The local files enable EIA mode
even without a key or `.env`. Without a key, the website defaults to the latest
year with a local pair. Restart the website after adding or replacing files, and choose
**EIA-930 historical demand** for that year. The results identify whether the
run used local BALANCE files or the API.

To check the local SCEG series before running the site search:

```bash
python eia930.py --ba SCEG --year 2025 --full-year
```

## Basemap
The map sits on standard web-map tiles drawn behind the grid, using the Web-Mercator projection so substations land on their true
positions. "Auto" picks a light or dark style to match your browser theme; "Street (OpenStreetMap)" and "None" are also
available. Tiles are fetched by your browser, so they need an internet connection (ad blockers or a strict network can block
them: pick "None" and the grid still draws). The free CARTO/OSM tile servers are fine for development and class demos with the
attribution shown on the map; a public, company-facing site should use its own provider and key (MapTiler, Stadia, Mapbox ...):
add it to the `SOURCES` table at the top of the map code in `web/index.html`.

## Coordinates for the full SERC map (already included)
`data/serc_reduced_case.json.gz` ships **with real coordinates for all 2,044 backbone nodes**, so the SERC case draws on the map
out of the box (pick it in the Case dropdown).

They were recovered straight from the A&M `Base_Eastern_Interconnect_515GW.pwb` with `extract_pwb_coordinates.py`, no PowerWorld
needed (`data/eastern_bus_coordinates.csv.gz` holds all 78,484 buses). The `.pwb` format is undocumented, so this is reverse
engineering; the tool therefore refuses to write anything unless it passes its own checks, and the result was validated:
- every one of the 78,484 records contains the name of the bus at the same position in the `.m` file,
- all 26,636 buses in the 12 SERC states land inside their state,
- 15 nuclear plants (Browns Ferry, Vogtle, Turkey Point, Catawba, ...) fall within 0.0-0.5 km of their true locations.
It is verified only on this one A&M file version (PowerWorld Simulator v20 export). On any other file it fails with a clear
message; use the PowerWorld export route below instead.

**What the map is, and is not.** The A&M Eastern and Memphis cases are *synthetic* networks built from public data: plant
locations are real, but the transmission lines and substations are generated to be realistic, not the utilities' actual grid.
Say so in anything company-facing; results show where batteries help on this model, not a utility planning study.

### Alternative: exporting coordinates from PowerWorld
1. In PowerWorld, export what the Memphis case has: the **Substation** table (number, name, latitude, longitude) and the
   **Bus** table (bus number, substation number). Any of these works:
   - the same full `.AUX` export you made for Memphis (large for 86k buses),
   - the two CSVs written by `powerworld_export_coordinates.aux` (edit the paths first; untested, see its header), or
   - the GUI: Case Information Displays > Substations (right-click > Save As CSV) and Buses with a Sub Num column.
2. Attach them to the saved case (a `.bak` backup is kept; bad input is rejected instead of overwriting):
```bash
python attach_coordinates.py --case serc --aux Base_Eastern.aux
python attach_coordinates.py --case serc --bus-csv bus_sub.csv --sub-csv substations.csv        # CSV route
python attach_coordinates.py --case serc --bus-csv bus_coords.csv                               # BusNum,Latitude,Longitude
```
3. Restart `bash run_web.sh`, choose the SERC case. Mouse wheel zooms, drag pans, double-click resets.

Buses without a coordinate take the average of their electrical neighbours; the page reports how many were located directly.
Each map node is a 230 kV+ backbone bus that stands for the lower-voltage buses mapped to it. A SERC run takes about 1 minute at
3-hour resolution and about 5 minutes hourly.

## Using your own PowerWorld cases
`grid_adapter.case_from_grid(load_grid("case.zip", matpower=True), "name")` converts anything `powerworld_aux` can read
into the model's case format (coordinates included). `data/memphis_case.json.gz` is the Memphis result (saved with `case_loader.save_case`, a portable gzipped-JSON format). States are assigned from
coordinates with an approximate Mississippi-River line (`approx_state_memphis`), so substations near the river can be on the
wrong side; replace `state_fn` for other regions.

## Growth into your existing profile scripts
`export_demand.py --case memphis` writes a bus-by-year growth table; `grow_profiles.py` applies it to the `.npz` produced by
`grid_hourly_profiles.py` (same keys out as in), with `--extra-load BUS:MW` for your own large loads. See CODE_REVIEW.md.

## Files
| File | Role |
|---|---|
| `case_loader.py` | Parses the RAW file, runs a full-case DC power flow, builds the 2,044-node SERC network (low-voltage buses map to the nearest 230 kV+ node; the rest of the interconnect becomes fixed boundary injections) |
| `demand.py` | 10-year demand scenario by state (organic + data-centre/large load), solar/gas additions, coal retirements |
| `weather.py` | Representative summer / winter / shoulder days; solar, wind and load shapes; heat-wave and polar-vortex stress |
| `weather_data.py` | Real past weather turned into per-plant solar and wind limits, per-line ratings, per-node demand and thermal derates; event weights measured from the temperature record |
| `data/weather_events/` | Bundled real weather (ERA5) for the design days and past events of each case; read at run time, never downloaded |
| `data/historic_events.csv` | The past events and their sources (FERC, NERC, NOAA); four hurricanes that the model cannot represent |
| `tools/build_weather_bundle.py` | Rebuilds `data/weather_events/` |
| `optimizer.py` | Multi-period DC-OPF + storage LP (HiGHS via SciPy), lazy line limits, LMPs from duals |
| `siting.py` | Screen candidate nodes → size batteries → economics; sequential "next battery" mode; congestion reports |
| `run_pipeline.py` | CLI, CSV exports, summary figure |
| `export_demand.py` | 10-year demand CSVs (state-year, bus-year) for use in any model |
| `app.py` | Streamlit app (reduced SERC case) |
| `web/server.py`, `web/index.html` | Website with grid map (Memphis case) |
| `extract_pwb_coordinates.py` | Reads bus latitude/longitude out of a PowerWorld `.pwb` with no PowerWorld (validated on the A&M Eastern file) |
| `attach_coordinates.py`, `powerworld_export_coordinates.aux` | Add coordinates (CSV/AUX from any source) to a saved case so it can be mapped |
| `grid_adapter.py` | Converts any `powerworld_aux` grid into the model's case format |
| `grow_profiles.py` | Applies 10-year growth to your hourly profile `.npz` files |
| `powerworld_aux.py` | Your AUX loader, unchanged (needed by the adapter) |
| `CODE_REVIEW.md` | Review of the CE-397 repo files |
| `powerworld_validate.py` | AC check in PowerWorld via SimAuto (**Windows only, untested**) |
| `RESEARCH_BRIEF.md` | Demand evidence and which numbers are sourced vs assumed |
| `example_outputs/` | A 2035 run (2-hour resolution, 5,000 MW budget) |

## Method in one paragraph
Minimise fuel + O&M cost + battery annuity + (congestion value × unresolved line overload), subject to
nodal balance, generator limits (availability × weather), battery power/energy/efficiency limits and
thermal limits on the lines. Line limits are generated lazily until none are violated. Candidate sites
are screened from the no-battery price signal (daily LMP spread + peak congestion premium, max 30% per
state), then the LP picks sizes. Prices are the duals of the nodal balance constraints.

## Reading the results
- **System cost** (fuel + O&M + battery annuity) is the clean measure. **Consumer LMP cost** includes
  congestion charges and is inflated while lines are overloaded. Neither is a retail rate.
- The **congestion value** ($/MWh) is the main judgement input. The app and CLI report the
  **break-even** value: the batteries pay for themselves only if relieving overload is worth at least that.
  In the shipped example, energy-only value is negative (about -$290M/yr) and the plan is justified by congestion relief.
- Overload that remains is a signal for transmission upgrades; new wires may be cheaper than batteries
  for pure congestion relief. Treat this as a non-wires-alternative study.

## Assumptions you should review (all editable)
Fuel prices, availability, battery costs (`config.py`); state growth, large-load GW, solar/gas additions,
coal retirement, 3%/yr transmission growth (`demand.py`); line-rating allowance of 1.15 (calibrated so the
2026 base case has no overload); congestion value. Many state-level figures are placeholders - see
`RESEARCH_BRIEF.md`.

## Real past weather events (`weather_data.py`, `data/weather_events/`)
The default days are stylised. The alternative is **real weather from past events, stored inside the project**. Nothing is
downloaded when the program runs, so every teammate gets the same answer on any machine, online or not.

On the website set **Weather data** to "Real past weather events" and tick the events to include. On the command line:
```bash
python run_pipeline.py --case serc --step-h 3 --weather events                                   # Elliott + 2012 heat wave
python run_pipeline.py --case serc --step-h 3 --weather events --weather-events all
python run_pipeline.py --case serc --step-h 3 --weather events --weather-events elliott2022,pv2014
```

**Why past events and not live weather.** Batteries are sited for decades, so the question is which conditions the grid
must survive, not what the weather is today. Real past events give conditions that are known to have happened, come
with published reliability reports to check against, and can be weighted by how often they occurred.

**What is bundled** (`data/weather_events/serc.npz`, `serc.json`, `serc_record.csv`). Real weather is bundled for the
Southeast / SERC backbone case only; the Memphis case keeps the stylised days.

| | Southeast / SERC backbone case |
|---|---|
| Weather cells | 165 cells, 1 degree (about 111 km) |
| Design days | hottest, coldest and median 5-day spell of 2023 |
| Past events | 6 (one real day each) |
| Frequency record | daily mean temperature at the load centre (33.35 N, 84.10 W), 2000 to 2025 |

Every substation, plant and line uses the weather of the cell it sits in. All data is the ERA5 reanalysis (ECMWF /
Copernicus Climate Change Service), hourly, sampled on a 1 degree grid, retrieved through the Open-Meteo historical
weather API on 2026-11-29: temperature at 2 m, global horizontal irradiance, wind speed at 100 m.

**The events and their sources** (`data/historic_events.csv`). The day modelled is the coldest (or hottest) day of the
reported window at the case's load centre.

| Event | Reported window | Source |
|---|---|---|
| January 2014 Polar Vortex | 6-8 Jan 2014 | NERC Polar Vortex Review (2014) |
| January 2018 South Central cold weather event | 15-19 Jan 2018 | FERC and NERC staff report (2019) |
| Winter Storm Uri | 8-20 Feb 2021 | FERC, NERC and Regional Entity staff report (2021) |
| Winter Storm Elliott | 21-26 Dec 2022 | FERC, NERC and Regional Entity staff report (2023) |
| Winter Storms Gerri and Heather | 10-17 Jan 2024 | FERC and NERC system performance review (2024) |
| Late June / early July 2012 heat wave | 28 Jun-8 Jul 2012 | NOAA National Weather Service |

Hurricanes Helene, Michael, Irma and Ian are listed in the same file but not offered: their outages came from wind, tree
and flood damage to poles, lines and substations, and this model has no equipment damage in it.

**What the weather constrains in the LP**

| Constraint | From | How |
|---|---|---|
| Solar upper bound, per plant | irradiance, air temperature at its cell | `GHI/1000 x 0.90 x (1 - 0.4%/C x (cell temp - 25))` |
| Wind upper bound, per plant | 100 m wind speed at its cell | cubic ramp 3 to 12 m/s, zero above 25 m/s |
| Line limit, per line and hour | air temperature at both ends | ambient-adjusted rating `sqrt((90 - T) / (90 - 35))`, clipped to 0.80-1.30; the hotter end sets it |
| Demand, per node (event days) | air temperature at its cell | +2.5%/C above 18 C, +2.0%/C below, relative to that cell's design day at the same hour |
| Gas and coal upper bound, per plant (event days) | air temperature at its cell | gas -0.6%/C above 15 C; gas and coal -1.2%/C below -5 C; relative to the design day |

**Design days and event days.** The three design days replace the stylised summer, winter and shoulder days: real sun,
wind and line ratings, with demand and thermal plant left as the stock model calibrates them. Each selected event adds
one more day on top, on which demand and gas / coal capability also respond to the temperature.

**How much an event counts: measured, not assumed.** An event day is weighted by the number of days per year in the
2000-2025 record that were at least that cold (or hot) at the load centre. If several cold events are selected, each
counts only the days not already claimed by a more severe one, so no day is counted twice. The weight is taken out of
the event's season, so the year still adds up to 365 days. `--weather-event-days` (the "Event weight" box) overrides it.

**Severity scenarios (a third weather mode).** Instead of ticking events one by one, the bundled events can be turned
into severity levels: `--weather severity` on the command line, "Severity scenarios from past events" on the website.
The cold days and the hot days of the 2000-2025 record at the load centre are each split into four levels by return
period. A day's return period is the years of record divided by the number of years whose coldest (hottest) day was at
least as severe. Each level is represented by one real bundled day that falls inside it, and that day counts for every
record day in the level, so levels never overlap and the year still adds up to 365 days.

| Level | Return period | Cold: daily mean at load centre | Days in 26 years | Real day used | Heat: daily mean | Days | Real day used |
|---|---|---|---|---|---|---|---|
| 1 Moderate | 1.5 to 3 years | -2.1 to -3.9 C | 38 | 17 Jan 2024 (Gerri / Heather), -3.3 C | 29.2 to 30.0 C | 48 | none bundled |
| 2 Severe | 3 to 10 years | -3.9 to -7.5 C | 12 | 17 Jan 2018 (South Central), -4.5 C | 30.0 to 31.9 C | 16 | none bundled |
| 3 Very severe | 10 to 20 years | -7.5 to -8.4 C | 1 | 24 Dec 2022 (Elliott), -7.5 C | 31.9 to 32.7 C | 3 | none bundled |
| 4 Extreme | 20 years or rarer | -8.4 C or colder | 1 | 7 Jan 2014 (Polar Vortex), -8.4 C | 32.7 C or hotter | 1 | 30 Jun 2012 heat wave, 32.7 C |

The level boundaries are an assumption (`config.WEATHER["severity_levels"]`). Heat levels 1 to 3 have no bundled day
yet, so they are not modelled and their days stay with the summer design day; add three hot days to
`data/historic_events.csv` and rebuild the bundle to fill them. Winter Storm Uri is not used: at this load centre its
coldest day (1.0 C) is an ordinary winter day. `--weather-max-level N` ("Plan for severity up to") stops at level N.
With 26 years of record the top level means "the worst day in the record", not a 50- or 100-year event.

**Seeing that the weather is in the model.** The results page shows a table, "Real weather used in this run, and what it
changed": for every day, solar and wind energy against the built-in profile, peak demand and available gas and coal
capacity against the built-in day, and the line-rating range. The "weather layer" menu above the map colours every cell.
Weather only changes the battery answer when the grid is short of power or congested.

**Limits to state in a write-up.** ERA5 is a reanalysis, not a station record, and it is sampled here every 111 km. Every response slope is a
round placeholder in `config.WEATHER`, not a fitted value; fit the demand slopes to EIA-930 load against temperature
before quoting results. A 26-year record cannot pin down the frequency of a once-in-decades day; treat the weights as
orders of magnitude. One day per event is modelled, not the whole multi-day event, so fuel and storage depletion across
days is not captured. Frequencies are measured at one point, the load centre. Line ratings use air temperature only
and assume the case ratings were set for 35 C ambient. Solar uses horizontal irradiance with no tilt or tracking.

**Rebuilding or extending the bundle.** `tools/build_weather_bundle.py` writes the files. Add a row to
`data/historic_events.csv`, then run it with `--download` (needs internet) or `--from-json` (see the file header). The
older download-at-run-time route (`--weather real`, any location or year) is still in `weather_data.py` for
experiments, but the website no longer uses it. Your own hourly CSV still works with `--weather-csv`.

### Lower-level route (your own capacity factors)
Save a CSV with columns `season, hour (1-24), region, solar_cf, wind_cf, load_shape`, load it with
`weather.load_weather_csv()` and pass the result as `profiles=` to `optimizer.build_inputs`
(`W.build_profiles(custom=...)` merges it over the defaults).

## PowerWorld validation
`run_pipeline.py` writes `battery_sites.csv`, `load_scale_by_state.csv` and `large_loads.csv`. On a Windows
machine with PowerWorld + SimAuto (`pip install esa`):
```bash
python powerworld_validate.py "Eastern Network One-Line.pwb" example_outputs --hour peak
```
It applies the target-year demand, solves AC power flow with and without batteries, and reports voltage and
thermal violations. Field names may need editing for your PowerWorld version.

## Known limitations
DC approximation (no voltages/losses); only 230 kV+ lines are modelled, lower-voltage parallel paths are
approximated by the rating allowance; no unit commitment; hydro is a simple derate; the interchange with
the rest of the Eastern Interconnect is fixed; the case has no coordinates, so large loads go to each
state's largest load-centre nodes and the map is by state; representative days, not 8,760 hours.
