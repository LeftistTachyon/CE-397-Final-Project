# SERC battery siting planner

Finds where to put the next grid batteries in the SERC footprint, given 10-year demand growth and
weather, by co-optimising dispatch and battery size/location on a reduced version of the PowerWorld
Eastern Interconnect case. Includes a Streamlit app for non-programmers.

## Quick start
```bash
pip install -r requirements.txt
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

## Battery technologies
`config.BATTERY_TYPES` holds presets (Li-ion LFP 2/4/8 h, sodium-ion 4 h, vanadium flow 8 h). Costs and
efficiencies are placeholders to verify. Multi-day long-duration storage (e.g. iron-air) is not offered
because the model optimises independent 24-hour days.

## Demand data for any DC-OPF
`python export_demand.py --scenario base|low|high --out demand_data` writes plain CSVs (by state-year and by
bus-year, plus the assumptions with evidence tags). Merge on the PowerWorld bus number.

## The website (Memphis-area case, real map)
Needs Python 3.9+ and three packages (numpy, pandas, scipy). Easiest on Mac/Linux:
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

A company chooses year, growth scenario, battery technology, power budget, weather (stylised days or real hourly weather that varies
across the map, see below), fuel price and the two valuation inputs
(value of relieving an overloaded line, value of lost load); the server runs the same DC-OPF + storage model and the page
draws the grid from the case's substation coordinates over a real basemap (light/dark, OpenStreetMap, or none; needs internet,
see below): lines coloured by loading (before/after), new data-centre loads,
numbered battery sites, plus a ranked table, benefit breakdown and tooltips. ~10-20 s per run at 2-3 hour resolution.
`/api/meta` and `/api/run` are plain JSON, so any front end can reuse them. Before exposing it publicly add authentication,
rate limiting and a job queue (the server runs one solve at a time and caches identical requests).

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
| `weather_data.py` | Real hourly weather on a grid across the case (Open-Meteo / ERA5 or your CSV) turned into per-plant solar and wind limits, per-line ratings, per-node demand and thermal derates; event weights measured from the temperature record |
| `data/historic_events.csv` | Past events with sources (Winter Storm Elliott; four hurricanes that the model cannot represent) |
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

## Real hourly weather across the grid (`weather_data.py`)
The default days are stylised. Switch **Weather data** to "Real hourly weather across the map" on the website, or on the
command line:
```bash
python run_pipeline.py --case memphis --step-h 3 --weather real                                   # 0.25-degree grid, design days
python run_pipeline.py --case memphis --step-h 3 --weather real --weather-days date --weather-date 2022-12-23
python run_pipeline.py --case serc    --step-h 3 --weather real --weather-cover 0.5 --weather-days record
python run_pipeline.py --case memphis --step-h 3 --weather-csv my_hourly.csv --weather-days record   # your own data, no internet
```

**Where: weather varies across the map.** Every substation, plant and line takes the weather of the grid cell it sits in.
The cells are 0.25 degrees (about 28 km). That is the grid of the ERA5 reanalysis itself and roughly the size of a county
in the Southeast, so a finer grid, or true county polygons, would only repeat the same numbers. Coarser grids (0.5 and
1 degree) and "one location for the whole case" are also offered.

| Case | 0.25 degree | 0.5 degree | 1 degree |
|---|---|---|---|
| Memphis area | 250 weather points (default) | 79 | 25 |
| SERC backbone | 728 | 394 (default) | 165 |

**What the weather constrains in the LP**

| Constraint | From | How |
|---|---|---|
| Solar upper bound, per plant | irradiance, air temperature at its cell | `GHI/1000 x 0.90 x (1 - 0.4%/C x (cell temp - 25))` |
| Wind upper bound, per plant | 100 m wind speed at its cell | cubic ramp 3 to 12 m/s, zero above 25 m/s |
| Line limit, per line and hour | air temperature at both ends | ambient-adjusted rating `sqrt((90 - T) / (90 - 35))`, clipped to 0.80-1.30; the hotter end sets it |
| Demand, per node (event days) | air temperature at its cell | +2.5%/C above 18 C, +2.0%/C below, relative to that cell's design day at the same hour |
| Gas and coal upper bound, per plant (event days) | air temperature at its cell | gas -0.6%/C above 15 C; gas and coal -1.2%/C below -5 C; relative to the design day |

**Which days are modelled** (`--weather-days`, "Days to model" on the website). One reference point, the load centre of
the case, picks the dates; every cell then uses the same dates, so the pattern across the map is one that really happened.
- `design`: three days from the chosen weather year. Summer = the mean day of the hottest 5-day spell, winter = the coldest
  5-day spell, shoulder = the spring/autumn spell closest to the median. The stock load shapes and seasonal availabilities
  already stand for such days, so demand and thermal plant are left as calibrated; solar, wind and line ratings change.
- `record`: the design days plus the coldest and the hottest day in the record (2000 to last year), as extra days.
- `date`: the design days plus one past day you choose. On the website, "Find the worst days on record here" lists the
  coldest and hottest real days at the case, each with how often it happens.

**How much an event counts: measured, not assumed.** The reference point's daily mean temperature over the record is
scanned, and the event day is weighted by the number of days per year that were at least that cold (or hot). A day
matched only once in 26 years counts as 1/26 of a day a year. The weight is taken out of the event's season, so the year
still adds up to 365 days. `--weather-event-days` (the "Event weight" box) overrides it if you want to test a different
frequency. Change the record length with `record_start_year` in `config.WEATHER`.

**Past events with sources** are in `data/historic_events.csv`. Winter Storm Elliott (23-24 December 2022) is a
generation shortfall in extreme cold, which this model represents, so it is labelled when it appears in the list.
Hurricanes Helene, Michael, Irma and Ian are listed there but not offered as events: their outages came from wind, tree
and flood damage to poles, lines and substations, and this model has no equipment damage in it. Representing them would
need line and substation outages in the affected area, which is a separate feature.

**Data and download.** Hourly temperature, global horizontal irradiance and 100 m wind speed come from the Open-Meteo
historical archive (ERA5 reanalysis; free for non-commercial use, no key, CC BY 4.0; the same service
`hawaii_hourly_profiles.py` uses). Only what is needed is downloaded: one year at the reference point, three 5-day spells
at every cell, one day per event at every cell, and the reference point's record for event modes. The free service
allows 600 calls a minute and 10,000 a day and counts each location separately, so the first run for the Memphis case at
0.25 degrees takes a few minutes; if the service asks the program to slow down it waits a minute and continues.
Everything is cached in `data/weather_cache/`, so later runs are instant and work offline. Your own data works too: a CSV
with columns `time, temp_c, ghi_wm2, wind_ms` (local standard time, hour-beginning, whole days; one location).

**Limits to state in a write-up.** ERA5 is a reanalysis on a 28 km grid, not a station record. Every slope above is a
round placeholder in `config.WEATHER`, not a fitted value; fit the demand slopes to EIA-930 load against temperature
before quoting results. A 26-year record cannot pin down the frequency of a once-in-decades day; treat the measured
weight as an order of magnitude. Line ratings use air temperature only (no wind cooling or solar heating, so this is an
ambient-adjusted rating, not a dynamic one), and they assume the case ratings were set for 35 C ambient. Solar uses
horizontal irradiance with no tilt or tracking. The whole case runs on one clock (the reference point's standard time).
`weather_used.json` (CLI) and the "Weather used in this run" table and the "weather layer" on the map (website) record
exactly which days and numbers went in.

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
