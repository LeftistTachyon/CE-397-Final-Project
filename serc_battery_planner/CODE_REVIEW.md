# Review of the CE-397 repository files

**Scope.** Reviewed from the upload: `powerworld_aux.py`, `grid_hourly_profiles.py`, `hawaii_hourly_profiles.py`,
`main.py`, `.gitignore`, and the data files (`profiles.npz`, `hawaii_week.npz`, `hourly.csv`, `hawaii_grid.json`, the
Memphis and Hawaii zips). **Not in the upload and therefore NOT reviewed:** `dc_opf.py`, `dc_opf_battery.py`,
`battery.json`, `bus_zones.csv`, `week.csv`, `dispatch.npz`, `ACTIVSg500.zip`. Those contain the optimiser itself, so
this is a review of the data pipeline, not of the DC-OPF formulation. The two Milestone PDFs (induction-cooktop gate
driver / control design) are unrelated to this project and were not used.

## What is good
- **`powerworld_aux.py` is the strongest file.** It validates aggressively (duplicate keys, unknown buses, circuit IDs,
  nonfinite numbers, negative ratings), converts transformer impedance/tap bases explicitly, refuses cases it cannot treat
  correctly (3-winding transformers, DC lines, impedance-correction tables) instead of silently mis-modelling them, and
  documents the exact sign conventions its `dc_inputs()` matrices obey. I loaded the Memphis (993 buses) and Hawaii (37 buses)
  cases through it with no changes and fed them to a separate optimiser successfully.
- It already reads **substation latitude/longitude**, which is what makes a real grid map possible.
- `grid_hourly_profiles.py` has careful time handling (interval-start vs hour-ending conversion for EIA data, whole-hour
  checks, duplicate checks) and clear errors; it does not leak the API key in error messages.

## Issues and risks (most important first)
1. **The core model files are missing from what I received** - please upload them if you want the formulation reviewed.
2. **No area/zone data is carried through.** `load_grid` drops the AUX `AreaNumber`/`ZoneNumber` columns, so
   `bus_zones.csv` has to be built by hand. Adding `area`/`zone` to the bus dicts would remove that step and enable
   area-level growth and boundary (tie-line) handling.
3. **Growth and `--scale-zone-peaks` interact badly.** `allocate_demand(..., scale_zone_peaks=True)` forces every
   window's peak to equal the case snapshot load, so any week you build has the same peak whatever the year. Apply
   growth *after* profile building (that is what `grow_profiles.py` does) and do not use peak-scaling for future years.
4. **MATPOWER cost merge assumes identical generator order.** `_add_matpower_costs` checks bus, status and Pmax row by
   row but not the generator ID; two units at one bus with equal Pmax could be swapped undetected. Low probability, silent
   if it happens. Also, only quadratic-or-simpler costs survive; others become NaN and must be handled downstream.
5. **Costs and limits:** `rate_a_mva` can be absent/zero (treated as unlimited by the docstring). Make sure the optimiser
   does the same. In my adapter I treat missing/zero as unconstrained; the Memphis case has none missing.
6. **Pmin from the case is a unit-commitment minimum.** Using it in a plain LP forces ~1.7 GW coal and ~4.7 GW gas to run
   (in a demo week I built for Memphis, `grid_hourly_profiles` reported 42 hours where demand was below the 7.3 GW of total Pmin). Either relax Pmin or model
   commitment; otherwise low-load hours are infeasible or price-distorting.
7. **Hawaii weather proxy is simple:** solar CF = GHI/1000 (no temperature, tilt, inverter clipping); wind = cubic ramp
   3-12 m/s at 100 m, one coordinate for the whole island chain; HECO respondent hard-coded (178). Fine for a class project,
   state it as a proxy.
8. **`hourly.csv`: no line limit binds in any of the 168 hours** (all 168 "optimal", `binding_branch_count` = 0 every
   hour, average cost about $16/MWh). If that is real, the ACTIVSg500 week is uncongested, every node has the same price, and a
   battery-siting objective has no location signal there. If it is not real, line limits may not be enforced in
   `dc_opf.py` (I could not check - the file is missing). Test with a stressed case or a scaled load. `main.py` is a stub.
9. Housekeeping: `.gitignore` is fine; consider committing a `requirements.txt` and a README.

## Interconnections
Your loader keeps whatever is in the case. The Memphis case is a single connected network with **no external
equivalents or tie representation** (one component, no boundary generators), so it behaves as an island. My Eastern-
Interconnect reduction does keep 181 tie branches (86.6 GW) as import/export ports. For Memphis, ports can be added at
chosen 345 kV buses if you know the real tie points.
