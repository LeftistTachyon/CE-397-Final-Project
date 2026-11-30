"""Central configuration: region definition, scenario assumptions, cost assumptions.

Every number here is an ASSUMPTION the user can change (the Streamlit app exposes the
important ones). Where a number comes from public research it is tagged [src]; where it
is a modelling placeholder it is tagged [assumption]. See RESEARCH_BRIEF.md.
"""

# ---------------------------------------------------------------------------
# Region definition. The PowerWorld case splits areas by STATE, not by NERC region,
# so SERC is approximated from states. Florida is included because NERC folded FRCC
# into SERC ("SERC-Florida Peninsula" in the 2025 LTRA).
# ---------------------------------------------------------------------------
SERC_STATES = [
    "Alabama", "Georgia", "Mississippi", "Tennessee", "North Carolina",
    "South Carolina", "Virginia", "Florida", "Louisiana", "Arkansas",
    "Missouri", "Kentucky",
]

# RAW area names are truncated to 12 characters
AREA_NAME_FIX = {"North Caroli": "North Carolina", "South Caroli": "South Carolina"}

# Approximate NERC assessment sub-region by state (used for weather + reporting)
SUBREGION = {
    "Virginia": "SERC-East", "North Carolina": "SERC-East", "South Carolina": "SERC-East",
    "Tennessee": "SERC-Central", "Kentucky": "SERC-Central", "Missouri": "SERC-Central",
    "Arkansas": "SERC-Central",
    "Alabama": "SERC-Southeast", "Georgia": "SERC-Southeast", "Mississippi": "SERC-Southeast",
    "Louisiana": "SERC-Southeast",
    "Florida": "SERC-Florida",
}

STATE_ABBR = {"Alabama": "AL", "Georgia": "GA", "Mississippi": "MS", "Tennessee": "TN", "North Carolina": "NC",
              "South Carolina": "SC", "Virginia": "VA", "Florida": "FL", "Louisiana": "LA", "Arkansas": "AR",
              "Missouri": "MO", "Kentucky": "KY"}

# Approximate state centroids (lat, lon) - the case has NO coordinates, so maps show
# state-level aggregates only.
STATE_CENTROID = {
    "Alabama": (32.8, -86.8), "Georgia": (32.7, -83.4), "Mississippi": (32.7, -89.7),
    "Tennessee": (35.8, -86.4), "North Carolina": (35.5, -79.4), "South Carolina": (33.9, -80.9),
    "Virginia": (37.5, -78.8), "Florida": (28.6, -82.4), "Louisiana": (31.0, -92.0),
    "Arkansas": (34.9, -92.4), "Missouri": (38.4, -92.5), "Kentucky": (37.5, -85.3),
}

# ---------------------------------------------------------------------------
# Network reduction
# ---------------------------------------------------------------------------
MIN_KV_BACKBONE = 230.0       # buses >= this kV (inside SERC states) form the optimisation network

# ---------------------------------------------------------------------------
# Fuel / operating cost assumptions   [assumption]
# ---------------------------------------------------------------------------
FUEL_PRICE = {   # $/MMBtu
    "Natural Gas": 3.50, "Coal": 2.30, "Residual Fuel Oil (FO5, FO6)": 12.0,
    "Nuclear": 0.75, "Wood or Wood Waste": 3.0, "Other": 8.0, "Unknown": 8.0,
}
DEFAULT_HEAT_RATE = {  # MMBtu/MWh, used when the case value is missing/implausible
    "Natural Gas": 8.5, "Coal": 10.0, "Residual Fuel Oil (FO5, FO6)": 11.0,
    "Nuclear": 10.5, "Wood or Wood Waste": 13.0, "Other": 11.0, "Unknown": 11.0,
}
VOM = {  # $/MWh variable O&M
    "Natural Gas": 2.5, "Coal": 4.0, "Residual Fuel Oil (FO5, FO6)": 5.0,
    "Nuclear": 2.0, "Wood or Wood Waste": 5.0, "Other": 5.0, "Unknown": 5.0,
    "Hydro": 5.0, "Wind": 0.0, "Solar": 0.0,
}
# seasonal-peak availability (forced outage / derate) by fuel   [assumption]
AVAILABILITY = {
    "summer": {"Natural Gas": 0.92, "Coal": 0.88, "Nuclear": 0.95, "Hydro": 0.55,
               "Residual Fuel Oil (FO5, FO6)": 0.85, "Wood or Wood Waste": 0.85,
               "Other": 0.80, "Unknown": 0.80},
    "winter": {"Natural Gas": 0.85, "Coal": 0.82, "Nuclear": 0.97, "Hydro": 0.50,
               "Residual Fuel Oil (FO5, FO6)": 0.80, "Wood or Wood Waste": 0.85,
               "Other": 0.75, "Unknown": 0.75},
    "shoulder": {"Natural Gas": 0.94, "Coal": 0.90, "Nuclear": 0.93, "Hydro": 0.60,
                 "Residual Fuel Oil (FO5, FO6)": 0.88, "Wood or Wood Waste": 0.88,
                 "Other": 0.82, "Unknown": 0.82},
}
NUCLEAR_MUST_RUN = 0.85       # nuclear pmin as a fraction of available output

VOLL = 5000.0                 # $/MWh value of lost load (penalty)

# ---------------------------------------------------------------------------
# Battery assumptions   [assumption - 2026 utility-scale Li-ion ballpark]
# ---------------------------------------------------------------------------
BATTERY = dict(
    capex_per_kwh=330.0,       # $/kWh installed (energy-related)
    capex_per_kw=250.0,        # $/kW installed (power-related: PCS, interconnect)
    fom_per_kw_year=10.0,      # $/kW-yr fixed O&M
    life_years=15,
    discount_rate=0.07,
    round_trip_eff=0.86,
    duration_h=4.0,
    min_soc_frac=0.0,
)


# ---------------------------------------------------------------------------
# Battery technology presets   [assumption - 2026 ballpark, VERIFY against NREL ATB / vendor quotes]
# Same fields as BatterySpec. Multi-day long-duration storage (e.g. iron-air, 100 h) is NOT offered:
# the model uses independent 24-hour representative days, so it cannot value multi-day shifting.
# ---------------------------------------------------------------------------
BATTERY_TYPES = {
    "Li-ion LFP 2h":        dict(duration_h=2.0, capex_per_kw=250.0, capex_per_kwh=350.0, fom_per_kw_year=10.0, life_years=15, discount_rate=0.07, round_trip_eff=0.86),
    "Li-ion LFP 4h":        dict(duration_h=4.0, capex_per_kw=250.0, capex_per_kwh=330.0, fom_per_kw_year=10.0, life_years=15, discount_rate=0.07, round_trip_eff=0.86),
    "Li-ion LFP 8h":        dict(duration_h=8.0, capex_per_kw=250.0, capex_per_kwh=300.0, fom_per_kw_year=12.0, life_years=15, discount_rate=0.07, round_trip_eff=0.85),
    "Sodium-ion 4h":        dict(duration_h=4.0, capex_per_kw=250.0, capex_per_kwh=280.0, fom_per_kw_year=10.0, life_years=12, discount_rate=0.07, round_trip_eff=0.82),
    "Vanadium flow 8h":     dict(duration_h=8.0, capex_per_kw=800.0, capex_per_kwh=250.0, fom_per_kw_year=15.0, life_years=20, discount_rate=0.07, round_trip_eff=0.70),
}


# ---------------------------------------------------------------------------
# Real-weather response (weather_data.py)   [assumption - every number here is a round, editable placeholder]
# Solar, wind and line ratings are computed from the weather directly, at each weather cell. Load and thermal
# plant are expressed relative to the season's design day (see weather_data.py), so these slopes only act on event days.
# ---------------------------------------------------------------------------
WEATHER = dict(
    design_spell_days=5,          # design day = mean day of the hottest / coldest 5-day spell of the weather year
    record_start_year=2000,       # event frequencies are measured on the record from this year to last year
    # severity scenarios: (name, shortest return period in years). A day's return period = years of record divided by
    # the number of years whose coldest (or hottest) day was at least as severe. The last level has no upper limit.
    severity_levels=(("Moderate", 1.5), ("Severe", 3.0), ("Very severe", 10.0), ("Extreme", 20.0)),
    # demand response to air temperature (organic load only; large loads stay flat)
    balance_temp_c=18.0,          # no heating or cooling at this temperature (about 65 F)
    cooling_per_c=0.025,          # +2.5% demand per deg C above the balance temperature
    heating_per_c=0.020,          # +2.0% demand per deg C below it (electric heating is common in the Southeast)
    load_factor_clip=(0.6, 1.6),
    # thermal plant
    gas_iso_temp_c=15.0,          # gas turbines are rated at 15 C
    gas_hot_derate_per_c=0.006,   # -0.6% gas capability per deg C above that
    freeze_start_c=-5.0,          # below this, gas and coal start losing capacity (fuel supply, frozen equipment)
    freeze_outage_per_c=0.012,    # -1.2% per deg C below freeze_start_c
    thermal_floor=0.60,           # never derate below 60%
    # transmission: ambient-adjusted ratings
    conductor_max_c=90.0,         # maximum conductor temperature
    rating_ambient_c=35.0,        # ambient temperature the case's line ratings are assumed to be based on
    line_rating_clip=(0.80, 1.30),
    # solar PV and wind
    pv_system_eff=0.90,           # inverter, soiling, wiring
    pv_temp_coeff_per_c=-0.004,   # output change per deg C of cell temperature above 25 C
    pv_cell_rise_per_wm2=0.03,    # cell temperature rise above air per W/m2
    wind_cut_in_ms=3.0, wind_rated_ms=12.0, wind_cut_out_ms=25.0,
)
