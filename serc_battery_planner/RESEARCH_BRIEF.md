# SERC 10-year demand outlook - research brief (compiled 24 Nov 2026)

Purpose: justify the demand-growth scenario in `demand.py`. Each item is tagged **[src]** (reported in a
public document I retrieved) or **[assump]** (my judgement - treat as a placeholder to replace).
Several utility figures come from 2024-25 filings and may have been revised since; check the originals
before relying on any single number.

## 1. Headline picture
- **[src] NERC 2025 Long-Term Reliability Assessment (released 29 Jan 2026):** US summer peak demand is
  forecast to grow **224 GW over 10 years (~24% above 2025 peak; +69% vs the prior year's forecast)** and
  winter peak by ~245 GW. New data centres account for most of the increase; growth rates are the highest
  NERC has tracked since 1995. (Utility Dive, Power Magazine, NRECA, APPA summaries.)
- **[src]** 13 of 23 NERC assessment areas face elevated or high resource-adequacy risk in 2026-2030.
  **SERC-Central is in the HIGH-risk group** (with MISO, PJM, ERCOT, WECC-Northwest, WECC-Basin) (Power Magazine).
  A secondary summary of NERC's summer assessment also lists SERC-East at elevated risk.
- **[src] Grid Strategies (2025):** the 5-year nationwide peak-growth forecast rose from 24 GW (2022 filings) to
  166 GW (2025 filings); ~90 GW (≈55%) is data centres, ~30 GW manufacturing.
- **[src]** NERC also reports fossil capacity fell 21 GW in a year while solar/wind/battery on-peak capability rose
  23 GW, and warns winter capability of those resources is much lower - so winter peaks matter for storage sizing.

## 2. Where in SERC (state / utility level)
| Area | Evidence | Tag |
|---|---|---|
| **Georgia** | Georgia Power 2025 IRP: ~8.2 GW load growth by 2030 (+2.2 GW vs its 2023 update), ~7%/yr through winter 2030-31, ~9.4 GW over 10 years to winter 2034-35. Large-load pipeline reported at 22.8 GW (Jun 2024) and later 36.5 GW. NRDC testimony: ~7 GW of the forecast increase is large industrial/data-centre load and is "highly speculative". The Georgia PSC unanimously approved the plan on 15 July. | src |
| **Virginia** | PJM projects Dominion-zone summer peak growth ~5.5%/yr over 10 years; Dominion forecast data-centre demand >2× (3.3 GW 2023 → >7 GW 2030); Aurora estimates Northern Virginia could go ~4 GW → 15 GW by 2030. | src (2024 figures) |
| **Florida (SERC-Florida Peninsula)** | LTRA 2025: peak 48,628 MW (2025/26) → 54,931 MW (2034/35), ~+13%; "Normal Risk" but resource/transmission growth lags large-load demand; eight data centres planned as of Apr 2026 (DOE emergency order citing the LTRA). | src |
| **Carolinas (Duke)** | Duke Energy Carolinas/Progress: load forecast through 2030 was ~8× the growth projected two years earlier, driven by manufacturing and technology; resource plan adds ~9 GW of gas by 2033. | src (2024 figures) |
| TN, AL, MS, LA, AR, MO, KY | No retrieved utility-level forecast. SERC-Central (TVA etc.) is flagged high-risk by NERC, so TN/KY/MO/AR got non-trivial large-load additions. | **assump** |

## 3. How this maps into the model (`demand.py`)
- Per state: organic CAGR (0.6-1.0%/yr) + large-load additions by 2035 (0.5-8 GW), ramped linearly from 2026.
  Total SERC-state peak: **200 GW → ~250 GW (+25%)** by 2035, comparable to NERC's national +24%.
- Large loads are flat 24/7 (data-centre-like) and placed at each state's 10 highest-load 230 kV+ nodes
  (the PowerWorld case has no coordinates, so geography is by electrical load centre, not by actual campus sites).
  Override with your own bus/GW pairs in the app.
- Winter organic growth runs 15% faster than summer (LTRA: winter growth > summer).
- Fleet changes **[assump]**: 30% of coal retires by 2035; ~53 GW utility solar and ~26 GW new gas by 2035 (plus ~34.5 GW of large-load additions),
  anchored on IRPs (e.g. Georgia Power's renewable targets, Duke's gas plan).
- Transmission grows 3%/yr **[assump]**; without this the 2035 network is unrealistically congested.

## 4. Caveats
- Large-load pipelines are widely described as speculative (see NRDC note). Use the Low/High slider.
- The state splits in the table above marked *assump* are placeholders, not forecasts.
- Weather-driven demand is represented by three representative days plus heat-wave / polar-vortex stress
  cases - not a full probabilistic weather model.

## 5. Sources consulted
- NERC 2025 LTRA coverage: utilitydive.com ("NERC 10-year peak demand forecast jumps 24%..."), powermag.com
  ("NERC warns long-term grid reliability risks mounting..."), electric.coop (NRECA), publicpower.org (APPA).
- US DOE emergency order 202-26-26 (quoting the LTRA for SERC-Florida Peninsula).
- Grid Strategies, *National Load Growth Report 2025*.
- S&P Global Market Intelligence: Georgia Power 2025 resource plan; Dominion/Duke data-centre load coverage.
- NRDC post-hearing brief and statement on Georgia Power's 2025 IRP (Georgia PSC docket 56002).
- Canary Media (data-centre load forecasts for Georgia, Virginia, Texas).
