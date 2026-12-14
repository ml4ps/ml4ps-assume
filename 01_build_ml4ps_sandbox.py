#!/usr/bin/env python3
"""
===============================================================================
ML4PS Lab (FUT Minna) — ASSUME 30-Day Sandbox Scenario Builder
===============================================================================
Generates 8 complete, heavily-commented 30-day (720h + 24h Day-Ahead buffer)
electricity market scenarios tailored to the Nigerian Electricity Supply
Industry (NESI) for teaching, student experimentation, and lab research.

SCENARIOS GENERATED (All 30 Days — 2026-09-01 to 2026-10-01):
  --- 11-Bus Regional Nigeria Grid (Fast: ~20-45 sec per run, ideal for class/RL) ---
  1. nigeria_no_re       : Pure Hydro + Thermal Gas baseline (0% Solar/Wind, no BESS)
  2. nigeria_low_re      : ~10% Solar/Wind penetration + small Northern BESS (100 MW)
  3. nigeria_medium_re   : ~28% Solar/Wind penetration + Utility BESS (350 MW) [ETP 2030]
  4. nigeria_high_re     : ~55% Solar/Wind penetration + Large BESS (800 MW) [Duck Curve]
  5. nigeria_gas_crisis  : Dry-season Hydro (-45%) + Gas price spike & supply crunch

  --- Full Case 330 Nigerian 330 kV Transmission Grid (Research-Grade) ---
  6. case330_no_re       : Full 330 kV network, pure 34-plant Hydro + Thermal fleet
  7. case330_medium_re   : Full 330 kV network + Northern Solar/Wind + Kaduna/Kano/Lagos BESS
  8. case330_high_re_n1  : Full 330 kV network + High RE + N-1 Contingency (Triple Point–
                           Shiroro single-circuit outage) -> GUARANTEED LIVE REDISPATCH & LMP!

ALL ASSUME MARKET TYPES INCLUDED IN EVERY SCENARIO'S `config.yaml`:
  - `eom_only`            : Stage 1 Energy-Only Market (Pay-as-Clear uniform pricing)
  - `eom_pay_as_bid`      : Stage 1 Energy-Only Market (Pay-as-Bid discriminatory pricing)
  - `eom_redispatch`      : Two-Stage EOM (Pay-as-Clear) + Physical PyPSA DC-OPF Redispatch
  - `nodal_lmp`           : Single-Stage Nodal Market Clearing (Locational Marginal Pricing)
  - `multi_market_ltm_eom`: 7-Day Bilateral/Forward LTM (Pay-as-Bid) + EOM + Redispatch
  - `full_market_suite`   : ALL MARKETS COMBINED — LTM + EOM + CRM_pos + CRM_neg + Redispatch

ALL ASSUME BIDDING STRATEGY PRESETS INCLUDED IN EVERY SCENARIO:
  - `naive`           : Truthful SRMC bidding (`powerplant_energy_naive` + `demand_energy_naive`)
  - `heuristic_flex`  : Flexible min-power/startup thermal bidding + price-elastic DisCo demand
                        (`powerplant_energy_heuristic_flexable` + `demand_energy_heuristic_elastic`)
  - `rl_learning`     : Multi-Agent Deep RL (`powerplant_energy_learning` + `storage_energy_learning`)
  - `adaptive_markup` : Custom educational scarcity-markup strategy (runs in `02_run_ml4ps_sandbox.py`)

HOW THIS SCRIPT PREVENTS PAST ERRORS AUTOMATICALLY:
  * Generates 744 hourly rows (30 days + 24h Day-Ahead lookahead buffer) so Day 30 clears cleanly.
  * Sets `save_frequency_hours: 744` in config.yaml so the final 24h dispatch buffer NEVER drops.
  * Uses exact WGS 84 (EPSG:4326) longitude/latitude coordinates so Nigeria renders accurately.
  * Uses `s_max_pu = 0.70` (standard N-1 security cap) on Case 330 lines (customizable in 1 line).
  * Automatically parses `data/case330.m` if present, OR falls back seamlessly
    to the embedded NISO 58-bus / 105-line 330 kV topology JSON!

Usage:
  python 01_build_ml4ps_sandbox.py
  python 01_build_ml4ps_sandbox.py --output-dir ./ml4ps_scenarios
===============================================================================
"""

import argparse
import json
import math
import re
from pathlib import Path
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# GLOBAL SIMULATION HORIZON (30 FULL DAYS + 24-HOUR DAY-AHEAD BUFFER)
# ---------------------------------------------------------------------------
START_DATE = "2026-09-01 00:00"
END_DATE = "2026-10-01 00:00"        # 30 full days = 720 hours
SIM_HOURS = 720                      # 30 days * 24 hours
BUFFER_HOURS = 48                    # Extra 48h so Day-Ahead (25h) + Redispatch lookahead never runs out of rows
TOTAL_HOURS = SIM_HOURS + BUFFER_HOURS  # 744 rows total
RNG_SEED = 42                        # Deterministic seed so every lab PC gets identical baselines


# ===========================================================================
# 1. 11-BUS REGIONAL NIGERIA NETWORK (FAST CLASSROOM & RL SANDBOX)
# ===========================================================================
# Each bus represents one of Nigeria's 11 DisCo / major 330 kV load hubs with
# real WGS 84 (longitude, latitude) coordinates.
NIGERIA_11_BUSES = [
    # (bus_name,   v_nom,  lon(x),  lat(y),  disco_name, mean_load_mw)
    ("B01_IKEJA",   330.0,  3.2490,  6.6180, "IKEJA",    635.0),
    ("B02_EKO",     330.0,  3.4180,  6.4530, "EKO",      540.0),
    ("B03_IBADAN",  330.0,  3.8540,  7.3670, "IBADAN",   505.0),
    ("B04_BENIN",   330.0,  5.6220,  6.3350, "BENIN",    345.0),
    ("B05_PH",      330.0,  7.2530,  4.8510, "PH",       305.0),
    ("B06_ENUGU",   330.0,  7.5250,  6.4580, "ENUGU",    320.0),
    ("B07_ABUJA",   330.0,  7.4600,  9.1060, "ABUJA",    640.0),
    ("B08_SHIRORO", 330.0,  6.8340,  9.9740, "SHIRORO",  150.0),  # Hydro + North-Central hub
    ("B09_KADUNA",  330.0,  7.3920, 10.5790, "KADUNA",   275.0),
    ("B10_KANO",    330.0,  8.5040, 11.8940, "KANO",     260.0),
    ("B11_JOS_YOLA",330.0,  9.8440, 10.3150, "JOS_YOLA", 295.0),  # North-East corridor (Jos/Bauchi/Yola)
]

# Simplified 14-corridor 330 kV backbone connecting all 11 regional hubs.
# Thermal limits (`s_nom` in MVA) are intentionally sized so high RE or dry-season
# flows create visible, teachable congestion in Redispatch & Nodal LMP!
NIGERIA_11_LINES = [
    # (line_name,              bus0,           bus1,           s_nom,  r_ohm, x_ohm)
    ("L01_IKEJA_EKO",          "B01_IKEJA",    "B02_EKO",      1200.0, 0.8,   6.5),
    ("L02_IKEJA_IBADAN",       "B01_IKEJA",    "B03_IBADAN",   1000.0, 2.5,  21.0),
    ("L03_IKEJA_BENIN",        "B01_IKEJA",    "B04_BENIN",    1100.0, 6.0,  50.0),
    ("L04_IBADAN_BENIN",       "B03_IBADAN",   "B04_BENIN",     800.0, 4.5,  38.0),
    ("L05_IBADAN_SHIRORO",     "B03_IBADAN",   "B08_SHIRORO",   850.0, 7.5,  62.0),
    ("L06_BENIN_ENUGU",        "B04_BENIN",    "B06_ENUGU",     900.0, 3.8,  32.0),
    ("L07_BENIN_ABUJA",        "B04_BENIN",    "B07_ABUJA",     950.0, 6.2,  52.0),
    ("L08_PH_ENUGU",           "B05_PH",       "B06_ENUGU",     950.0, 3.5,  29.0),
    ("L09_ENUGU_JOS",          "B06_ENUGU",    "B11_JOS_YOLA",  700.0, 7.2,  60.0),
    ("L10_ABUJA_SHIRORO",      "B07_ABUJA",    "B08_SHIRORO",   900.0, 2.8,  23.0),
    ("L11_SHIRORO_KADUNA",     "B08_SHIRORO",  "B09_KADUNA",    750.0, 2.4,  20.0),
    ("L12_KADUNA_KANO",        "B09_KADUNA",   "B10_KANO",      550.0, 4.2,  35.0),
    ("L13_KADUNA_JOS",         "B09_KADUNA",   "B11_JOS_YOLA",  600.0, 4.0,  33.0),
    ("L14_ABUJA_JOS",          "B07_ABUJA",    "B11_JOS_YOLA",  550.0, 4.5,  38.0),
]

# Core Nigerian Conventional Fleet (used on 11-bus scenarios)
# Formula for SRMC in ASSUME:
#   SRMC (NGN/MWh) = (fuel_price + emission_factor * co2_price) / efficiency + additional_cost
# With natural gas = 28,000 NGN/MWh_th, co2 = 500 NGN/t, hydro = 15,000 NGN/MWh:
#   Hydro plants : ~17,900 - 21,000 NGN/MWh
#   CCGT plants  : ~52,200 - 58,500 NGN/MWh
#   Steam / GT   : ~60,000 - 76,500 NGN/MWh
NIGERIA_11_PLANTS = [
    # (name,          node,          tech,                         fuel,         pmax,  pmin, eff,  ef,   add_cost, startup, avail_mean)
    ("kainji_hydro",  "B08_SHIRORO", "hydro",                      "hydro",       760.0,  40.0, 0.92, 0.00, 1600.0,  2000.0, 0.70),
    ("jebba_hydro",   "B03_IBADAN",  "hydro",                      "hydro",       578.0,  80.0, 0.90, 0.00, 1900.0,  2000.0, 0.72),
    ("zungeru_hydro", "B08_SHIRORO", "hydro",                      "hydro",       700.0,  50.0, 0.89, 0.00, 2100.0,  2000.0, 0.65),
    ("shiroro_hydro", "B08_SHIRORO", "hydro",                      "hydro",       600.0,  60.0, 0.86, 0.00, 2500.0,  2000.0, 0.68),
    ("dadinkowa_hyd", "B11_JOS_YOLA","hydro",                      "hydro",        40.0,   5.0, 0.85, 0.00, 2900.0,  1500.0, 0.75),
    ("azura_ccgt",    "B04_BENIN",   "combined cycle gas turbine", "natural gas", 460.0, 120.0, 0.56, 0.20, 2000.0, 12000.0, 0.92),
    ("okpai_ccgt",    "B06_ENUGU",   "combined cycle gas turbine", "natural gas", 480.0, 100.0, 0.55, 0.20, 2300.0, 12000.0, 0.88),
    ("afam_vi_ccgt",  "B05_PH",      "combined cycle gas turbine", "natural gas", 650.0, 150.0, 0.54, 0.20, 2600.0, 12000.0, 0.80),
    ("egbin_steam",   "B01_IKEJA",   "steam turbine",              "natural gas",1320.0, 220.0, 0.53, 0.20, 2800.0, 18000.0, 0.68),
    ("delta_ccgt",    "B04_BENIN",   "combined cycle gas turbine", "natural gas", 890.0, 125.0, 0.52, 0.20, 3100.0, 10000.0, 0.72),
    ("geregu_gt",     "B07_ABUJA",   "gas turbine",                "natural gas", 870.0, 120.0, 0.49, 0.20, 3800.0,  8000.0, 0.70),
    ("odukpani_nipp", "B05_PH",      "gas turbine",                "natural gas", 562.5,  60.0, 0.48, 0.20, 4200.0,  7500.0, 0.68),
    ("ihovbor_nipp",  "B04_BENIN",   "gas turbine",                "natural gas", 500.0,  80.0, 0.47, 0.20, 4300.0,  7500.0, 0.65),
    ("omotosho_nipp", "B03_IBADAN",  "gas turbine",                "natural gas", 784.0, 100.0, 0.46, 0.20, 4600.0,  7500.0, 0.65),
    ("olorunsogo_gt", "B02_EKO",     "gas turbine",                "natural gas",1056.0, 100.0, 0.45, 0.20, 4900.0,  7500.0, 0.60),
    ("alaoji_nipp",   "B06_ENUGU",   "gas turbine",                "natural gas", 450.0,  50.0, 0.45, 0.20, 5100.0,  7000.0, 0.55),
    ("sapele_peaker", "B04_BENIN",   "steam turbine",              "natural gas", 600.0,  50.0, 0.41, 0.20, 6400.0, 14000.0, 0.55),
    ("gbarain_peaker","B05_PH",      "gas turbine",                "natural gas", 225.0,  30.0, 0.40, 0.20, 6800.0,  6000.0, 0.60),
]

# Full 34-plant NISO Case 330 fleet (mapped to exact 330 kV buses)
CASE330_PLANTS = [
    ("kainji",                      "KAINJI_G_S_3", "hydro",                      "hydro",       760.0,  40.0, 0.92, 0.00, 1600.0,  2000.0, 0.68),
    ("jebba",                       "JEBBA_G_S_3",  "hydro",                      "hydro",       621.0,  80.0, 0.90, 0.00, 1900.0,  2000.0, 0.72),
    ("zungeru",                     "ZUNGERU_GS3",  "hydro",                      "hydro",       700.0,  50.0, 0.89, 0.00, 2100.0,  2000.0, 0.65),
    ("shiroro",                     "SHIRORO_3",    "hydro",                      "hydro",       600.0,  60.0, 0.86, 0.00, 2500.0,  2000.0, 0.68),
    ("dadinkowa",                   "GOMBE_3",      "hydro",                      "hydro",        40.0,   5.0, 0.85, 0.00, 2900.0,  1500.0, 0.78),
    ("kashimbilla",                 "YOLA_3",       "hydro",                      "hydro",        40.0,   5.0, 0.84, 0.00, 3200.0,  1500.0, 0.75),
    ("azura",                       "AZURA",        "combined cycle gas turbine", "natural gas", 454.4, 120.0, 0.56, 0.20, 2000.0, 12000.0, 0.92),
    ("okpai",                       "OKPAI_3",      "combined cycle gas turbine", "natural gas", 468.0, 100.0, 0.55, 0.20, 2300.0, 12000.0, 0.86),
    ("afam_vi_shell",               "AFAM_IV_3",    "combined cycle gas turbine", "natural gas", 650.0, 120.0, 0.54, 0.20, 2600.0, 12000.0, 0.78),
    ("egbin",                       "EGBIN_3",      "steam turbine",              "natural gas",1320.0, 220.0, 0.53, 0.20, 2800.0, 18000.0, 0.66),
    ("delta",                       "DELTA_IV_3",   "combined cycle gas turbine", "natural gas", 890.2, 125.0, 0.52, 0.20, 3100.0, 10000.0, 0.70),
    ("paras",                       "IKEJA_W_3",    "gas turbine",                "natural gas", 105.8,  20.0, 0.51, 0.20, 3300.0,  5000.0, 0.82),
    ("geometric_power",             "ALAOJI_3",     "gas turbine",                "natural gas",  34.2,   5.0, 0.51, 0.20, 3500.0,  4000.0, 0.80),
    ("taopex",                      "IKEJA_W_3",    "gas turbine",                "natural gas",  54.4,   4.0, 0.50, 0.20, 3600.0,  4000.0, 0.80),
    ("geregu",                      "GEREGU",       "gas turbine",                "natural gas", 435.0,  90.0, 0.49, 0.20, 3800.0,  8000.0, 0.72),
    ("geregu_nipp",                 "GEREGU",       "gas turbine",                "natural gas", 435.0,  80.0, 0.48, 0.20, 4000.0,  8000.0, 0.70),
    ("odukpani_nipp",               "CALABAR_PS_3", "gas turbine",                "natural gas", 562.5,  60.0, 0.48, 0.20, 4200.0,  7500.0, 0.68),
    ("ihovbor",                     "IHOVBOR_3",    "gas turbine",                "natural gas", 500.0,  80.0, 0.47, 0.20, 4300.0,  7500.0, 0.65),
    ("omotosho",                    "OMOTOSHO3",    "gas turbine",                "natural gas", 304.0,  60.0, 0.47, 0.20, 4500.0,  7500.0, 0.65),
    ("omotosho_nipp",               "OMOTOSHO3",    "gas turbine",                "natural gas", 480.0,  80.0, 0.46, 0.20, 4600.0,  7500.0, 0.65),
    ("olorunsogo",                  "OLORUNSOGO3",  "gas turbine",                "natural gas", 336.8,  50.0, 0.46, 0.20, 4800.0,  7500.0, 0.60),
    ("olorunsogo_nipp",             "OLORUNSOGO3",  "gas turbine",                "natural gas", 720.0,  80.0, 0.45, 0.20, 4900.0,  7500.0, 0.60),
    ("alaoji_nipp",                 "ALAOJI_3",     "gas turbine",                "natural gas", 450.0,  50.0, 0.45, 0.20, 5100.0,  7000.0, 0.55),
    ("ibom_power",                  "IKOT_EKPENE",  "gas turbine",                "natural gas", 191.0,  20.0, 0.44, 0.20, 5200.0,  6000.0, 0.65),
    ("fipl_omoku",                  "OMOKU_3",      "gas turbine",                "natural gas", 138.0,  20.0, 0.44, 0.20, 5400.0,  5000.0, 0.65),
    ("rivers_ipp",                  "AFAM_IV_3",    "gas turbine",                "natural gas", 191.3,  20.0, 0.43, 0.20, 5500.0,  6000.0, 0.62),
    ("trans_amadi",                 "AFAM_IV_3",    "gas turbine",                "natural gas",  92.0,  10.0, 0.43, 0.20, 5700.0,  5000.0, 0.60),
    ("mepp",                        "EGBIN_3",      "gas turbine",                "natural gas",  33.0,   5.0, 0.43, 0.20, 5800.0,  4000.0, 0.70),
    ("transafam_afam_3_fast_power", "AFAM_IV_3",    "gas turbine",                "natural gas", 228.0,  20.0, 0.42, 0.20, 5900.0,  6000.0, 0.70),
    ("transafam_afam_4",            "AFAM_IV_3",    "gas turbine",                "natural gas", 157.6,  30.0, 0.42, 0.20, 6100.0,  6000.0, 0.55),
    ("transafam_afam_5",            "AFAM_IV_3",    "gas turbine",                "natural gas", 280.5,  50.0, 0.41, 0.20, 6200.0,  6000.0, 0.55),
    ("sapele",                      "SAPELE_3",     "steam turbine",              "natural gas", 600.0,  50.0, 0.41, 0.20, 6400.0, 14000.0, 0.45),
    ("sapele_nipp",                 "SAPELE_3",     "gas turbine",                "natural gas", 240.0,  30.0, 0.40, 0.20, 6600.0,  6000.0, 0.55),
    ("gbarain_nipp",                "EGBEMA_3",     "gas turbine",                "natural gas", 225.0,  30.0, 0.40, 0.20, 6800.0,  6000.0, 0.58),
]


# ===========================================================================
# 2. REALISTIC SYNTHETIC 30-DAY NIGERIAN TIME-SERIES GENERATORS
# ===========================================================================
def _ar1_process(hours: int, phi: float, sigma: float, rng: np.random.Generator, clip_bounds=None):
    """
    Generate a mean-zero Ornstein-Uhlenbeck / AR(1) autocorrelated random walk:
        x[t] = phi * x[t-1] + Normal(0, sigma)

    WHY WE USE AR(1) INSTEAD OF `np.sin(...)`:
      - Pure sine waves repeat identically every 14 days and look artificially smooth
        in Grafana.
      - An AR(1) process with high persistence (e.g., phi = 0.94..0.985) produces
        realistic multi-day regimes — hot humid spells, cool rainy afternoons,
        windy Harmattan nights, and gradual fuel-price drift — without fake periodicity.
    """
    x = np.zeros(hours, dtype=float)
    for i in range(1, hours):
        x[i] = phi * x[i - 1] + rng.normal(0.0, sigma)
    if clip_bounds is not None:
        x = np.clip(x, clip_bounds[0], clip_bounds[1])
    return x


def generate_nigerian_profiles(hours: int, seed: int = RNG_SEED):
    """
    Generate realistic, non-repetitive 30-day (768h) operational curves for Nigeria:
      1) National DisCo demand shape:
         - Authentic diurnal shape (04:00 trough, 11:00 work plateau, 20:00 evening peak)
           with daily stochastic jitter in peak amplitude & timing.
         - Realistic day-of-week pattern (Mon-Fri commercial load vs lighter Sat/Sun).
         - Correlated multi-day weather/heatwave AR(1) drift (replaces fake 14-day sine wave).
         - Two short regional rainstorm/feeder-trip demand dips (3-6h, -8% to -13%) so
           students see realistic operational bumps on the Grafana load curve.
      2) Northern Nigeria Solar PV capacity factor:
         - 2-state / AR(1) multi-day cloud regimes (bright dry spells interrupted by
           2-3 day tropical monsoon / Harmattan dust bands) + fast passing-cloud transients
           so midday solar curves are realistically jagged rather than smooth semicircles.
      3) Northern/Sahel Wind capacity factor:
         - Nocturnal/Harmattan diurnal tendency overlaid with multi-day synoptic wind fronts
           and hourly turbulence gusts (calm doldrums vs strong 2-3 day windy spells).
    """
    rng = np.random.default_rng(seed)
    t = np.arange(hours, dtype=float)
    hour_of_day = t % 24
    day_idx = (t // 24).astype(int)
    n_days = int(day_idx.max()) + 1

    # --- 1) NATIONAL LOAD SHAPE (normalized around mean = 1.0) ---
    # Day-of-week multipliers (2026-09-01 is a Tuesday -> dow 1; Sat=5, Sun=6)
    dow = (day_idx + 1) % 7
    dow_mult_table = np.array([1.02, 1.03, 1.02, 1.01, 1.00, 0.95, 0.92])
    dow_mult = dow_mult_table[dow]

    # Daily stochastic variation in morning ramp, evening peak height, and peak hour
    daily_morn_amp = rng.normal(0.085, 0.022, size=n_days)[day_idx]
    daily_eve_amp  = rng.normal(0.185, 0.032, size=n_days)[day_idx]
    daily_eve_hr   = rng.normal(20.0,  0.65,  size=n_days)[day_idx]
    daily_trough   = rng.normal(-0.14, 0.025, size=n_days)[day_idx]

    morning_bump = daily_morn_amp * np.exp(-0.5 * ((hour_of_day - 11.0) / 2.8) ** 2)
    evening_peak = daily_eve_amp  * np.exp(-0.5 * ((hour_of_day - daily_eve_hr) / 2.4) ** 2)
    night_trough = daily_trough   * np.exp(-0.5 * ((hour_of_day - 4.0) / 2.3) ** 2)

    # Multi-day synoptic weather / temperature AR(1) drift (replaces sine wave!)
    synoptic_load_drift = _ar1_process(hours, phi=0.985, sigma=0.013, rng=rng, clip_bounds=(-0.11, 0.12))
    # Fast correlated hourly operational jitter (switching/feeder fluctuations)
    hourly_jitter = _ar1_process(hours, phi=0.65, sigma=0.018, rng=rng, clip_bounds=(-0.06, 0.06))

    base_load_shape = (0.97 + morning_bump + evening_peak + night_trough) * dow_mult
    base_load_shape = base_load_shape * (1.0 + synoptic_load_drift + hourly_jitter)

    # Inject 2 realistic short tropical rainstorm / feeder-trip dips (3-5 hours each)
    # These show up as authentic downward blips without causing grid collapse.
    for dip_day, dip_hr, dip_dur, dip_depth in [(7, 15, 4, 0.11), (21, 16, 5, 0.13)]:
        h0 = dip_day * 24 + dip_hr
        if h0 + dip_dur < hours:
            dip_env = np.sin(np.pi * np.linspace(0.15, 0.85, dip_dur))
            base_load_shape[h0:h0 + dip_dur] *= (1.0 - dip_depth * dip_env)

    # Normalize so mean == 1.00 (preserves exact DisCo mean MW calibration!)
    base_load_shape = np.clip(base_load_shape, 0.65, 1.38)
    base_load_shape = base_load_shape / base_load_shape.mean()

    # --- 2) NORTHERN NIGERIA SOLAR PV (Multi-day cloud regimes + passing clouds) ---
    # Multi-day clearness AR(1) across days so overcast weather lasts 2-3 days realistically
    daily_cloud_ar = _ar1_process(n_days, phi=0.68, sigma=0.12, rng=rng, clip_bounds=(-0.40, 0.14))
    daily_clearness = np.clip(0.84 + daily_cloud_ar, 0.38, 0.98)
    # Inject one distinct 3-day monsoon/Harmattan haze spell around days 12-14
    if n_days > 15:
        daily_clearness[11:14] *= np.array([0.62, 0.50, 0.68])

    clearness_hr = daily_clearness[day_idx]
    # Passing-cloud hourly AR(1) turbulence (makes midday PV curves jagged, not smooth arcs)
    cloud_transients = _ar1_process(hours, phi=0.55, sigma=0.085, rng=rng, clip_bounds=(-0.32, 0.12))
    solar_raw = np.maximum(0.0, np.sin(np.pi * (hour_of_day - 6.0) / 12.0)) ** 1.25
    solar_raw[(hour_of_day < 6) | (hour_of_day > 18)] = 0.0
    solar_cf = np.clip(0.85 * solar_raw * clearness_hr * (1.0 + cloud_transients), 0.0, 0.90)
    solar_cf[(hour_of_day < 6) | (hour_of_day > 18)] = 0.0

    # --- 3) NORTHERN / SAHEL WIND (Synoptic weather fronts + gusty turbulence) ---
    wind_diurnal = 0.27 + 0.09 * np.cos(2 * np.pi * (hour_of_day - 2.0) / 24.0)
    wind_front   = _ar1_process(hours, phi=0.96, sigma=0.055, rng=rng, clip_bounds=(-0.22, 0.42))
    wind_gusts   = _ar1_process(hours, phi=0.45, sigma=0.040, rng=rng, clip_bounds=(-0.12, 0.15))
    wind_cf = np.clip(wind_diurnal + wind_front + wind_gusts, 0.03, 0.88)

    return base_load_shape, solar_cf, wind_cf


def generate_realistic_gas_prices(hours: int, base_gas_ngn: float, rng: np.random.Generator):
    """
    Generate realistic daily-stepped Nigerian natural gas prices (NGN/MWh_th)
    with correlated multi-day market drift + a brief mid-month pipeline tightness bump.

    WHY DAILY STEPS + AR(1) INSTEAD OF `sin()`:
      - In real electricity/gas markets, gas nominations and spot adjustments change
        daily or over multi-day supply spells — NOT on a smooth continuous sine wave.
      - Daily step updates prevent the artificial wavy price floor seen previously.
    """
    n_days = (hours // 24) + 1
    daily_walk = _ar1_process(n_days, phi=0.86, sigma=0.022, rng=rng, clip_bounds=(-0.07, 0.11))

    # Add a realistic 4-day mid-month gas tightness regime (days 15-18: +4% to +7%)
    if n_days > 19:
        daily_walk[14:18] += np.array([0.03, 0.06, 0.07, 0.04])

    day_idx = np.arange(hours) // 24
    # Minor intraday balancing jitter (+-0.5%) on top of daily gas price
    intraday = rng.normal(0.0, 0.004, size=hours)
    gas_series = base_gas_ngn * (1.0 + daily_walk[day_idx] + intraday)
    return np.round(np.clip(gas_series, base_gas_ngn * 0.88, base_gas_ngn * 1.22), 2)


def generate_plant_availability(
    hours: int,
    g_fuel: str,
    avail_mean: float,
    hydro_scale: float,
    gas_avail_scale: float,
    solar_cf: np.ndarray,
    wind_cf: np.ndarray,
    shared_gas_shock: np.ndarray,
    rng: np.random.Generator,
):
    """
    Build realistic hourly availability factor [0..1] for one generating station:
      - Solar / Wind : Shared regional weather profile + site-specific correlated AR(1)
                       cloud/wind jitter (so stations don't fluctuate identically).
      - Hydro        : Slow AR(1) reservoir/inflow drift + 1 discrete planned unit
                       maintenance outage (24-48h, -20% to -35% capacity) — mirroring
                       real NISO Shiroro/Kainji/Jebba unit maintenance logs.
      - Thermal Gas  : Slow ambient-temperature AR(1) derating + 1 to 2 discrete forced
                       turbine trips per month (12-48h, -25% to -45% capacity, e.g. one
                       GT or boiler feed pump tripping off bar) + exposure to the shared
                       mid-month southern gas-pipeline pressure dip.
    """
    if g_fuel == "solar":
        site_clouds = _ar1_process(hours, phi=0.60, sigma=0.06, rng=rng, clip_bounds=(-0.25, 0.15))
        cf = np.clip(solar_cf * (1.0 + site_clouds), 0.0, 0.92)
        return np.round(cf, 4)

    if g_fuel == "wind":
        site_wind = _ar1_process(hours, phi=0.70, sigma=0.08, rng=rng, clip_bounds=(-0.28, 0.25))
        cf = np.clip(wind_cf * (1.0 + site_wind), 0.02, 0.90)
        return np.round(cf, 4)

    if g_fuel == "hydro":
        base_h = np.clip(avail_mean * hydro_scale, 0.18, 0.94)
        # Autocorrelated reservoir inflow / head variation (replaces sine wave!)
        inflow_drift = _ar1_process(hours, phi=0.992, sigma=0.008, rng=rng, clip_bounds=(-0.10, 0.10))
        series = base_h + inflow_drift + rng.normal(0.0, 0.008, size=hours)
        # 50% chance of one 24-48h routine unit maintenance block during the month
        if rng.random() < 0.55 and hours > 120:
            t_start = int(rng.integers(36, hours - 60))
            dur = int(rng.integers(18, 49))
            derate = rng.uniform(0.18, 0.32)   # e.g., 1 of 4-6 hydro units down for maintenance
            series[t_start:t_start + dur] *= (1.0 - derate)
        return np.round(np.clip(series, 0.12, 0.98), 4)

    # Thermal gas / CCGT / steam unit
    base_g = np.clip(avail_mean * gas_avail_scale, 0.28, 0.95)
    # Slow ambient-heat / efficiency drift + small hourly operational jitter
    ambient_drift = _ar1_process(hours, phi=0.97, sigma=0.010, rng=rng, clip_bounds=(-0.07, 0.06))
    series = base_g + ambient_drift + rng.normal(0.0, 0.010, size=hours)

    # Apply shared gas-pipeline pressure shock (affects thermal units simultaneously!)
    series *= shared_gas_shock

    # Inject 1 to 2 discrete forced unit trips (12-54h each, 25-45% capacity loss)
    # Mirrors real NISO logs: GT vibration trip, boiler leak, CB fault, gas constraint.
    n_trips = int(rng.choice([1, 2], p=[0.55, 0.45]))
    for _ in range(n_trips):
        if hours > 96:
            t_start = int(rng.integers(24, hours - 60))
            dur = int(rng.integers(12, 55))
            trip_frac = rng.uniform(0.24, 0.46)
            series[t_start:t_start + dur] *= (1.0 - trip_frac)

    return np.round(np.clip(series, 0.18, 0.98), 4)


# ===========================================================================
# 3. OPTIONAL MATPOWER `case330.m` PARSER (WITH EMBEDDED FALLBACK)
# ===========================================================================
def load_case330_topology(data_dir: Path):
    """
    Loads the Nigerian 330 kV transmission topology:
      - If `data/case330.m` exists (placed there by the lab admin), parses it directly.
      - Otherwise loads `data/case330_embedded_topology.json` (real NISO 58-bus, 105-line
        330 kV network bundled with this sandbox) so every new PC works out of the box!
    """
    embedded_json = data_dir / "case330_embedded_topology.json"
    with open(embedded_json, "r", encoding="utf-8") as f:
        topo = json.load(f)

    m_file = data_dir / "case330.m"
    if not m_file.exists():
        print("  [INFO] Using bundled NISO 58-bus / 105-line Case 330 topology (no case330.m needed).")
        return topo["buses"], topo["lines"]

    # If user copied case330.m into data/, parse its exact 63 buses & 110 branches
    print(f"  [INFO] Found {m_file.name}! Parsing MATPOWER 63-bus / 110-branch Case 330...")
    txt = m_file.read_text(encoding="utf-8", errors="ignore")
    coord_lookup = {b["name"]: (b["x"], b["y"], b["disco"]) for b in topo["buses"]}
    # Add extra 5 buses that appear in case330.m
    coord_lookup.update({
        "JOS_1B":      (8.8950,  9.8550, "JOS"),
        "BAUCHI_3":    (9.8440, 10.3150, "JOS"),
        "MAYO_BELW_3": (12.0580, 9.0540, "YOLA"),
        "JALINGO_3":   (11.3590, 8.8930, "YOLA"),
        "SAPELE_3B":   (5.6520,  5.9330, "HUB"),
    })

    m_bn = re.search(r"mpc\.bus_name\s*=\s*\{(.*?)\}\s*;", txt, flags=re.S)
    m_bus = re.search(r"mpc\.bus\s*=\s*\[(.*?)\]\s*;", txt, flags=re.S)
    m_br = re.search(r"mpc\.branch\s*=\s*\[(.*?)\]\s*;", txt, flags=re.S)
    if not (m_bn and m_bus and m_br):
        print("  [WARN] Could not parse case330.m cleanly; falling back to bundled topology.")
        return topo["buses"], topo["lines"]

    raw_names = [re.search(r"'([^']+)'", ln).group(1).strip() for ln in m_bn.group(1).splitlines() if "'" in ln]
    bus_id_map = {}
    buses_out = []
    bus_rows = [ln.strip() for ln in m_bus.group(1).splitlines() if ln.strip() and not ln.strip().startswith("%")]
    for idx, ln in enumerate(bus_rows):
        cols = ln.split("%")[0].split(";")[0].split()
        b_num = int(float(cols[0]))
        pd_mw = max(0.0, float(cols[2]))
        clean = re.sub(r"[^A-Za-z0-9]+", "_", raw_names[idx]).strip("_")
        bus_id_map[b_num] = clean
        lon, lat, disco = coord_lookup.get(clean, (7.50, 9.05, "ABUJA"))
        buses_out.append({
            "name": clean, "v_nom": 330.0, "x": lon, "y": lat,
            "disco": disco, "base_load_mw": round(pd_mw, 2),
        })

    Z_BASE = (330.0 ** 2) / 100.0
    lines_out = []
    br_rows = [ln.strip() for ln in m_br.group(1).splitlines() if ln.strip() and not ln.strip().startswith("%")]
    for idx, ln in enumerate(br_rows, 1):
        cols = ln.split("%")[0].split(";")[0].split()
        u_id = bus_id_map[int(float(cols[0]))]
        v_id = bus_id_map[int(float(cols[1]))]
        r_pu = max(float(cols[2]), 0.0001)
        x_pu = max(float(cols[3]), 0.0005)
        rateA = float(cols[5]) if float(cols[5]) > 0 else 777.3
        lines_out.append({
            "name": f"L{idx:03d}_{u_id}_{v_id}",
            "bus0": u_id, "bus1": v_id, "v_nom": 330.0,
            "s_nom": round(rateA, 1),
            "r": round(r_pu * Z_BASE, 4),
            "x": round(x_pu * Z_BASE, 4),
        })
    return buses_out, lines_out


# ===========================================================================
# 4. CONFIG.YAML WRITER (CONTAINS ALL ASSUME MARKET MECHANISMS!)
# ===========================================================================
def write_scenario_config_yaml(
    scen_dir: Path,
    scenario_name: str,
    description: str,
    bidding_mode: str,
    include_learning: bool = False,
):
    """
    Writes a heavily commented ASSUME `config.yaml` containing ALL 6 study cases
    (every market type in ASSUME) for a given scenario and bidding preset:
      1. eom_only             -> Single-zone Pay-as-Clear Day-Ahead EOM
      2. eom_pay_as_bid       -> Single-zone Pay-as-Bid EOM (for classroom comparison)
      3. eom_redispatch       -> Two-Stage EOM + PyPSA DC-OPF Physical Redispatch (NESI style)
      4. nodal_lmp            -> Single-Stage Nodal Market Clearing (Locational Marginal Pricing)
      5. multi_market_ltm_eom -> 7-Day Long-Term Bilateral/Forward Market + EOM + Redispatch
      6. full_market_suite    -> LTM + EOM + CRM_pos + CRM_neg (Balancing) + Redispatch

    NOTE ON ASSUME v0.6 COMPATIBILITY & PREVENTING PAST BUGS:
      - `simulation_id` is defined right inside each study_case (ASSUME's `load_scenario_folder`
        reads it from config.yaml rather than as a Python kwarg).
      - `redispatch` and `nodal_clearing` explicitly set `additional_fields` and `param_dict`
        (`network_path: "."`, `solver_name: "highs"`, `backup_marginal_cost: 250000`).
      - Market timing is cleanly staggered so EOM opens at 00:00 (clears 01:00 for 02:00 delivery)
        and `redispatch` opens at 01:00 (clears 02:00 for 02:00 delivery), passing ASSUME v0.6
        strict timing validation with zero errors.
      - `save_frequency_hours: 744` ensures the entire 30-day run flushes completely to
        TimescaleDB with ZERO dropped hours at the end of the month!
    """
    # Clean Grafana simulation prefix: e.g. `nigeria_no_re_naive`
    sim_prefix = scenario_name
    redispatch_start = (pd.Timestamp(START_DATE) + pd.Timedelta(hours=24)).strftime("%Y-%m-%d %H:%M")

    learning_block = ""
    if include_learning:
        learning_block = """
  # Deep Reinforcement Learning hyperparameters (Official ASSUME MATD3 LearningConfig)
  # Note: training_episodes MUST be >= episodes_collecting_initial_experience + validation_episodes_interval
  learning_config:
    learning_mode: true
    continue_learning: false
    algorithm: "matd3"
    max_bid_price: 180000
    training_episodes: 5                      # Increase to 20-50 for thesis-level RL convergence
    episodes_collecting_initial_experience: 2
    validation_episodes_interval: 2
    train_freq: "24h"
    gradient_steps: 4
    batch_size: 64
    gamma: 0.99
    learning_rate: 0.001
    device: "cpu"
"""

    yaml_text = f"""# =============================================================================
# ML4PS Lab (FUT Minna) — ASSUME Scenario Configuration
# Scenario     : {scenario_name}
# Bidding Mode : {bidding_mode}
# Description  : {description}
# Horizon      : 30 Full Days ({START_DATE} -> {END_DATE})
# =============================================================================
# HOW TO USE THIS FILE:
#   Each top-level key below is a `study_case` you can pass to `02_run_ml4ps_sandbox.py -m <case>`:
#     - eom_only             : Uniform Pay-as-Clear Energy-Only Market (baseline)
#     - eom_pay_as_bid       : Discriminatory Pay-as-Bid Energy-Only Market
#     - eom_redispatch       : Two-Stage EOM + Physical DC-OPF Redispatch (HiGHS + PyPSA)
#     - nodal_lmp            : Nodal Clearing / Locational Marginal Pricing (LMP) per bus
#     - multi_market_ltm_eom : 7-Day Long-Term Forward Market (LTM) + EOM + Redispatch
#     - full_market_suite    : ALL MARKETS — LTM + EOM + CRM_pos + CRM_neg + Redispatch
# =============================================================================

# -----------------------------------------------------------------------------
# STUDY CASE 1: EOM ONLY (Pay-as-Clear Uniform National Wholesale Market)
# -----------------------------------------------------------------------------
eom_only:
  simulation_id: "{sim_prefix}_eom_only"
  start_date: "{START_DATE}"
  end_date: "{END_DATE}"
  time_step: "1h"
  save_frequency_hours: 744       # Flush ALL 30 days cleanly (prevents missing final day!)
  seed: {RNG_SEED}
  currency: "NGN"
  unit_operator_type: "direct"{learning_block}
  markets_config:
    EOM:
      operator: "EOM_operator"
      product_type: "energy"
      start_date: "{START_DATE}"
      products:
        - duration: "1h"
          count: 1
          first_delivery: "1h"
      opening_frequency: "1h"
      opening_duration: "1h"
      market_mechanism: "pay_as_clear"
      maximum_bid_price: 180000   # Value of Lost Load (VoLL) cap in NGN/MWh

# -----------------------------------------------------------------------------
# STUDY CASE 2: EOM PAY-AS-BID (Discriminatory Pricing Comparison)
# -----------------------------------------------------------------------------
eom_pay_as_bid:
  simulation_id: "{sim_prefix}_eom_pay_as_bid"
  start_date: "{START_DATE}"
  end_date: "{END_DATE}"
  time_step: "1h"
  save_frequency_hours: 744
  seed: {RNG_SEED}
  currency: "NGN"
  unit_operator_type: "direct"{learning_block}
  markets_config:
    EOM:
      operator: "EOM_operator"
      product_type: "energy"
      start_date: "{START_DATE}"
      products:
        - duration: "1h"
          count: 1
          first_delivery: "1h"
      opening_frequency: "1h"
      opening_duration: "1h"
      market_mechanism: "pay_as_bid"
      maximum_bid_price: 180000

# -----------------------------------------------------------------------------
# STUDY CASE 3: TWO-STAGE EOM + PHYSICAL REDISPATCH (Current NESI Architecture)
# Stage 1 (EOM) clears commercially at 01:00 for 02:00 delivery;
# Stage 2 (redispatch) opens at 01:00, checks all lines in PyPSA DC-OPF (HiGHS),
# and clears at 02:00 right before physical delivery.
# -----------------------------------------------------------------------------
eom_redispatch:
  simulation_id: "{sim_prefix}_eom_redispatch"
  start_date: "{START_DATE}"
  end_date: "{END_DATE}"
  time_step: "1h"
  save_frequency_hours: 744
  seed: {RNG_SEED}
  currency: "NGN"
  unit_operator_type: "direct"{learning_block}
  markets_config:
    EOM:
      operator: "EOM_operator"
      product_type: "energy"
      start_date: "{START_DATE}"
      products:
        - duration: "1h"
          count: 1
          first_delivery: "25h"
      opening_frequency: "1h"
      opening_duration: "1h"
      market_mechanism: "pay_as_clear"
      maximum_bid_price: 180000
    redispatch:
      operator: "NISO_redispatch_operator"
      product_type: "energy"
      start_date: "{redispatch_start}"
      products:
        - duration: "1h"
          count: 24               # Solve all 24h in ONE daily PyPSA/HiGHS pass (~20x faster!)
          first_delivery: "1h"
      opening_frequency: "24h"
      opening_duration: "1h"
      market_mechanism: "redispatch"
      additional_fields:
        - "node"
        - "min_power"
        - "max_power"
      param_dict:
        network_path: "."
        solver_name: "highs"
        backup_marginal_cost: 250000
      maximum_bid_price: 250000

# -----------------------------------------------------------------------------
# STUDY CASE 4: NODAL CLEARING / LOCATIONAL MARGINAL PRICING (LMP)
# Single-stage physics-constrained OPF: every bus gets its own nodal price
# reflecting local congestion (great contrast against uniform EOM + Redispatch!).
# -----------------------------------------------------------------------------
nodal_lmp:
  simulation_id: "{sim_prefix}_nodal_lmp"
  start_date: "{START_DATE}"
  end_date: "{END_DATE}"
  time_step: "1h"
  save_frequency_hours: 744
  seed: {RNG_SEED}
  currency: "NGN"
  unit_operator_type: "direct"{learning_block}
  markets_config:
    EOM:
      operator: "NISO_nodal_operator"
      product_type: "energy"
      start_date: "{START_DATE}"
      products:
        - duration: "1h"
          count: 1
          first_delivery: "1h"
      opening_frequency: "1h"
      opening_duration: "1h"
      market_mechanism: "nodal_clearing"
      additional_fields:
        - "node"
        - "min_power"
        - "max_power"
      param_dict:
        network_path: "."
        solver_name: "highs"
        backup_marginal_cost: 250000
      maximum_bid_price: 250000

# -----------------------------------------------------------------------------
# STUDY CASE 5: MULTI-MARKET — LONG-TERM (7-DAY LTM) + DAY-AHEAD EOM + REDISPATCH
# Mirrors NESI bilateral/vesting forward contracting before residual spot clearing!
# -----------------------------------------------------------------------------
multi_market_ltm_eom:
  simulation_id: "{sim_prefix}_multi_market_ltm_eom"
  start_date: "{START_DATE}"
  end_date: "{END_DATE}"
  time_step: "1h"
  save_frequency_hours: 744
  seed: {RNG_SEED}
  currency: "NGN"
  unit_operator_type: "direct"{learning_block}
  markets_config:
    LTM:
      operator: "Bilateral_LTM_operator"
      product_type: "energy"
      start_date: "{START_DATE}"
      products:
        - duration: "168h"        # 7-day weekly bilateral/forward block
          count: 1
          first_delivery: "25h"
      opening_frequency: "168h"
      opening_duration: "1h"
      market_mechanism: "pay_as_bid"
      maximum_bid_price: 180000
    EOM:
      operator: "EOM_operator"
      product_type: "energy"
      start_date: "{START_DATE}"
      products:
        - duration: "1h"
          count: 1
          first_delivery: "25h"
      opening_frequency: "1h"
      opening_duration: "1h"
      market_mechanism: "pay_as_clear"
      maximum_bid_price: 180000
    redispatch:
      operator: "NISO_redispatch_operator"
      product_type: "energy"
      start_date: "{redispatch_start}"
      products:
        - duration: "1h"
          count: 24               # Solve all 24h in ONE daily PyPSA/HiGHS pass (~20x faster!)
          first_delivery: "1h"
      opening_frequency: "24h"
      opening_duration: "1h"
      market_mechanism: "redispatch"
      additional_fields:
        - "node"
        - "min_power"
        - "max_power"
      param_dict:
        network_path: "."
        solver_name: "highs"
        backup_marginal_cost: 250000
      maximum_bid_price: 250000

# -----------------------------------------------------------------------------
# STUDY CASE 6: FULL MARKET SUITE (ALL ASSUME MARKETS TOGETHER!)
# Combines:
#   1) LTM       : 7-Day Forward / Bilateral Market (Pay-as-Bid)
#   2) CRM_pos   : Positive Control Reserve / Upward Spinning Reserve (Pay-as-Bid)
#   3) CRM_neg   : Negative Control Reserve / Downward Reserve (Pay-as-Bid)
#   4) EOM       : Energy-Only Spot Market (Pay-as-Clear)
#   5) redispatch: Physical Transmission Congestion Management (PyPSA DC-OPF)
# -----------------------------------------------------------------------------
full_market_suite:
  simulation_id: "{sim_prefix}_full_market_suite"
  start_date: "{START_DATE}"
  end_date: "{END_DATE}"
  time_step: "1h"
  save_frequency_hours: 744
  seed: {RNG_SEED}
  currency: "NGN"
  unit_operator_type: "direct"{learning_block}
  markets_config:
    LTM:
      operator: "Bilateral_LTM_operator"
      product_type: "energy"
      start_date: "{START_DATE}"
      products:
        - duration: "168h"
          count: 1
          first_delivery: "25h"
      opening_frequency: "168h"
      opening_duration: "1h"
      market_mechanism: "pay_as_bid"
      maximum_bid_price: 180000
    CRM_pos:
      operator: "NISO_CRM_pos_operator"
      product_type: "capacity_pos"
      start_date: "{START_DATE}"
      products:
        - duration: "4h"          # 4-hour spinning reserve blocks
          count: 1
          first_delivery: "25h"
      opening_frequency: "4h"
      opening_duration: "1h"
      market_mechanism: "pay_as_bid"
      maximum_bid_price: 120000
    CRM_neg:
      operator: "NISO_CRM_neg_operator"
      product_type: "capacity_neg"
      start_date: "{START_DATE}"
      products:
        - duration: "4h"
          count: 1
          first_delivery: "25h"
      opening_frequency: "4h"
      opening_duration: "1h"
      market_mechanism: "pay_as_bid"
      maximum_bid_price: 120000
    EOM:
      operator: "EOM_operator"
      product_type: "energy"
      start_date: "{START_DATE}"
      products:
        - duration: "1h"
          count: 1
          first_delivery: "25h"
      opening_frequency: "1h"
      opening_duration: "1h"
      market_mechanism: "pay_as_clear"
      maximum_bid_price: 180000
    redispatch:
      operator: "NISO_redispatch_operator"
      product_type: "energy"
      start_date: "{redispatch_start}"
      products:
        - duration: "1h"
          count: 24               # Solve all 24h in ONE daily PyPSA/HiGHS pass (~20x faster!)
          first_delivery: "1h"
      opening_frequency: "24h"
      opening_duration: "1h"
      market_mechanism: "redispatch"
      additional_fields:
        - "node"
        - "min_power"
        - "max_power"
      param_dict:
        network_path: "."
        solver_name: "highs"
        backup_marginal_cost: 250000
      maximum_bid_price: 250000
"""
    (scen_dir / "config.yaml").write_text(yaml_text, encoding="utf-8")


# ===========================================================================
# 5. SCENARIO BUILDER CORE
# ===========================================================================
def build_single_scenario(
    out_root: Path,
    scenario_key: str,
    description: str,
    buses: list,
    lines: list,
    plants: list,
    re_units: list,
    bess_units: list,
    gas_price_ngn: float = 28000.0,
    hydro_price_ngn: float = 15000.0,
    co2_price_ngn: float = 500.0,
    hydro_scale: float = 1.0,
    gas_avail_scale: float = 1.0,
    s_max_pu_default: float = 0.70,
    n1_outage_substring: str = None,
):
    """
    Creates a complete ASSUME scenario directory (for each of the 4 bidding modes)
    so students can pick ANY (scenario, market, bidding_strategy) combination cleanly!

    Directory structure created:
      <out_root>/<scenario_key>__<bidding_mode>/
        ├── config.yaml
        ├── buses.csv
        ├── lines.csv
        ├── fuel_prices_df.csv
        ├── powerplant_units.csv
        ├── demand_units.csv
        ├── storage_units.csv   (if scenario includes BESS)
        ├── demand_df.csv       (744 hourly rows)
        └── availability_df.csv (744 hourly rows)
    """
    idx = pd.date_range(START_DATE, periods=TOTAL_HOURS, freq="h")
    load_shape, solar_cf, wind_cf = generate_nigerian_profiles(TOTAL_HOURS, seed=RNG_SEED)
    rng = np.random.default_rng(RNG_SEED + abs(hash(scenario_key)) % 1000)

    # --- A. Build buses.csv ---
    buses_df = pd.DataFrame([
        {"name": b["name"], "v_nom": b["v_nom"], "x": b["x"], "y": b["y"]}
        for b in buses
    ])

    # --- B. Build lines.csv (with optional N-1 contingency outage!) ---
    line_rows = []
    outaged_count = 0
    for ln in lines:
        # If this is an N-1 contingency scenario, take ONE matching parallel circuit offline!
        if n1_outage_substring and (n1_outage_substring in ln["name"]) and outaged_count == 0:
            outaged_count += 1
            print(f"    [N-1 OUTAGE] Tripped circuit offline: {ln['name']}")
            continue
        line_rows.append({
            "name": ln["name"],
            "bus0": ln["bus0"],
            "bus1": ln["bus1"],
            "s_nom": ln["s_nom"],
            "s_max_pu": s_max_pu_default,
            "r": ln["r"],
            "x": ln["x"],
        })
    lines_df = pd.DataFrame(line_rows)

    # --- C. Build fuel_prices_df.csv (768 hourly rows — daily-stepped AR(1) gas price) ---
    # Uses realistic daily-stepped market drift + mid-month tightness spell (NO fake sine wave!)
    gas_series = generate_realistic_gas_prices(TOTAL_HOURS, gas_price_ngn, rng)
    fuel_df = pd.DataFrame({
        "datetime": idx,
        "natural gas": gas_series,
        "hydro": np.full(TOTAL_HOURS, hydro_price_ngn),
        "solar": np.zeros(TOTAL_HOURS),
        "wind": np.zeros(TOTAL_HOURS),
        "co2": np.full(TOTAL_HOURS, co2_price_ngn),
    })

    # --- D. Build demand_df.csv (768 hourly rows — ALL buses + CRM reserve demand!) ---
    # IMPORTANT: Every bus in buses.csv gets a `load_<bus>` column (0.0 MW for
    # generator/switching hubs like OLORUNSOGO3) so ASSUME's nodal forecaster
    # never raises KeyError on zero-load buses!
    # We also add regional AR(1) variation per DisCo zone so regional loads shift
    # authentically (e.g., Lagos hot afternoon vs Kano cool evening) instead of
    # canceling out as pure white noise.
    disco_regional_waves = {}
    for b in buses:
        dk = b["disco"]
        if dk not in disco_regional_waves:
            disco_regional_waves[dk] = _ar1_process(
                TOTAL_HOURS, phi=0.92, sigma=0.022, rng=rng, clip_bounds=(-0.12, 0.12)
            )

    demand_cols = {"datetime": idx}
    for b in buses:
        if b["base_load_mw"] > 0:
            reg_wave = disco_regional_waves[b["disco"]]
            local_jitter = rng.normal(0.0, 0.020, TOTAL_HOURS)
            bus_mult = np.clip(1.0 + reg_wave + local_jitter, 0.75, 1.30)
            demand_cols[f"load_{b['name']}"] = np.round(
                np.maximum(1.0, b["base_load_mw"] * load_shape * bus_mult), 2
            )
        else:
            demand_cols[f"load_{b['name']}"] = np.zeros(TOTAL_HOURS)

    # Add Control Reserve Market (CRM_pos / CRM_neg) system reserve demand (~6% of total load)
    total_sys_load = sum(demand_cols[f"load_{b['name']}"] for b in buses)
    demand_cols["crm_pos_demand"] = np.round(0.06 * total_sys_load, 2)
    demand_cols["crm_neg_demand"] = np.round(0.04 * total_sys_load, 2)
    demand_df = pd.DataFrame(demand_cols)

    # --- E. Build availability_df.csv (768 hourly rows with forced outages & gas dips!) ---
    # Shared mid-month southern gas-pipeline pressure constraint (days 16-17: -14% thermal)
    # creates an authentic, teachable scarcity price regime in Grafana!
    shared_gas_shock = np.ones(TOTAL_HOURS, dtype=float)
    if TOTAL_HOURS > 18 * 24:
        shared_gas_shock[15 * 24 : 17 * 24] = 0.86
    if TOTAL_HOURS > 26 * 24:
        # Second shorter 24-hour gas pressure dip on day 25 (-10%)
        shared_gas_shock[24 * 24 : 25 * 24] = 0.90

    avail_cols = {"datetime": idx}
    all_gen_specs = list(plants) + list(re_units)
    for g in all_gen_specs:
        g_name, g_node, g_tech, g_fuel, pmax, pmin, eff, ef, add_cost, startup, avail_mean = g
        avail_cols[g_name] = generate_plant_availability(
            hours=TOTAL_HOURS,
            g_fuel=g_fuel,
            avail_mean=avail_mean,
            hydro_scale=hydro_scale,
            gas_avail_scale=gas_avail_scale,
            solar_cf=solar_cf,
            wind_cf=wind_cf,
            shared_gas_shock=shared_gas_shock,
            rng=rng,
        )
    availability_df = pd.DataFrame(avail_cols)

    # --- F. Write 4 bidding-strategy variants for this scenario ---
    bidding_variants = {
        "naive": {
            "pp_eom": "powerplant_energy_naive",
            "re_eom": "powerplant_energy_naive",
            "dem_eom": "demand_energy_naive",
            "stor_eom": "storage_energy_heuristic_flexable",
            "is_rl": False,
        },
        "heuristic_flex": {
            "pp_eom": "powerplant_energy_heuristic_flexable",
            "re_eom": "powerplant_energy_naive",
            "dem_eom": "demand_energy_heuristic_elastic",
            "stor_eom": "storage_energy_heuristic_flexable",
            "is_rl": False,
        },
        "rl_learning": {
            "pp_eom": "powerplant_energy_learning_single_bid",
            "re_eom": "powerplant_energy_naive",
            "dem_eom": "demand_energy_naive",
            "stor_eom": "storage_energy_learning",
            "is_rl": True,
        },
        "adaptive_markup": {
            # Registered dynamically at runtime inside `02_run_ml4ps_sandbox.py`!
            "pp_eom": "nigeria_adaptive_markup",
            "re_eom": "powerplant_energy_naive",
            "dem_eom": "demand_energy_naive",
            "stor_eom": "storage_energy_heuristic_flexable",
            "is_rl": False,
        },
    }

    for b_mode, b_cfg in bidding_variants.items():
        scen_dir = out_root / f"{scenario_key}_{b_mode}"
        scen_dir.mkdir(parents=True, exist_ok=True)

        # Powerplants CSV (wired to ALL markets: EOM, LTM, CRM_pos, CRM_neg, redispatch)
        pp_rows = []
        for g in all_gen_specs:
            g_name, g_node, g_tech, g_fuel, pmax, pmin, eff, ef, add_cost, startup, _ = g
            is_re = g_fuel in ("solar", "wind")
            pp_rows.append({
                "name": g_name,
                "unit_operator": f"genco_{g_name}",
                "technology": g_tech,
                "fuel_type": g_fuel,
                "node": g_node,
                "max_power": pmax,
                "min_power": 0.0 if is_re else pmin,
                "efficiency": eff,
                "emission_factor": ef,
                "additional_cost": add_cost,
                "hot_start_cost": 0.0 if is_re else round(startup * 0.5, 1),
                "warm_start_cost": 0.0 if is_re else round(startup * 0.8, 1),
                "cold_start_cost": 0.0 if is_re else startup,
                "ramp_up": pmax,
                "ramp_down": pmax,
                "min_operating_time": 1,
                "min_down_time": 1,
                # Bidding strategy per market (column name MUST match `markets_config` keys!)
                "bidding_EOM": b_cfg["re_eom"] if is_re else b_cfg["pp_eom"],
                "bidding_LTM": "powerplant_energy_naive",
                "bidding_redispatch": "powerplant_energy_naive_redispatch",
                "bidding_CRM_pos": "" if is_re else "powerplant_capacity_heuristic_balancing_pos",
                "bidding_CRM_neg": "" if is_re else "powerplant_capacity_heuristic_balancing_neg",
            })
        pd.DataFrame(pp_rows).to_csv(scen_dir / "powerplant_units.csv", index=False)

        # Demand units CSV (includes ALL buses + CRM reserve demand buyers)
        is_elastic_mode = (b_cfg["dem_eom"] == "demand_energy_heuristic_elastic")
        dem_rows = []
        for b in buses:
            has_load = b["base_load_mw"] > 0
            # CALIBRATION NOTE FOR ELASTIC DEMAND (`heuristic_flex`):
            # ASSUME's `demand_energy_heuristic_elastic` uses `price` as `max_price`
            # (choke price) and expands demand up toward `max_power` whenever clearing
            # prices fall well below `price`. Setting `max_power = 3.0 * base_load` and
            # `price = 180,000` causes elastic DisCos to absorb ~8+ GW (2x Nigeria's grid!).
            # Using `max_power = 1.45 * base_load`, `price = 135,000 NGN/MWh`, and
            # `elasticity = -0.15` keeps elastic demand squarely in Nigeria's realistic
            # 3.6 - 5.2 GW band while letting midday solar genuinely lower wholesale prices!
            if is_elastic_mode:
                bus_max_mw = round(b["base_load_mw"] * 1.45, 1) if has_load else 1.0
                bus_price = 135000.0
            else:
                bus_max_mw = round(b["base_load_mw"] * 2.0, 1) if has_load else 1.0
                bus_price = 180000.0         # Max willingness to pay (VoLL) in NGN/MWh

            row = {
                "name": f"load_{b['name']}",
                "unit_operator": f"disco_{b['disco'].lower()}",
                "technology": "inflex_demand",
                "node": b["name"],
                "max_power": bus_max_mw,
                "min_power": 0.0,
                "price": bus_price,
                # Only active-load buses use elastic demand; zero-load hubs stay naive
                "bidding_EOM": b_cfg["dem_eom"] if has_load else "demand_energy_naive",
                "bidding_LTM": "demand_energy_naive",
                "bidding_redispatch": "demand_energy_naive_redispatch",
                "bidding_CRM_pos": "",
                "bidding_CRM_neg": "",
            }
            # Parameters required by ASSUME's `demand_energy_heuristic_elastic` strategy.
            # NOTE: ASSUME applies `.fillna(0)` to demand_units.csv and validates these
            # columns on EVERY row if present, so every row gets valid values (non-elastic
            # rows still use `demand_energy_naive` and ignore these at runtime).
            if is_elastic_mode:
                row["elasticity"] = -0.15
                row["elasticity_model"] = "linear"
                row["num_bids"] = 5
            dem_rows.append(row)

        # Add System Operator reserve demand buyers for CRM_pos & CRM_neg
        slack_bus = buses[0]["name"]
        for crm_name, col_key in [("crm_pos_demand", "bidding_CRM_pos"), ("crm_neg_demand", "bidding_CRM_neg")]:
            crm_row = {
                "name": crm_name,
                "unit_operator": "niso_system_operator",
                "technology": "inflex_demand",
                "node": slack_bus,
                "max_power": 1500.0,
                "min_power": 0.0,
                "price": 120000.0,
                "bidding_EOM": "",
                "bidding_LTM": "",
                "bidding_redispatch": "",
                "bidding_CRM_pos": "demand_energy_naive" if col_key == "bidding_CRM_pos" else "",
                "bidding_CRM_neg": "demand_energy_naive" if col_key == "bidding_CRM_neg" else "",
            }
            if is_elastic_mode:
                crm_row["elasticity"] = -0.15
                crm_row["elasticity_model"] = "linear"
                crm_row["num_bids"] = 5
            dem_rows.append(crm_row)

        pd.DataFrame(dem_rows).to_csv(scen_dir / "demand_units.csv", index=False)

        # Storage (BESS) units CSV — only written if scenario has BESS
        if bess_units:
            stor_rows = []
            for st in bess_units:
                s_name, s_node, p_mw, e_mwh, eff_ch, eff_dis = st
                stor_rows.append({
                    "name": s_name,
                    "unit_operator": f"bess_{s_name}",
                    "technology": "battery",
                    "node": s_node,
                    "max_power_charge": p_mw,       # Required by ASSUME Storage.__init__ (MW, positive)
                    "max_power_discharge": p_mw,    # Required by ASSUME Storage.__init__ (MW, positive)
                    "capacity": e_mwh,              # Required by ASSUME Storage.__init__ (MWh)
                    "min_soc": 0.1,
                    "max_soc": 0.95,
                    "initial_soc": 0.5,             # Starting state-of-charge fraction [0..1]
                    "efficiency_charge": eff_ch,
                    "efficiency_discharge": eff_dis,
                    "additional_cost_charge": 1500.0,
                    "additional_cost_discharge": 1500.0,
                    "bidding_EOM": b_cfg["stor_eom"],
                    "bidding_LTM": "",
                    "bidding_redispatch": "",       # Conventional plants handle Stage 2 redispatch
                    "bidding_CRM_pos": "storage_capacity_heuristic_balancing_pos",
                    "bidding_CRM_neg": "storage_capacity_heuristic_balancing_neg",
                })
            pd.DataFrame(stor_rows).to_csv(scen_dir / "storage_units.csv", index=False)

        # Write shared network + timeseries files + config.yaml
        buses_df.to_csv(scen_dir / "buses.csv", index=False)
        lines_df.to_csv(scen_dir / "lines.csv", index=False)
        fuel_df.to_csv(scen_dir / "fuel_prices_df.csv", index=False)
        demand_df.to_csv(scen_dir / "demand_df.csv", index=False)
        availability_df.to_csv(scen_dir / "availability_df.csv", index=False)
        write_scenario_config_yaml(
            scen_dir=scen_dir,
            scenario_name=f"{scenario_key}_{b_mode}",
            description=description,
            bidding_mode=b_mode,
            include_learning=b_cfg["is_rl"],
        )


def build_all_scenarios(out_root: Path, data_dir: Path):
    """Build all 8 ML4PS Lab sandbox scenarios (x 4 bidding modes = 32 ready folders)."""
    out_root.mkdir(parents=True, exist_ok=True)

    # Prepare 11-bus dicts
    buses_11 = [
        {"name": b[0], "v_nom": b[1], "x": b[2], "y": b[3], "disco": b[4], "base_load_mw": b[5]}
        for b in NIGERIA_11_BUSES
    ]
    lines_11 = [
        {"name": l[0], "bus0": l[1], "bus1": l[2], "v_nom": 330.0, "s_nom": l[3], "r": l[4], "x": l[5]}
        for l in NIGERIA_11_LINES
    ]

    # Prepare Case 330 topology
    buses_330, lines_330 = load_case330_topology(data_dir)

    # -----------------------------------------------------------------------
    # RENEWABLE & BESS PORTFOLIOS FOR 11-BUS NIGERIA SCENARIOS
    # -----------------------------------------------------------------------
    re_low_11 = [
        ("kano_solar_pv",   "B10_KANO",     "photovoltaic", "solar", 250.0, 0.0, 1.0, 0.0, 500.0, 0.0, 1.0),
        ("kaduna_solar_pv", "B09_KADUNA",   "photovoltaic", "solar", 200.0, 0.0, 1.0, 0.0, 500.0, 0.0, 1.0),
        ("katsina_wind",    "B10_KANO",     "wind_onshore", "wind",  100.0, 0.0, 1.0, 0.0, 700.0, 0.0, 1.0),
    ]
    bess_low_11 = [("kaduna_bess", "B09_KADUNA", 100.0, 400.0, 0.92, 0.92)]

    re_med_11 = [
        ("kano_solar_pv",   "B10_KANO",     "photovoltaic", "solar", 600.0, 0.0, 1.0, 0.0, 500.0, 0.0, 1.0),
        ("kaduna_solar_pv", "B09_KADUNA",   "photovoltaic", "solar", 450.0, 0.0, 1.0, 0.0, 500.0, 0.0, 1.0),
        ("jos_solar_pv",    "B11_JOS_YOLA", "photovoltaic", "solar", 400.0, 0.0, 1.0, 0.0, 500.0, 0.0, 1.0),
        ("abuja_solar_pv",  "B07_ABUJA",    "photovoltaic", "solar", 300.0, 0.0, 1.0, 0.0, 500.0, 0.0, 1.0),
        ("katsina_wind",    "B10_KANO",     "wind_onshore", "wind",  350.0, 0.0, 1.0, 0.0, 700.0, 0.0, 1.0),
    ]
    bess_med_11 = [
        ("kaduna_bess", "B09_KADUNA", 200.0, 800.0, 0.92, 0.92),
        ("ikeja_bess",  "B01_IKEJA",  150.0, 600.0, 0.92, 0.92),
    ]

    re_high_11 = [
        ("kano_solar_pv",    "B10_KANO",     "photovoltaic", "solar", 1400.0, 0.0, 1.0, 0.0, 400.0, 0.0, 1.0),
        ("kaduna_solar_pv",  "B09_KADUNA",   "photovoltaic", "solar", 1000.0, 0.0, 1.0, 0.0, 400.0, 0.0, 1.0),
        ("jos_yola_solar",   "B11_JOS_YOLA", "photovoltaic", "solar",  900.0, 0.0, 1.0, 0.0, 400.0, 0.0, 1.0),
        ("abuja_solar_pv",   "B07_ABUJA",    "photovoltaic", "solar",  600.0, 0.0, 1.0, 0.0, 400.0, 0.0, 1.0),
        ("ibadan_solar_pv",  "B03_IBADAN",   "photovoltaic", "solar",  450.0, 0.0, 1.0, 0.0, 400.0, 0.0, 1.0),
        ("katsina_wind",     "B10_KANO",     "wind_onshore", "wind",   700.0, 0.0, 1.0, 0.0, 650.0, 0.0, 1.0),
        ("maiduguri_wind",   "B11_JOS_YOLA", "wind_onshore", "wind",   500.0, 0.0, 1.0, 0.0, 650.0, 0.0, 1.0),
    ]
    bess_high_11 = [
        ("kaduna_bess", "B09_KADUNA", 350.0, 1400.0, 0.92, 0.92),
        ("kano_bess",   "B10_KANO",   250.0, 1000.0, 0.92, 0.92),
        ("ikeja_bess",  "B01_IKEJA",  200.0,  800.0, 0.92, 0.92),
    ]

    # -----------------------------------------------------------------------
    # RENEWABLE & BESS PORTFOLIOS FOR FULL CASE 330 SCENARIOS
    # -----------------------------------------------------------------------
    re_med_330 = [
        ("kano_solar_330",      "KANO_3",      "photovoltaic", "solar", 550.0, 0.0, 1.0, 0.0, 500.0, 0.0, 1.0),
        ("kaduna_solar_330",    "KADUNA_3",    "photovoltaic", "solar", 450.0, 0.0, 1.0, 0.0, 500.0, 0.0, 1.0),
        ("bkebbi_solar_330",    "BKEBBI_3",    "photovoltaic", "solar", 350.0, 0.0, 1.0, 0.0, 500.0, 0.0, 1.0),
        ("maiduguri_solar_330", "MAIDUGURI_3", "photovoltaic", "solar", 300.0, 0.0, 1.0, 0.0, 500.0, 0.0, 1.0),
        ("gombe_wind_330",      "GOMBE_3",     "wind_onshore", "wind",  300.0, 0.0, 1.0, 0.0, 700.0, 0.0, 1.0),
    ]
    bess_med_330 = [
        ("kaduna_bess", "KADUNA_3",  200.0, 800.0, 0.92, 0.92),
        ("ikeja_bess",  "IKEJA_W_3", 150.0, 600.0, 0.92, 0.92),
    ]

    re_high_330 = [
        ("kano_solar_330",      "KANO_3",      "photovoltaic", "solar", 1200.0, 0.0, 1.0, 0.0, 400.0, 0.0, 1.0),
        ("kaduna_solar_330",    "KADUNA_3",    "photovoltaic", "solar",  900.0, 0.0, 1.0, 0.0, 400.0, 0.0, 1.0),
        ("bkebbi_solar_330",    "BKEBBI_3",    "photovoltaic", "solar",  700.0, 0.0, 1.0, 0.0, 400.0, 0.0, 1.0),
        ("maiduguri_solar_330", "MAIDUGURI_3", "photovoltaic", "solar",  650.0, 0.0, 1.0, 0.0, 400.0, 0.0, 1.0),
        ("katampe_solar_330",   "KATAMPE_3",   "photovoltaic", "solar",  500.0, 0.0, 1.0, 0.0, 400.0, 0.0, 1.0),
        ("kano_wind_330",       "KANO_3",      "wind_onshore", "wind",   600.0, 0.0, 1.0, 0.0, 650.0, 0.0, 1.0),
        ("gombe_wind_330",      "GOMBE_3",     "wind_onshore", "wind",   450.0, 0.0, 1.0, 0.0, 650.0, 0.0, 1.0),
    ]
    bess_high_330 = [
        ("kaduna_bess", "KADUNA_3",  300.0, 1200.0, 0.92, 0.92),
        ("kano_bess",   "KANO_3",    250.0, 1000.0, 0.92, 0.92),
        ("ikeja_bess",  "IKEJA_W_3", 200.0,  800.0, 0.92, 0.92),
    ]

    # -----------------------------------------------------------------------
    # BUILD ALL 8 SCENARIOS
    # -----------------------------------------------------------------------
    scenarios = [
        dict(scenario_key="nigeria_no_re",
             description="Nigeria 11-Bus Baseline — Pure Hydro & Gas Thermal (0% Solar/Wind, No BESS)",
             buses=buses_11, lines=lines_11, plants=NIGERIA_11_PLANTS, re_units=[], bess_units=[],
             s_max_pu_default=0.75),

        dict(scenario_key="nigeria_low_re",
             description="Nigeria 11-Bus Low RE (~10% Northern Solar/Wind + 100 MW Kaduna BESS)",
             buses=buses_11, lines=lines_11, plants=NIGERIA_11_PLANTS, re_units=re_low_11, bess_units=bess_low_11,
             s_max_pu_default=0.75),

        dict(scenario_key="nigeria_medium_re",
             description="Nigeria 11-Bus Medium RE (~28% Solar/Wind + 350 MW BESS — ETP 2030 Mix)",
             buses=buses_11, lines=lines_11, plants=NIGERIA_11_PLANTS, re_units=re_med_11, bess_units=bess_med_11,
             s_max_pu_default=0.75),

        dict(scenario_key="nigeria_high_re",
             description="Nigeria 11-Bus High RE (~55% Solar/Wind + 800 MW BESS — Duck Curve & Congestion)",
             buses=buses_11, lines=lines_11, plants=NIGERIA_11_PLANTS, re_units=re_high_11, bess_units=bess_high_11,
             s_max_pu_default=0.75),

        dict(scenario_key="nigeria_gas_crisis",
             description="Nigeria 11-Bus Dry-Season & Gas-Scarcity Stress Test (Hydro -45%, Gas 48k NGN/MWh_th)",
             buses=buses_11, lines=lines_11, plants=NIGERIA_11_PLANTS, re_units=re_low_11, bess_units=bess_low_11,
             gas_price_ngn=48000.0, hydro_price_ngn=22000.0, hydro_scale=0.55, gas_avail_scale=0.72,
             s_max_pu_default=0.75),

        dict(scenario_key="case330_no_re",
             description="Full NISO Case 330 Grid — 34 Hydro & Thermal Plants (No Solar/Wind)",
             buses=buses_330, lines=lines_330, plants=CASE330_PLANTS, re_units=[], bess_units=[],
             s_max_pu_default=0.70),

        dict(scenario_key="case330_medium_re",
             description="Full NISO Case 330 Grid — Medium RE (1.95 GW Northern Solar/Wind + 350 MW BESS)",
             buses=buses_330, lines=lines_330, plants=CASE330_PLANTS, re_units=re_med_330, bess_units=bess_med_330,
             s_max_pu_default=0.70),

        dict(scenario_key="case330_high_re_n1",
             description="Full NISO Case 330 Grid — High RE (5 GW) + N-1 Outage (Triple Point-Shiroro) Live Congestion",
             buses=buses_330, lines=lines_330, plants=CASE330_PLANTS, re_units=re_high_330, bess_units=bess_high_330,
             s_max_pu_default=0.65, n1_outage_substring="TRIPLE_POINT_SHIRORO_3"),
    ]

    print(f"Building {len(scenarios)} ML4PS Lab scenarios (x 4 bidding modes = {len(scenarios)*4} folders)...")
    for sc in scenarios:
        print(f"  -> {sc['scenario_key']:20s} : {sc['description']}")
        build_single_scenario(out_root=out_root, **sc)

    print(f"\n[DONE] Generated all 32 sandbox scenario folders inside: {out_root.resolve()}")
    print("Next step: run  python 02_run_ml4ps_sandbox.py --list")


def main():
    global END_DATE, SIM_HOURS, TOTAL_HOURS
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Build ML4PS FUT Minna ASSUME Lab Sandbox Scenarios")
    parser.add_argument("--output-dir", default=str(script_dir / "scenarios"), help="Folder to write generated scenarios")
    parser.add_argument("--data-dir", default=str(script_dir / "data"), help="Folder containing case330_embedded_topology.json (and optional case330.m)")
    parser.add_argument("--days", type=int, default=30, help="Simulation duration in days (default: 30; use 7 for fast classroom demos)")
    args = parser.parse_args()

    SIM_HOURS = args.days * 24
    TOTAL_HOURS = SIM_HOURS + BUFFER_HOURS
    END_DATE = (pd.Timestamp(START_DATE) + pd.Timedelta(days=args.days)).strftime("%Y-%m-%d %H:%M")
    print(f"[CONFIG] Building {args.days}-day sandbox ({START_DATE} -> {END_DATE}, {TOTAL_HOURS} hourly input rows).")
    build_all_scenarios(Path(args.output_dir), Path(args.data_dir))


if __name__ == "__main__":
    main()
