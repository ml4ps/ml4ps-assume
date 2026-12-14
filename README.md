# ml4ps-assume — Nigerian Electricity Market Sandbox (ML4PS Lab, FUT Minna)

A reproducible 30-day electricity market simulation sandbox built on top of the open-source [ASSUME Framework](https://github.com/assume-framework/assume) for teaching, student experimentation, and power-market research at the **Machine Learning for Power Systems (ML4PS) Research Lab**, Federal University of Technology, Minna, Nigeria.

The repository provides **8 Nigerian grid & generation scenarios** across **4 bidding strategies** and **6 market designs** (192 runnable 30-day combinations), featuring autocorrelated demand and weather regimes, discrete thermal forced outages, automated PyPSA DC power flow syncing, and a one-command installer (`setup_lab_pc.sh`) that automatically clones ASSUME, patches Grafana for Nigeria, starts TimescaleDB, and validates every scenario.

---

## One-Command Setup (New Lab PC)

### Prerequisites
- **Git** (Git Bash on Windows, or standard terminal on Linux/macOS)
- **Docker Desktop** (open and running; WSL 2 enabled on Windows)
- **Python 3.12**

### Clone & Install

```bash
git clone https://github.com/ml4ps/ml4ps-assume.git
cd ml4ps-assume
bash setup_lab_pc.sh
```

> **Optional:** To also pre-populate 4 flagship 30-day runs into Grafana automatically during setup, run:
> ```bash
> bash setup_lab_pc.sh --with-starter-pack
> ```

> **Windows Note:** If a local Windows PostgreSQL service is installed on the workstation, stop it first in an Administrator PowerShell (`Stop-Service postgresql* ; Set-Service postgresql* -StartupType Manual`) so it does not hijack port `5432` from Docker's TimescaleDB container.

---

## What `setup_lab_pc.sh` Automates

1. Clones `assume-framework/assume` into `./assume` (git-ignored so this repo stays clean).
2. Runs `patch_grafana_dashboard.py` to update Grafana's `ASSUME: Nodal view` dashboard with the fast aggregated `GROUP BY` map query, Nigeria viewport (`Lat 9.08, Lon 7.49, Zoom 6`), and corrected `MW` units.
3. Launches TimescaleDB and Grafana via `docker compose up -d assume_db grafana`.
4. Creates `./venv`, installs CPU-only PyTorch first (saving 3+ GB per PC), installs ASSUME (`pip install -e "./assume[all]"`), and installs `requirements.txt`.
5. Verifies `timescaledb` (`time_bucket()`) and PostGIS via `00_fix_timescaledb_and_grafana.py`.
6. Generates all 32 realistic 30-day scenario folders via `01_build_ml4ps_sandbox.py`.
7. Runs the 11-combination pre-flight schema validator (`02_run_ml4ps_sandbox.py --validate`).

---

## Running Simulations

Activate the virtual environment in any new Git Bash / terminal window:

```bash
# Windows Git Bash:
source venv/Scripts/activate
# Linux / macOS / WSL:
# source venv/bin/activate
```

Run the 4-scenario starter pack or mix any **scenario (`-s`) × market (`-m`) × bidding (`-b`)**:

```bash
# List all available scenarios, markets, and bidding modes
python 02_run_ml4ps_sandbox.py --list

# Pre-populate 4 flagship 30-day runs (auto-skips runs already in DB; add --force to overwrite)
python 02_run_ml4ps_sandbox.py --run-starter-pack

# Compare Renewable Penetration (No RE -> Low -> Medium -> High RE)
python 02_run_ml4ps_sandbox.py -s nigeria_no_re     -m eom_redispatch -b naive
python 02_run_ml4ps_sandbox.py -s nigeria_low_re    -m eom_redispatch -b naive
python 02_run_ml4ps_sandbox.py -s nigeria_medium_re -m eom_redispatch -b naive
python 02_run_ml4ps_sandbox.py -s nigeria_high_re   -m eom_redispatch -b naive

# Compare Market Mechanisms (Pay-as-Clear vs Pay-as-Bid vs Nodal LMP vs Full Suite)
python 02_run_ml4ps_sandbox.py -s nigeria_medium_re -m eom_only             -b naive
python 02_run_ml4ps_sandbox.py -s nigeria_medium_re -m eom_pay_as_bid       -b naive
python 02_run_ml4ps_sandbox.py -s nigeria_medium_re -m nodal_lmp            -b naive
python 02_run_ml4ps_sandbox.py -s nigeria_medium_re -m multi_market_ltm_eom -b naive
python 02_run_ml4ps_sandbox.py -s nigeria_medium_re -m full_market_suite    -b naive

# Compare Bidding Strategies (Elastic/Flex vs Scarcity Adaptive Markup vs Deep RL)
python 02_run_ml4ps_sandbox.py -s nigeria_medium_re  -m eom_redispatch -b heuristic_flex
python 02_run_ml4ps_sandbox.py -s nigeria_gas_crisis -m eom_only       -b adaptive_markup
python 02_run_ml4ps_sandbox.py -s nigeria_medium_re  -m eom_only       -b rl_learning

# Full Case 330 Nigerian 330 kV Transmission Grid (including live N-1 Congestion)
python 02_run_ml4ps_sandbox.py -s case330_no_re      -m eom_redispatch    -b naive
python 02_run_ml4ps_sandbox.py -s case330_medium_re  -m nodal_lmp         -b naive
python 02_run_ml4ps_sandbox.py -s case330_high_re_n1 -m full_market_suite -b naive
```

---

## Scenarios, Markets, and Bidding Reference

### 8 Nigerian Scenarios (`-s`)

| Scenario Flag | Network | Generation Mix & Teaching Objective |
| :--- | :--- | :--- |
| `nigeria_no_re` | 11-Bus Regional | Pure Hydro + Gas Thermal (`0%` Solar/Wind, no BESS) — NESI merit-order baseline |
| `nigeria_low_re` | 11-Bus Regional | ~10% Northern Solar/Wind (`550 MW`) + `100 MW` Kaduna BESS |
| `nigeria_medium_re` | 11-Bus Regional | ~28% Solar/Wind (`2.1 GW`) + `350 MW` BESS (ETP 2030 intermediate mix) |
| `nigeria_high_re` | 11-Bus Regional | ~55% Solar/Wind (`5.55 GW`) + `800 MW` BESS (duck curve, storage arbitrage, congestion) |
| `nigeria_gas_crisis` | 11-Bus Regional | Dry-season hydro (`-45%`), elevated gas price (`48,000 NGN/MWh_th`), scarcity pricing |
| `case330_no_re` | Full 330 kV Grid | 58-bus / 105-line backbone, 34 hydro & thermal plants (`s_max_pu = 0.70`) |
| `case330_medium_re` | Full 330 kV Grid | Full 330 kV grid + `1.95 GW` Northern Solar/Wind + `350 MW` BESS |
| `case330_high_re_n1` | Full 330 kV Grid | Full 330 kV grid + `5.0 GW` RE + `750 MW` BESS + live N-1 outage (`Triple Point–Shiroro`) |

*(Optional: Place a local MATPOWER `data/case330.m` file in `data/` and `01_build_ml4ps_sandbox.py` will parse it automatically; `data/case330.m` is git-ignored.)*

### 6 Market Designs (`-m`)

| Flag | ASSUME Market Mechanism(s) |
| :--- | :--- |
| `eom_only` | Single-zone Energy-Only Market (`pay_as_clear`) |
| `eom_pay_as_bid` | Single-zone Energy-Only Market (`pay_as_bid`) |
| `eom_redispatch` | Two-stage EOM (`pay_as_clear`) + daily-batched PyPSA DC-OPF `redispatch` |
| `nodal_lmp` | Single-stage Nodal Clearing / Locational Marginal Pricing (`nodal_clearing`) |
| `multi_market_ltm_eom` | 7-Day Forward/Bilateral `LTM` (`pay_as_bid`) + `EOM` + `redispatch` |
| `full_market_suite` | `LTM` + `CRM_pos` + `CRM_neg` + `EOM` + `redispatch` |

### 4 Bidding Strategy Presets (`-b`)

| Flag | Behavior |
| :--- | :--- |
| `naive` | Truthful Short-Run Marginal Cost (SRMC) bidding benchmark |
| `heuristic_flex` | Thermal startup/min-power bidding + calibrated elastic DisCo demand (`elasticity = -0.15`) |
| `adaptive_markup` | Custom Python subclass adding Nigerian evening-peak (`18:00-22:00`) scarcity markups |
| `rl_learning` | Multi-Agent Deep RL (MATD3) with PyTorch on CPU |

---

## Repository Contents

```text
ml4ps-assume/
├── setup_lab_pc.sh                     # One-command automated workstation setup script
├── patch_grafana_dashboard.py          # Auto-patches Grafana Nodal View map SQL, Nigeria zoom, & MW units
├── 00_fix_timescaledb_and_grafana.py   # Environment, TimescaleDB (`time_bucket`), and PostGIS health check
├── 01_build_ml4ps_sandbox.py           # Generates all 32 realistic 30-day scenario folders
├── 02_run_ml4ps_sandbox.py             # Universal CLI runner, `--validate` pre-flight auditor, & Grafana sync
├── fix_grafana_map_query.sql           # Reference aggregated SQL for manual Grafana edits
├── LAB_SETUP_GUIDE.md                  # Manual setup & troubleshooting cheat sheet
├── data/
│   └── case330_embedded_topology.json  # 58-bus, 105-line Nigerian 330 kV transmission backbone topology
├── requirements.txt                    # Companion Python packages
├── .gitignore                          # Excludes cloned assume/, scenarios/, venv/, and raw NISO files
└── LICENSE                             # MIT License
```

---

## Viewing Results in Grafana

1. Open `http://localhost:3000` (default credentials: `admin` / `admin`).
2. Open **ASSUME: Main overview** or **ASSUME: Nodal view**.
3. Select your `simulation` in the top dropdown and click **`Set time filter to full simulation horizon`** (Grafana defaults to *Last 6 hours*, while simulations span September 2026).

---

## License

Released under the [MIT License](LICENSE). Built on top of the open-source [ASSUME Framework](https://github.com/assume-framework/assume).
