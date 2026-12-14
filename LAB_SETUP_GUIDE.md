# ML4PS Lab (FUT Minna) — Manual Setup & Troubleshooting Guide

Most workstations only need the automated script:

```bash
git clone https://github.com/ml4ps/ml4ps-assume.git
cd ml4ps-assume
bash setup_lab_pc.sh
```

Use the manual steps and troubleshooting table below if a workstation is offline, behind a firewall, or hits a Docker/PostgreSQL conflict.

---

## Manual Step-by-Step Setup (Git Bash / Linux / macOS)

```bash
# 1. Clone ml4ps-assume and upstream ASSUME
git clone https://github.com/ml4ps/ml4ps-assume.git
cd ml4ps-assume
git clone https://github.com/assume-framework/assume.git assume

# 2. Patch Grafana Nodal View dashboard JSON for Nigeria before starting Docker
python patch_grafana_dashboard.py --assume-dir assume

# 3. Start TimescaleDB and Grafana
(cd assume && docker compose up -d assume_db grafana)

# 4. Create Python environment and install CPU-only PyTorch + ASSUME
python -m venv venv
source venv/Scripts/activate      # Linux/macOS/WSL: source venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e "./assume[all]"
pip install -r requirements.txt

# 5. Verify DB, generate scenarios, validate, and run starter pack
python 00_fix_timescaledb_and_grafana.py
python 01_build_ml4ps_sandbox.py
python 02_run_ml4ps_sandbox.py --validate
python 02_run_ml4ps_sandbox.py --run-starter-pack
```

---

## Troubleshooting Cheat Sheet

| Symptom | Root Cause | Exact Fix |
| :--- | :--- | :--- |
| **`pq: function time_bucket(...) does not exist`** | Either `timescaledb` extension isn't enabled, or a local Windows PostgreSQL service hijacked port `5432` from Docker. | Run `python 00_fix_timescaledb_and_grafana.py`. If it fails on Windows, run in Admin PowerShell: `Stop-Service postgresql* ; Set-Service postgresql* -StartupType Manual`, then `(cd assume && docker compose down && docker compose up -d assume_db grafana)`. |
| **Grafana shows `No Data` on all panels** | Grafana defaults to *"Last 6 hours"*, while simulations run across `2026-09-01` to `2026-10-01`. | Pick your `simulation` in the top dropdown and click **`Set time filter to full simulation horizon`**. |
| **Grafana Nodal Map is blank / no lines** | `lines_geo` missing `wkt_srid_4326` PostGIS EWKT geometry. | Run `python 02_run_ml4ps_sandbox.py -s <scenario> -m <market> -b <bidding> -p` to refresh PyPSA flows & map geometry in 2 seconds. |
| **Grafana Map lags when panning to Nigeria** | Default ASSUME dashboard draws 1 line per hour (~147k lines). | Run `python patch_grafana_dashboard.py --assume-dir assume` and restart Grafana: `(cd assume && docker compose restart grafana)`. |
| **Docker `assume_db` volume / permission error** | Stale Docker Postgres volume from an older ASSUME version. | `(cd assume && docker compose down -v && docker compose up -d assume_db grafana)`. |
| **Want faster 7-day classroom runs on older PCs** | Full 30-day runs take longer on low-RAM laptops. | Run `python 01_build_ml4ps_sandbox.py --days 7` before running simulations. |
