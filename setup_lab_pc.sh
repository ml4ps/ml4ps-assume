#!/usr/bin/env bash
# =============================================================================
# ML4PS Lab (FUT Minna) — One-Command ASSUME Lab Workstation Installer
# Repository: https://github.com/ml4ps/ml4ps-assume
# =============================================================================
# Run this ONCE on any fresh Windows (Git Bash), WSL, Linux, or macOS lab PC
# after cloning `ml4ps-assume`:
#
#   git clone https://github.com/ml4ps/ml4ps-assume.git
#   cd ml4ps-assume
#   bash setup_lab_pc.sh
#
# Optional flags:
#   --with-starter-pack   Also pre-populate the 4 flagship 30-day runs into Grafana
#   --days 7              Build 7-day scenarios instead of 30-day (for quick demos)
# =============================================================================

set -euo pipefail

RUN_STARTER=false
DAYS=30

while [[ $# -gt 0 ]]; do
  case "$1" in
    --with-starter-pack)
      RUN_STARTER=true
      shift
      ;;
    --days)
      DAYS="$2"
      shift 2
      ;;
    *)
      echo "[ERROR] Unknown option: $1"
      echo "Usage: bash setup_lab_pc.sh [--with-starter-pack] [--days 30]"
      exit 1
      ;;
  esac
done

echo "======================================================================"
echo " ML4PS Lab (FUT Minna) — Automated ASSUME Sandbox Setup"
echo "======================================================================"

# -----------------------------------------------------------------------------
# 1. Check Prerequisites (Git, Docker, Python)
# -----------------------------------------------------------------------------
echo ""
echo "[1/7] Checking prerequisites..."

command -v git >/dev/null 2>&1 || { echo "[FAIL] git is not installed."; exit 1; }
command -v docker >/dev/null 2>&1 || { echo "[FAIL] docker is not installed."; exit 1; }

if ! docker info >/dev/null 2>&1; then
  echo "[FAIL] Docker engine is not running. Please open Docker Desktop and wait until it is ready."
  exit 1
fi

# Find Python 3 executable cleanly across Windows Git Bash and Linux/Mac
if command -v python3 >/dev/null 2>&1 && python3 --version >/dev/null 2>&1; then
  PY_BIN="python3"
elif command -v python >/dev/null 2>&1 && python --version >/dev/null 2>&1; then
  PY_BIN="python"
else
  echo "[FAIL] Python 3.11/3.12 not found in PATH."
  exit 1
fi

echo "  [OK] git    : $(git --version)"
echo "  [OK] docker : $(docker --version)"
echo "  [OK] python : $($PY_BIN --version)"

# -----------------------------------------------------------------------------
# 2. Clone Upstream ASSUME Framework (into git-ignored `./assume`)
# -----------------------------------------------------------------------------
echo ""
echo "[2/7] Fetching upstream ASSUME framework..."
if [[ -d "assume/.git" ]]; then
  echo "  [INFO] ./assume already exists — skipping clone."
else
  git clone https://github.com/assume-framework/assume.git assume
fi

# -----------------------------------------------------------------------------
# 3. Auto-Patch Grafana Nodal Map Dashboard (Fast SQL + Nigeria Map Center)
# -----------------------------------------------------------------------------
echo ""
echo "[3/7] Patching ASSUME Grafana dashboard for Nigeria (fast map SQL + center)..."
$PY_BIN patch_grafana_dashboard.py --assume-dir assume

# -----------------------------------------------------------------------------
# 4. Start TimescaleDB & Grafana via Docker Compose
# -----------------------------------------------------------------------------
echo ""
echo "[4/7] Starting TimescaleDB & Grafana containers..."
(cd assume && docker compose up -d assume_db grafana)

# -----------------------------------------------------------------------------
# 5. Create Virtual Environment & Install CPU-Only PyTorch + ASSUME
# -----------------------------------------------------------------------------
echo ""
echo "[5/7] Setting up Python virtual environment & installing dependencies..."
if [[ ! -d "venv" ]]; then
  $PY_BIN -m venv venv
fi

# Activate venv (handles Windows Git Bash vs Linux/macOS/WSL)
if [[ -f "venv/Scripts/activate" ]]; then
  # shellcheck disable=SC1091
  source venv/Scripts/activate
else
  # shellcheck disable=SC1091
  source venv/bin/activate
fi

python -m pip install --upgrade pip
echo "  -> Installing CPU-only PyTorch (saves 3+ GB on lab PCs without NVIDIA GPUs)..."
pip install torch --index-url https://download.pytorch.org/whl/cpu
echo "  -> Installing ASSUME framework..."
pip install -e "./assume[all]"
echo "  -> Installing ML4PS companion packages..."
pip install -r requirements.txt

# -----------------------------------------------------------------------------
# 6. Wait for TimescaleDB & Run Health-Check (`time_bucket` + PostGIS)
# -----------------------------------------------------------------------------
echo ""
echo "[6/7] Verifying TimescaleDB (`time_bucket`) & Grafana readiness..."
DB_READY=false
for attempt in 1 2 3 4 5 6; do
  if python 00_fix_timescaledb_and_grafana.py; then
    DB_READY=true
    break
  fi
  echo "  [WAIT] Database still initializing (attempt $attempt/6) — retrying in 5s..."
  sleep 5
done

if [[ "$DB_READY" != "true" ]]; then
  echo ""
  echo "[FAIL] TimescaleDB check failed after 6 attempts."
  echo "If you are on Windows, a local PostgreSQL service may be blocking port 5432."
  echo "Fix in Administrator PowerShell:"
  echo "  Stop-Service postgresql* ; Set-Service postgresql* -StartupType Manual"
  echo "Then re-run:  bash setup_lab_pc.sh"
  exit 1
fi

# -----------------------------------------------------------------------------
# 7. Build All 32 Scenarios & Run Pre-Flight Matrix Validation
# -----------------------------------------------------------------------------
echo ""
echo "[7/7] Building all 32 Nigerian scenarios (${DAYS} days) & validating..."
rm -rf scenarios
python 01_build_ml4ps_sandbox.py --days "$DAYS"
python 02_run_ml4ps_sandbox.py --validate

if [[ "$RUN_STARTER" == "true" ]]; then
  echo ""
  echo "[STARTER PACK] Pre-populating 4 flagship scenarios into Grafana..."
  python 02_run_ml4ps_sandbox.py --run-starter-pack
fi

echo ""
echo "======================================================================"
echo " SETUP COMPLETE — ML4PS LAB PC IS READY!"
echo "======================================================================"
echo " Next steps (in this folder with venv active):"
echo "   1. Pre-populate 4 flagship runs into Grafana:"
echo "        python 02_run_ml4ps_sandbox.py --run-starter-pack"
echo "   2. Or run any custom scenario x market x bidding combo:"
echo "        python 02_run_ml4ps_sandbox.py --list"
echo "        python 02_run_ml4ps_sandbox.py -s nigeria_medium_re -m eom_redispatch -b heuristic_flex"
echo "   3. Open Grafana at http://localhost:3000 (admin / admin)"
echo "      and click [ Set time filter to full simulation horizon ]."
echo "======================================================================"
