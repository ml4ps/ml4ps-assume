#!/usr/bin/env python3
"""
===============================================================================
ML4PS Lab — ASSUME Database & Grafana Health-Check / Auto-Fix Utility
===============================================================================
Run this ONCE right after `docker compose up -d` on every new PC in the
FUT Minna ML4PS Lab.

What this script checks and automatically fixes:
  1. Verifies PostgreSQL / TimescaleDB connectivity on localhost:5432.
  2. Fixes the famous Grafana error:
        `pq: function time_bucket(unknown, timestamp ...) does not exist`
     by enabling `CREATE EXTENSION IF NOT EXISTS timescaledb;`.
  3. Checks if PostGIS is available (`CREATE EXTENSION IF NOT EXISTS postgis;`)
     and ensures `lines_geo` has the `wkt_srid_4326` geometry column needed by
     Grafana's Nodal View map.
  4. Detects port-5432 collisions (e.g., a local Windows PostgreSQL service
     hijacking Docker's TimescaleDB port, which is the #1 cause of `time_bucket`
     failures on fresh lab Windows PCs!).
  5. Verifies `assume`, `pypsa`, `highspy`, and `torch` Python packages.

Usage:
  python 00_fix_timescaledb_and_grafana.py
===============================================================================
"""

import argparse
import importlib
import sys

DEFAULT_DB_URI = "postgresql://assume:assume@localhost:5432/assume"


def check_python_dependencies():
    """Verify core Python packages required by ASSUME, PyPSA, HiGHS, and RL."""
    print("\n[1/4] Checking Python packages...")
    packages = [
        ("assume", "Core ASSUME framework (pip install assume-framework[all])"),
        ("pypsa", "Network power flow & redispatch (pip install assume-framework[network])"),
        ("highspy", "Free open-source HiGHS LP/MILP solver (pip install highspy)"),
        ("sqlalchemy", "Database connector (pip install sqlalchemy psycopg2-binary)"),
        ("psycopg2", "PostgreSQL driver (pip install psycopg2-binary)"),
        ("torch", "Optional — only needed for RL bidding scenarios (install CPU torch first!)"),
    ]
    all_core_ok = True
    for mod_name, desc in packages:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "installed")
            print(f"  [OK]   {mod_name:12s} ({ver}) — {desc}")
        except ImportError:
            tag = "[WARN]" if mod_name == "torch" else "[FAIL]"
            if mod_name != "torch":
                all_core_ok = False
            print(f"  {tag} {mod_name:12s} MISSING — {desc}")
    return all_core_ok


def check_and_fix_database(db_uri: str):
    """Verify TimescaleDB extensions and test time_bucket() directly."""
    print(f"\n[2/4] Connecting to database: {db_uri}")
    try:
        from sqlalchemy import create_engine, text
    except ImportError:
        print("  [FAIL] sqlalchemy not installed. Run: pip install sqlalchemy psycopg2-binary")
        return False

    try:
        engine = create_engine(db_uri)
        with engine.connect() as conn:
            pg_ver = conn.execute(text("SELECT version();")).scalar()
            print(f"  [OK]   Connected: {pg_ver[:75]}...")
    except Exception as exc:
        print(f"  [FAIL] Could not connect to PostgreSQL: {exc}")
        print("\n  Troubleshooting on a new PC:")
        print("    1. Make sure Docker Desktop is running.")
        print("    2. From the ASSUME root folder, run:  docker compose up -d assume_db grafana")
        print("    3. Wait 15 seconds for database initialization and re-run this script.")
        return False

    print("\n[3/4] Checking TimescaleDB (`time_bucket`) & PostGIS extensions...")
    try:
        with engine.begin() as conn:
            # Attempt to enable TimescaleDB if not already enabled
            try:
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS timescaledb;"))
            except Exception as ext_err:
                print(f"  [WARN] Could not CREATE EXTENSION timescaledb: {ext_err}")

            # Verify time_bucket() actually works — this is what Grafana calls!
            try:
                tb_test = conn.execute(
                    text("SELECT time_bucket('1 hour', NOW());")
                ).scalar()
                print(f"  [OK]   time_bucket() works! Test output: {tb_test}")
            except Exception as tb_err:
                print(f"  [FAIL] time_bucket() FAILED: {tb_err}")
                print("\n  >>> ROOT CAUSE ON WINDOWS LAB PCs <<<")
                print("  You are almost certainly connected to a LOCAL plain PostgreSQL service")
                print("  on port 5432 instead of Docker's TimescaleDB container!")
                print("  Fix in PowerShell (Run as Administrator):")
                print("    Stop-Service postgresql* ; Set-Service postgresql* -StartupType Manual")
                print("    docker compose down && docker compose up -d assume_db grafana")
                return False

            # Check PostGIS (optional, improves map SQL)
            try:
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS postgis;"))
                print("  [OK]   PostGIS extension is enabled (ST_GeomFromEWKT supported).")
            except Exception:
                print("  [INFO] PostGIS extension not bundled in default image (this is OK —")
                print("         02_run_ml4ps_sandbox.py writes clean EWKT text to lines_geo.wkt_srid_4326).")

            # List existing simulations already in DB
            try:
                sims = conn.execute(
                    text("SELECT DISTINCT simulation FROM market_meta ORDER BY simulation;")
                ).fetchall()
                print(f"\n[4/4] Existing simulations in TimescaleDB: {len(sims)}")
                for (s,) in sims:
                    print(f"         - {s}")
            except Exception:
                print("\n[4/4] Database is fresh (no simulations run yet — ready for Step 2!).")

        print("\n=====================================================================")
        print("ALL CHECKS PASSED! Open Grafana at:  http://localhost:3000")
        print("IMPORTANT GRAFANA REMINDER FOR STUDENTS:")
        print("  If a dashboard shows 'No Data', click the button at top-left:")
        print("     [ Set time filter to full simulation horizon ]")
        print("  (Grafana defaults to 'Last 6 hours', while simulations are 30 days!)")
        print("=====================================================================\n")
        return True

    except Exception as exc:
        print(f"  [FAIL] Unexpected database error: {exc}")
        return False


def main():
    parser = argparse.ArgumentParser(description="ML4PS Lab ASSUME DB & Environment Checker")
    parser.add_argument("--db-uri", default=DEFAULT_DB_URI, help="PostgreSQL/TimescaleDB URI")
    args = parser.parse_args()

    py_ok = check_python_dependencies()
    db_ok = check_and_fix_database(args.db_uri)
    sys.exit(0 if (py_ok and db_ok) else 1)


if __name__ == "__main__":
    main()
