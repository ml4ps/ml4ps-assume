#!/usr/bin/env python3
"""
===============================================================================
ML4PS Lab (FUT Minna) — Automated Grafana Dashboard Patcher
===============================================================================
Automatically patches ASSUME's provisioned Grafana dashboards inside `./assume`
BEFORE Docker starts Grafana, so every lab PC gets:
  1. Lag-free `Grid Information` Nodal Map SQL (aggregated `GROUP BY` query —
     renders 105 lines instead of 147,620 overlapping hourly lines!).
  2. Default map viewport centered on Nigeria (Lat 9.08, Lon 7.49, Zoom 6).
  3. Corrected Y-axis unit (`MW` instead of `kW`) on `Grid Flows Nodal`.

Safe & idempotent: saves a `.orig.bak` backup once and can be re-run anytime.

Usage:
  python patch_grafana_dashboard.py
  python patch_grafana_dashboard.py --assume-dir ./assume
===============================================================================
"""

import argparse
import json
import shutil
from pathlib import Path

FAST_MAP_SQL = """SELECT
  MAX(g.datetime) AS datetime,
  MAX(COALESCE(ABS(g.flow), 0) / NULLIF(l.s_nom * l.s_max_pu, 0)) AS "usage",
  l.line AS name,
  l.bus0,
  l.bus1,
  l.wkt_srid_4326 AS geometry,
  l.simulation
FROM lines_geo l
LEFT JOIN grid_flows g
  ON l.line = g.line
  AND l.simulation = g.simulation
  AND g.market_id = '$market'
WHERE
  $__timeFilter(g.datetime)
  AND l.simulation = '$simulation'
GROUP BY
  l.line, l.bus0, l.bus1, l.wkt_srid_4326, l.simulation, l.s_nom, l.s_max_pu;"""


def iter_panels(obj):
    """Recursively yield all Grafana panel dicts (including nested row panels)."""
    if isinstance(obj, dict):
        if "panels" in obj and isinstance(obj["panels"], list):
            for p in obj["panels"]:
                yield p
                yield from iter_panels(p)


def patch_dashboard_file(json_path: Path) -> bool:
    """Patch one Grafana dashboard JSON file if it contains Nodal map/flow panels."""
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        return False

    if not isinstance(data, dict) or "panels" not in data:
        return False

    modified = False

    for panel in iter_panels(data):
        if not isinstance(panel, dict):
            continue
        title = str(panel.get("title", "")).strip()
        p_type = str(panel.get("type", "")).strip().lower()

        # 1. Patch `Grid Information` geomap panel (fast aggregated SQL + Nigeria center)
        targets = panel.get("targets", [])
        has_lines_geo = any(
            isinstance(t, dict) and "lines_geo" in str(t.get("rawSql", ""))
            for t in targets
        )
        if p_type == "geomap" or "grid information" in title.lower() or has_lines_geo:
            for t in targets:
                if isinstance(t, dict) and "rawSql" in t and "lines_geo" in str(t["rawSql"]):
                    if t["rawSql"].strip() != FAST_MAP_SQL.strip():
                        t["rawSql"] = FAST_MAP_SQL
                        modified = True

            # Center map view over Nigeria (Lat 9.08, Lon 7.49, Zoom 6)
            opts = panel.setdefault("options", {})
            view = opts.setdefault("view", {})
            target_view = {"id": "coords", "lat": 9.08, "lon": 7.49, "zoom": 6}
            if any(view.get(k) != v for k, v in target_view.items()):
                view.update(target_view)
                modified = True

        # 2. Fix `Grid Flows Nodal` unit label (`kwatt` / `kW` -> `mwatt` / `MW`)
        if "grid flows" in title.lower():
            fc = panel.get("fieldConfig", {})
            defaults = fc.get("defaults", {})
            if isinstance(defaults, dict) and str(defaults.get("unit", "")).lower() in ("kwatt", "kw"):
                defaults["unit"] = "mwatt"
                modified = True

    if modified:
        backup = json_path.with_suffix(json_path.suffix + ".orig.bak")
        if not backup.exists():
            shutil.copy2(json_path, backup)
        json_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"  [PATCHED] {json_path}")
    return modified


def main():
    parser = argparse.ArgumentParser(description="Auto-patch ASSUME Grafana dashboards for Nigeria")
    parser.add_argument("--assume-dir", default="assume", help="Path to cloned ASSUME directory")
    args = parser.parse_args()

    assume_root = Path(args.assume_dir)
    if not assume_root.exists():
        print(f"  [SKIP] ASSUME directory not found at: {assume_root.resolve()}")
        return

    json_files = [
        p for p in assume_root.rglob("*.json")
        if "grafana" in [part.lower() for part in p.parts] or "dashboard" in p.name.lower()
    ]
    patched_count = 0
    for jf in sorted(json_files):
        if patch_dashboard_file(jf):
            patched_count += 1

    if patched_count:
        print(f"  [OK]   Patched {patched_count} Grafana dashboard file(s) (Nigeria map center + fast SQL).")
    else:
        print("  [OK]   Grafana dashboards already patched (or no matching Nodal JSON found).")


if __name__ == "__main__":
    main()
