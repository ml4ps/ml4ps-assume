#!/usr/bin/env python3
"""
===============================================================================
ML4PS Lab (FUT Minna) — Universal ASSUME Sandbox Runner & Grafana Sync Tool
===============================================================================
Runs ANY combination of:
  - Scenario         : nigeria_no_re, nigeria_low_re, nigeria_medium_re,
                       nigeria_high_re, nigeria_gas_crisis,
                       case330_no_re, case330_medium_re, case330_high_re_n1
  - Market Design    : eom_only, eom_pay_as_bid, eom_redispatch,
                       nodal_lmp, multi_market_ltm_eom, full_market_suite
  - Bidding Strategy : naive, heuristic_flex, rl_learning, adaptive_markup

BUILT-IN FIXES FOR ALL PAST ASSUME/GRAFANA ERRORS:
  1. Dynamic PostgreSQL Schema Auto-Detection (`information_schema.columns`):
     Automatically adapts to ASSUME's exact column names in `market_dispatch`
     and `market_meta` (`time` vs `start_time` vs `datetime`, `unit` vs `unit_id`,
     `volume` vs `power`, etc.) — eliminates `UndefinedColumn` errors across
     ASSUME versions!
  2. Automatic `sync_nodal_tables_for_grafana()` after every simulation:
       - Ensures `lines_geo` contains the PostGIS EWKT `wkt_srid_4326` column
         (`SRID=4326;LINESTRING(lon0 lat0, lon1 lat1)`) so Grafana's Nigeria map
         renders cleanly with zero manual SQL patching.
       - Runs PyPSA linear DC power flow (`n.lpf()`) on cleared injections to
         populate `grid_flows` (even for `eom_only` runs!) and prints the Top 5
         most loaded transmission corridors.
  3. Custom `NigeriaAdaptiveMarkupStrategy` registered cleanly on the World.
  4. `--run-starter-pack` automatically skips any scenario already saved in
     TimescaleDB (unless `--force` is passed) — just runs post-sync & summary!

Examples:
  # Refresh Grafana map + print summary on an ALREADY-COMPLETED simulation (takes 2 sec!)
  python 02_run_ml4ps_sandbox.py -s nigeria_no_re -m eom_redispatch -b naive -p

  # List all available scenarios, markets, and bidding strategies
  python 02_run_ml4ps_sandbox.py --list

  # Run Nigeria Medium RE with EOM + Redispatch and Naive SRMC bidding
  python 02_run_ml4ps_sandbox.py -s nigeria_medium_re -m eom_redispatch -b naive

  # Pre-populate a brand-new lab PC with 4 flagship scenarios (skips already completed runs)
  python 02_run_ml4ps_sandbox.py --run-starter-pack
===============================================================================
"""

import argparse
import sys
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd

# Silence harmless pandas fragmentation warning emitted inside ASSUME's Case 330 forecaster
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

DEFAULT_DB_URI = "postgresql://assume:assume@localhost:5432/assume"

SCENARIOS = [
    "nigeria_no_re",
    "nigeria_low_re",
    "nigeria_medium_re",
    "nigeria_high_re",
    "nigeria_gas_crisis",
    "case330_no_re",
    "case330_medium_re",
    "case330_high_re_n1",
]

MARKETS = [
    "eom_only",
    "eom_pay_as_bid",
    "eom_redispatch",
    "nodal_lmp",
    "multi_market_ltm_eom",
    "full_market_suite",
]

BIDDING_MODES = [
    "naive",
    "heuristic_flex",
    "rl_learning",
    "adaptive_markup",
]


# ===========================================================================
# 0. SCHEMA AUTO-DETECTION HELPERS (ZERO HARDCODED COLUMN FAILURES!)
# ===========================================================================
def get_table_columns(conn, table_name: str) -> list:
    """Return list of column names for a PostgreSQL table in public schema."""
    from sqlalchemy import text
    rows = conn.execute(
        text("""
            SELECT column_name
            FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = :t
            ORDER BY ordinal_position;
        """),
        {"t": table_name},
    ).fetchall()
    return [r[0] for r in rows]


def pick_col(cols: list, candidates: list, required: bool = True, table_name: str = ""):
    """Pick the first matching column name from `candidates` present in `cols`."""
    for c in candidates:
        if c in cols:
            return c
    if required:
        raise RuntimeError(
            f"Could not find any of {candidates} in table `{table_name}`. "
            f"Available columns: {cols}"
        )
    return None


def simulation_exists_in_db(db_uri: str, sim_id: str) -> bool:
    """Check whether `sim_id` already has rows saved in `market_meta`."""
    from sqlalchemy import create_engine, text
    try:
        engine = create_engine(db_uri)
        with engine.connect() as conn:
            cols = get_table_columns(conn, "market_meta")
            if not cols:
                return False
            sim_col = pick_col(cols, ["simulation", "simulation_id"], table_name="market_meta")
            cnt = conn.execute(
                text(f'SELECT COUNT(*) FROM market_meta WHERE "{sim_col}" = :s;'),
                {"s": sim_id},
            ).scalar()
            return bool(cnt and cnt > 0)
    except Exception:
        return False


# ===========================================================================
# 1. EDUCATIONAL CUSTOM STRATEGY: SCARCITY / ADAPTIVE MARKUP BIDDING
# ===========================================================================
def build_adaptive_markup_strategy():
    """
    Dynamically subclasses ASSUME's native `EnergyNaiveStrategy` so students
    can see how strategic GenCo bidding works in ~25 lines of Python:
      - Off-peak hours (00:00-06:00): truthful SRMC (0% markup).
      - Daytime hours (07:00-17:00): +5% commercial margin.
      - Nigerian evening peak (18:00-22:00): +18% scarcity markup.
    """
    try:
        from assume.strategies.naive_strategies import EnergyNaiveStrategy
    except ImportError:
        from assume.strategy.naive import EnergyNaiveStrategy

    class NigeriaAdaptiveMarkupStrategy(EnergyNaiveStrategy):
        """Custom ML4PS educational adaptive scarcity-markup bidding strategy."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._adaptive_factor = 1.0

        def calculate_bids(self, market_id, market_config, timepoint, *args, **kwargs):
            bids = super().calculate_bids(market_id, market_config, timepoint, *args, **kwargs)
            if not bids:
                return bids

            hr = pd.Timestamp(timepoint).hour
            if 18 <= hr <= 22:
                peak_mult = 1.18
            elif 7 <= hr <= 17:
                peak_mult = 1.05
            else:
                peak_mult = 1.00

            for b in bids:
                vol = getattr(b, "volume", 0.0)
                if vol is not None and vol > 0:
                    b.price = round(float(b.price) * peak_mult * self._adaptive_factor, 2)
            return bids

    return NigeriaAdaptiveMarkupStrategy


# ===========================================================================
# 2. POST-RUN PYPSA LINEAR DC FLOW + POSTGIS `wkt_srid_4326` GRAFANA SYNC
# ===========================================================================
def sync_nodal_tables_for_grafana(db_uri: str, scen_dir: Path, sim_id: str, primary_market: str = "EOM"):
    """
    Solves an exact post-market linear DC power flow (`pypsa.Network.lpf()`)
    for every cleared hour and populates `lines_geo` (with `wkt_srid_4326`
    PostGIS EWKT geometries) and `grid_flows` in PostgreSQL so Grafana's
    `ASSUME: Nodal view` dashboard renders Nigeria cleanly!
    """
    import pypsa
    from sqlalchemy import create_engine, text

    print(f"\n[POST-SYNC] Syncing PyPSA line flows & PostGIS geometries for `{sim_id}`...")
    engine = create_engine(db_uri)

    buses_df = pd.read_csv(scen_dir / "buses.csv")
    lines_df = pd.read_csv(scen_dir / "lines.csv")
    pp_df = pd.read_csv(scen_dir / "powerplant_units.csv")
    dem_df = pd.read_csv(scen_dir / "demand_units.csv")

    bus_coords = {r["name"]: (float(r["x"]), float(r["y"])) for _, r in buses_df.iterrows()}
    unit_to_bus = {}
    for _, r in pp_df.iterrows():
        unit_to_bus[str(r["name"])] = str(r["node"])
    for _, r in dem_df.iterrows():
        unit_to_bus[str(r["name"])] = str(r["node"])
    if (scen_dir / "storage_units.csv").exists():
        st_df = pd.read_csv(scen_dir / "storage_units.csv")
        for _, r in st_df.iterrows():
            unit_to_bus[str(r["name"])] = str(r["node"])

    # 1. Inspect / populate `lines_geo` with PostGIS EWKT `wkt_srid_4326`
    geo_rows = []
    for _, ln in lines_df.iterrows():
        lon0, lat0 = bus_coords[ln["bus0"]]
        lon1, lat1 = bus_coords[ln["bus1"]]
        geo_rows.append({
            "simulation": sim_id,
            "line": ln["name"],
            "bus0": ln["bus0"],
            "bus1": ln["bus1"],
            "s_nom": float(ln["s_nom"]),
            "s_max_pu": float(ln["s_max_pu"]),
            "wkt_srid_4326": f"SRID=4326;LINESTRING({lon0} {lat0}, {lon1} {lat1})",
        })
    geo_out = pd.DataFrame(geo_rows)

    with engine.begin() as conn:
        existing_geo_cols = get_table_columns(conn, "lines_geo")
        if not existing_geo_cols:
            conn.execute(text("""
                CREATE TABLE lines_geo (
                    simulation TEXT,
                    line TEXT,
                    bus0 TEXT,
                    bus1 TEXT,
                    s_nom DOUBLE PRECISION,
                    s_max_pu DOUBLE PRECISION,
                    wkt_srid_4326 TEXT
                );
            """))
            existing_geo_cols = ["simulation", "line", "bus0", "bus1", "s_nom", "s_max_pu", "wkt_srid_4326"]
        else:
            conn.execute(text("ALTER TABLE lines_geo ADD COLUMN IF NOT EXISTS wkt_srid_4326 TEXT;"))
            existing_geo_cols = get_table_columns(conn, "lines_geo")

        sim_col_geo = pick_col(existing_geo_cols, ["simulation", "simulation_id"], table_name="lines_geo")
        line_col_geo = pick_col(existing_geo_cols, ["line", "name", "line_id"], required=False, table_name="lines_geo")

        # Only keep columns that exist in `lines_geo` (preserves ASSUME's native table schema!)
        if sim_col_geo != "simulation":
            geo_out.rename(columns={"simulation": sim_col_geo}, inplace=True)
        if line_col_geo and line_col_geo != "line":
            geo_out.rename(columns={"line": line_col_geo}, inplace=True)

        keep_cols = [c for c in geo_out.columns if c in existing_geo_cols]
        conn.execute(text(f'DELETE FROM lines_geo WHERE "{sim_col_geo}" = :s;'), {"s": sim_id})

    geo_out[keep_cols].to_sql("lines_geo", engine, if_exists="append", index=False)

    # 2. Auto-detect `market_dispatch` columns (fixes `start_time` vs `time` vs `datetime`!)
    with engine.connect() as conn:
        md_cols = get_table_columns(conn, "market_dispatch")
        if not md_cols:
            print("  [WARN] Table `market_dispatch` not found — skipping PyPSA flow sync.")
            return

        t_col = pick_col(md_cols, ["time", "datetime", "start_time", "delivery_time", "timestamp"], table_name="market_dispatch")
        m_col = pick_col(md_cols, ["market_id", "market"], table_name="market_dispatch")
        u_col = pick_col(md_cols, ["unit_id", "unit", "unit_name", "name"], table_name="market_dispatch")
        v_col = pick_col(md_cols, ["volume", "power", "dispatch", "accepted_volume"], table_name="market_dispatch")
        s_col = pick_col(md_cols, ["simulation", "simulation_id"], table_name="market_dispatch")

        disp = pd.read_sql(
            text(f"""
                SELECT "{t_col}" AS datetime,
                       "{m_col}" AS market_id,
                       "{u_col}" AS unit_id,
                       SUM("{v_col}") AS mw
                FROM market_dispatch
                WHERE "{s_col}" = :s AND "{m_col}" IN ('EOM', 'LTM', 'redispatch')
                GROUP BY "{t_col}", "{m_col}", "{u_col}"
                ORDER BY "{t_col}";
            """),
            conn,
            params={"s": sim_id},
        )

    if disp.empty:
        print("  [WARN] No rows found in market_dispatch — skipping PyPSA flow sync.")
        return

    # Aggregate net bus injection per hour (EOM + LTM + redispatch)
    disp["bus"] = disp["unit_id"].astype(str).map(unit_to_bus)
    disp = disp.dropna(subset=["bus"])
    if disp.empty:
        print("  [WARN] Could not match unit names in market_dispatch to buses.csv.")
        return

    bus_inj = disp.pivot_table(index="datetime", columns="bus", values="mw", aggfunc="sum", fill_value=0.0)
    snapshots = bus_inj.index

    # 3. Build PyPSA network and solve vectorized linear DC power flow (`n.lpf()`)
    n = pypsa.Network()
    n.set_snapshots(snapshots)
    for _, b in buses_df.iterrows():
        n.add("Bus", b["name"], v_nom=float(b["v_nom"]), x=float(b["x"]), y=float(b["y"]))
    for _, ln in lines_df.iterrows():
        n.add(
            "Line", ln["name"],
            bus0=ln["bus0"], bus1=ln["bus1"],
            s_nom=float(ln["s_nom"]), s_max_pu=float(ln["s_max_pu"]),
            r=float(ln["r"]), x=float(ln["x"]),
        )
    slack_bus = buses_df.iloc[0]["name"]
    for b_name in buses_df["name"]:
        series = bus_inj[b_name] if b_name in bus_inj.columns else pd.Series(0.0, index=snapshots)
        n.add(
            "Generator", f"net_{b_name}",
            bus=b_name,
            control="Slack" if b_name == slack_bus else "PQ",
            p_set=series,
        )

    n.lpf()

    # 4. Write exact hourly branch flows to `grid_flows` (matching existing column names!)
    flows_df = n.lines_t.p0.copy()
    flows_long = flows_df.reset_index().melt(id_vars="snapshot", var_name="line", value_name="flow")
    flows_long.rename(columns={"snapshot": "datetime"}, inplace=True)
    flows_long["simulation"] = sim_id
    flows_long["market_id"] = primary_market

    with engine.begin() as conn:
        gf_cols = get_table_columns(conn, "grid_flows")
        if not gf_cols:
            conn.execute(text("""
                CREATE TABLE grid_flows (
                    datetime TIMESTAMP WITH TIME ZONE,
                    simulation TEXT,
                    market_id TEXT,
                    line TEXT,
                    flow DOUBLE PRECISION
                );
            """))
            gf_cols = ["datetime", "simulation", "market_id", "line", "flow"]

        gf_t = pick_col(gf_cols, ["datetime", "time", "start_time"], table_name="grid_flows")
        gf_s = pick_col(gf_cols, ["simulation", "simulation_id"], table_name="grid_flows")
        gf_m = pick_col(gf_cols, ["market_id", "market"], required=False, table_name="grid_flows")
        gf_l = pick_col(gf_cols, ["line", "line_id", "name"], table_name="grid_flows")
        gf_f = pick_col(gf_cols, ["flow", "p0", "power", "volume"], table_name="grid_flows")

        out_df = flows_long.rename(columns={
            "datetime": gf_t,
            "simulation": gf_s,
            "line": gf_l,
            "flow": gf_f,
        })
        if gf_m and gf_m != "market_id":
            out_df.rename(columns={"market_id": gf_m}, inplace=True)

        keep_gf = [c for c in [gf_t, gf_s, gf_m, gf_l, gf_f] if c and c in gf_cols]

        if gf_m:
            conn.execute(
                text(f'DELETE FROM grid_flows WHERE "{gf_s}" = :s AND "{gf_m}" = :m;'),
                {"s": sim_id, "m": primary_market},
            )
        else:
            conn.execute(text(f'DELETE FROM grid_flows WHERE "{gf_s}" = :s;'), {"s": sim_id})

    out_df[keep_gf].to_sql("grid_flows", engine, if_exists="append", index=False, chunksize=5000)

    # 5. Print Top 5 Most Loaded Lines in Terminal
    limits = lines_df.set_index("name")["s_nom"] * lines_df.set_index("name")["s_max_pu"]
    peak_mw = flows_df.abs().max()
    peak_pct = (peak_mw / limits * 100.0).sort_values(ascending=False)
    print(f"  [OK]   Logged {len(out_df):,} hourly branch flow rows to `grid_flows` + PostGIS map ready.")
    print("  Top 5 Most Loaded Transmission Corridors (relative to s_max_pu cap):")
    for ln_name in peak_pct.head(5).index:
        print(f"    - {ln_name:32s}: {peak_mw[ln_name]:6.1f} MW / {limits[ln_name]:6.1f} MW ({peak_pct[ln_name]:5.1f}%)")


# ===========================================================================
# 3. POST-RUN TERMINAL SUMMARY (AUTO-DETECTS EXACT COLUMNS!)
# ===========================================================================
def print_run_summary(db_uri: str, sim_id: str, elapsed_sec: float):
    """Print clean price, volume, and market breakdown directly from TimescaleDB."""
    from sqlalchemy import create_engine, text

    engine = create_engine(db_uri)
    with engine.connect() as conn:
        mm_cols = get_table_columns(conn, "market_meta")
        md_cols = get_table_columns(conn, "market_dispatch")

        meta = pd.DataFrame()
        if mm_cols:
            mm_s = pick_col(mm_cols, ["simulation", "simulation_id"], table_name="market_meta")
            mm_m = pick_col(mm_cols, ["market_id", "market"], table_name="market_meta")
            mm_p = pick_col(mm_cols, ["price", "market_price", "clearing_price"], required=False, table_name="market_meta")
            if mm_p:
                meta = pd.read_sql(
                    text(f"""
                        SELECT "{mm_m}" AS market_id,
                               COUNT(*) AS meta_rows,
                               ROUND(AVG("{mm_p}")::numeric, 2) AS mean_price_ngn,
                               ROUND(MIN("{mm_p}")::numeric, 2) AS min_price_ngn,
                               ROUND(MAX("{mm_p}")::numeric, 2) AS max_price_ngn
                        FROM market_meta
                        WHERE "{mm_s}" = :s
                        GROUP BY "{mm_m}"
                        ORDER BY "{mm_m}";
                    """),
                    conn,
                    params={"s": sim_id},
                )

        vol = pd.DataFrame()
        if md_cols:
            md_s = pick_col(md_cols, ["simulation", "simulation_id"], table_name="market_dispatch")
            md_m = pick_col(md_cols, ["market_id", "market"], table_name="market_dispatch")
            md_t = pick_col(md_cols, ["time", "datetime", "start_time", "delivery_time", "timestamp"], table_name="market_dispatch")
            md_v = pick_col(md_cols, ["volume", "power", "dispatch", "accepted_volume"], table_name="market_dispatch")
            vol = pd.read_sql(
                text(f"""
                    SELECT market_id,
                           COUNT(DISTINCT t) AS cleared_hours,
                           ROUND(AVG(hr_gen)::numeric, 1) AS mean_cleared_mw
                    FROM (
                        SELECT "{md_m}" AS market_id,
                               "{md_t}" AS t,
                               SUM(CASE WHEN "{md_v}" > 0 THEN "{md_v}" ELSE 0 END) AS hr_gen
                        FROM market_dispatch
                        WHERE "{md_s}" = :s
                        GROUP BY "{md_m}", "{md_t}"
                    ) sub
                    GROUP BY market_id
                    ORDER BY market_id;
                """),
                conn,
                params={"s": sim_id},
            )

    print("\n" + "=" * 78)
    print(f"SIMULATION COMPLETE: {sim_id}  ({elapsed_sec:.1f} sec)")
    print("=" * 78)
    if not meta.empty and not vol.empty:
        summary = pd.merge(meta, vol, on="market_id", how="outer")
        print(summary.to_string(index=False))
    elif not meta.empty:
        print(meta.to_string(index=False))
    elif not vol.empty:
        print(vol.to_string(index=False))
    else:
        print("  (No rows found yet in market_meta/market_dispatch — check simulation ID.)")
    print("-" * 78)
    print("View in Grafana -> http://localhost:3000")
    print(f"  1. Select `simulation` = {sim_id}")
    print("  2. Click [ Set time filter to full simulation horizon ] to show all 30 days!")
    print("=" * 78 + "\n")



# ===========================================================================
# 3b. PRE-FLIGHT SCHEMA & LOADER VALIDATOR (`--validate`)
# ===========================================================================
def validate_sandbox(scenarios_root: Path, db_uri: str):
    """
    Fast pre-flight audit (~5-10 sec) that checks:
      1. Installed ASSUME unit constructors (`PowerPlant`, `Storage`, `Demand`)
         against our generated CSV headers using `inspect.signature`.
      2. Dry-loads representative combinations across ALL 8 scenarios, ALL 6
         market designs, and ALL 4 bidding strategies via `load_scenario_folder`
         (WITHOUT running `world.run()`) so any missing column or unknown
         strategy ID is caught immediately!
    """
    import inspect
    from assume import World
    from assume.scenario.loader_csv import load_scenario_folder

    print("\n" + "=" * 78)
    print("ML4PS LAB PRE-FLIGHT VALIDATOR — INSPECTING INSTALLED ASSUME SCHEMA")
    print("=" * 78)

    # 1. Inspect installed unit class signatures
    unit_mods = [
        ("PowerPlant", "assume.units.powerplant", "PowerPlant"),
        ("Storage",    "assume.units.storage",    "Storage"),
        ("Demand",     "assume.units.demand",     "Demand"),
    ]
    for label, mod_path, cls_name in unit_mods:
        try:
            mod = __import__(mod_path, fromlist=[cls_name])
            cls = getattr(mod, cls_name)
            sig = inspect.signature(cls.__init__)
            req = [
                p.name for p in sig.parameters.values()
                if p.name != "self"
                and p.default is inspect.Parameter.empty
                and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
            ]
            opt = [
                p.name for p in sig.parameters.values()
                if p.name != "self"
                and p.default is not inspect.Parameter.empty
                and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
            ]
            print(f"  [{label:10s}] required={req}")
            print(f"               optional={opt}")
        except Exception as exc:
            print(f"  [{label:10s}] could not inspect ({exc})")

    # 2. Dry-load test matrix covering ALL 8 scenarios, ALL 6 markets, ALL 4 bidding modes
    tests = [
        ("nigeria_no_re",      "eom_redispatch",       "naive"),
        ("nigeria_low_re",     "eom_only",             "naive"),
        ("nigeria_medium_re",  "eom_redispatch",       "heuristic_flex"),
        ("nigeria_medium_re",  "eom_pay_as_bid",       "adaptive_markup"),
        ("nigeria_medium_re",  "eom_only",             "rl_learning"),
        ("nigeria_high_re",    "nodal_lmp",            "naive"),
        ("nigeria_gas_crisis", "multi_market_ltm_eom", "naive"),
        ("case330_no_re",      "eom_redispatch",       "naive"),
        ("case330_medium_re",  "nodal_lmp",            "naive"),
        ("case330_medium_re",  "eom_redispatch",       "heuristic_flex"),
        ("case330_high_re_n1", "full_market_suite",    "naive"),
    ]

    print("\nDry-loading 11 representative combos (covers all 8 scenarios x 6 markets x 4 bidding modes):")
    failures = []
    for sc, mkt, bid in tests:
        folder = f"{sc}_{bid}"
        label = f"{sc:19s} | {mkt:20s} | {bid:15s}"
        try:
            world = World(database_uri=db_uri)
            if bid == "adaptive_markup":
                strat_cls = build_adaptive_markup_strategy()
                if hasattr(world, "bidding_strategies") and isinstance(world.bidding_strategies, dict):
                    world.bidding_strategies["nigeria_adaptive_markup"] = strat_cls
                try:
                    from assume.strategies import strategy_loader
                    for attr in ("BIDDING_STRATEGIES", "STRATEGY_DICT", "strategies"):
                        reg = getattr(strategy_loader, attr, None)
                        if isinstance(reg, dict):
                            reg["nigeria_adaptive_markup"] = strat_cls
                except Exception:
                    pass
            load_scenario_folder(
                world,
                inputs_path=str(scenarios_root),
                scenario=folder,
                study_case=mkt,
            )
            print(f"  [PASS] {label}")
        except Exception as exc:
            print(f"  [FAIL] {label} -> {type(exc).__name__}: {exc}")
            failures.append((label, f"{type(exc).__name__}: {exc}"))

    print("=" * 78)
    if not failures:
        print("ALL 11 MATRIX VALIDATION CHECKS PASSED! Safe to run any scenario in the lab.")
    else:
        print(f"{len(failures)} CHECK(S) FAILED — copy the output above to fix in one shot.")
    print("=" * 78 + "\n")
    sys.exit(0 if not failures else 1)

# ===========================================================================
# 4. RUNNER EXECUTION LOGIC
# ===========================================================================
def run_single(
    scenarios_root: Path,
    scenario: str,
    market: str,
    bidding: str,
    db_uri: str,
    post_only: bool = False,
    skip_existing: bool = False,
):
    """Execute one (scenario, market, bidding) combination in ASSUME."""
    folder_name = f"{scenario}_{bidding}"
    scen_dir = scenarios_root / folder_name
    if not scen_dir.exists():
        print(f"[ERROR] Scenario folder not found: {scen_dir}")
        print("        Run `python 01_build_ml4ps_sandbox.py` first!")
        sys.exit(1)

    sim_id = f"{scenario}_{bidding}_{market}"
    primary_mkt = "redispatch" if ("redispatch" in market or market in ("multi_market_ltm_eom", "full_market_suite")) else "EOM"

    if post_only or (skip_existing and simulation_exists_in_db(db_uri, sim_id)):
        if skip_existing and not post_only:
            print(f"\n[SKIP] `{sim_id}` already exists in TimescaleDB — refreshing Grafana sync & summary only.")
        sync_nodal_tables_for_grafana(db_uri, scen_dir, sim_id, primary_market=primary_mkt)
        print_run_summary(db_uri, sim_id, 0.0)
        return

    from assume import World
    from assume.scenario.loader_csv import load_scenario_folder

    print(f"\n>>> Starting ASSUME Simulation: {sim_id}")
    print(f"    Folder : {scen_dir}")
    print(f"    Market : {market} | Bidding: {bidding} | DB: {db_uri}")
    t0 = time.time()

    world = World(database_uri=db_uri)

    # Register our custom educational adaptive markup strategy on both ASSUME's
    # strategy registry and the World object so load_scenario_folder resolves it cleanly.
    if bidding == "adaptive_markup":
        strat_cls = build_adaptive_markup_strategy()
        if hasattr(world, "bidding_strategies") and isinstance(world.bidding_strategies, dict):
            world.bidding_strategies["nigeria_adaptive_markup"] = strat_cls
        elif hasattr(world, "register_bidding_strategy"):
            world.register_bidding_strategy("nigeria_adaptive_markup", strat_cls)
        try:
            from assume.strategies import strategy_loader
            for attr in ("BIDDING_STRATEGIES", "STRATEGY_DICT", "strategies"):
                reg = getattr(strategy_loader, attr, None)
                if isinstance(reg, dict):
                    reg["nigeria_adaptive_markup"] = strat_cls
        except Exception:
            pass

    load_scenario_folder(
        world,
        inputs_path=str(scenarios_root),
        scenario=folder_name,
        study_case=market,
    )

    sim_id = getattr(world, "simulation_id", None) or (
        world.scenario_data.get("simulation_id") if isinstance(getattr(world, "scenario_data", None), dict) else None
    ) or f"{folder_name}_{market}"

    # If RL learning_mode is enabled, invoke ASSUME's learning loop if available
    cfg = world.scenario_data.get("config", {}) if isinstance(getattr(world, "scenario_data", None), dict) else {}
    l_cfg = cfg.get("learning_config", {}) if isinstance(cfg, dict) else {}
    if l_cfg.get("learning_mode", False):
        try:
            from assume.reinforcement_learning.run_learning import run_learning
            run_learning(world)
        except ImportError:
            world.run()
    else:
        world.run()
    elapsed = time.time() - t0

    try:
        sync_nodal_tables_for_grafana(db_uri, scen_dir, sim_id, primary_market=primary_mkt)
    except Exception as exc:
        print(f"  [WARN] Nodal flow sync skipped/partial: {exc}")

    print_run_summary(db_uri, sim_id, elapsed)


def main():
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="ML4PS FUT Minna — ASSUME Lab Sandbox Runner")
    parser.add_argument("-s", "--scenario", choices=SCENARIOS, default="nigeria_medium_re", help="Scenario name")
    parser.add_argument("-m", "--market", choices=MARKETS, default="eom_redispatch", help="Market design study_case")
    parser.add_argument("-b", "--bidding", choices=BIDDING_MODES, default="naive", help="Bidding strategy preset")
    parser.add_argument("--scenarios-dir", default=str(script_dir / "scenarios"), help="Generated scenarios folder")
    parser.add_argument("--db-uri", default=DEFAULT_DB_URI, help="PostgreSQL/TimescaleDB connection URI")
    parser.add_argument("-p", "--post-only", action="store_true", help="Skip simulation; only refresh Grafana PyPSA flows & summary")
    parser.add_argument("--force", action="store_true", help="With --run-starter-pack, re-run even if already in TimescaleDB")
    parser.add_argument("--list", action="store_true", help="List all scenarios, markets, and bidding strategies")
    parser.add_argument("--validate", action="store_true", help="Fast pre-flight dry-load check across all scenarios, markets, and bidding modes")
    parser.add_argument("--run-starter-pack", action="store_true", help="Pre-populate 4 flagship scenarios on a new lab PC")
    args = parser.parse_args()

    if args.list:
        print("\n=== ML4PS LAB SANDBOX — AVAILABLE OPTIONS ===")
        print("\nScenarios (-s):")
        for s in SCENARIOS:
            print(f"  - {s}")
        print("\nMarket Designs (-m):")
        for m in MARKETS:
            print(f"  - {m}")
        print("\nBidding Strategies (-b):")
        for b in BIDDING_MODES:
            print(f"  - {b}")
        print("\nExample:")
        print("  python 02_run_ml4ps_sandbox.py -s case330_high_re_n1 -m full_market_suite -b naive\n")
        return

    scen_root = Path(args.scenarios_dir)

    if args.validate:
        validate_sandbox(scen_root, args.db_uri)
        return

    if args.run_starter_pack:
        starter_runs = [
            ("nigeria_no_re",      "eom_redispatch",    "naive"),
            ("nigeria_medium_re",  "eom_redispatch",    "heuristic_flex"),
            ("nigeria_high_re",    "eom_redispatch",    "naive"),
            ("case330_high_re_n1", "full_market_suite", "naive"),
        ]
        print(f"Running ML4PS Lab Starter Pack ({len(starter_runs)} flagship scenarios)...")
        for s, m, b in starter_runs:
            run_single(
                scen_root, s, m, b, args.db_uri,
                post_only=False,
                skip_existing=(not args.force),
            )
        return

    run_single(scen_root, args.scenario, args.market, args.bidding, args.db_uri, post_only=args.post_only)


if __name__ == "__main__":
    main()
