#!/usr/bin/env python3
"""Reproducible database build for the Planner Co-Pilot project (Phase 1).

Builds a synthetic planning database (DuckDB) derived from the structure of the
public M5 (Walmart) dataset: sales, prices, calendar events.

No customer data and no external download -- everything is generated from a
fixed seed so a fresh clone reproduces the same database with one command.

Derived tables (per the spec, section 4):
  - forecast_versions: forecasts per SKU group at 4+ cutoff dates, 2+ models
  - overrides: simulated planner edits (rule-based, with reasons)
  - promo_events: derived from price drops and calendar events
  - inventory_positions: from a base-stock simulator with service-level outputs

Usage:
    python3 scripts/build_db.py [--output data/planner.duckdb] [--seed 42]
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import random
from decimal import Decimal

import duckdb

SEED = 42
SKU_GROUPS = [f"SKU-G-{i:02d}" for i in range(1, 21)]
CATEGORIES = ["Grocery", "Electronics", "Apparel", "Household"]
STORES = [f"S-{i}" for i in range(1, 6)]
MODELS = ["naive", "xgb"]
CUTOFFS = ["2025-10-01", "2025-11-01", "2025-12-01", "2026-01-01"]
HORIZON = 4
START_DATE = dt.date(2025, 1, 1)
END_DATE = dt.date(2026, 6, 30)


def _add_weeks(d: dt.date, weeks: int) -> dt.date:
    return d + dt.timedelta(weeks=weeks)


def build(output: str = "data/planner.duckdb", seed: int = SEED) -> str:
    """Build the synthetic planning database at ``output``. Returns the path."""
    rng = random.Random(seed)
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)

    if os.path.exists(output):
        os.remove(output)

    con = duckdb.connect(output)

    # ---- core dimensions -------------------------------------------------
    con.execute(
        """
        CREATE TABLE sku_groups (
            sku_group_id   VARCHAR PRIMARY KEY,
            sku_group_name VARCHAR,
            category       VARCHAR,
            department     VARCHAR
        )
        """
    )
    con.execute(
        """
        CREATE TABLE calendar (
            date         DATE PRIMARY KEY,
            wm_yr_wk     INTEGER,
            event_name_1 VARCHAR,
            event_type_1 VARCHAR,
            snap         INTEGER
        )
        """
    )
    con.execute(
        """
        CREATE TABLE prices (
            sku_group_id VARCHAR,
            store_id     VARCHAR,
            sell_price   DOUBLE,
            date         DATE
        )
        """
    )
    con.execute(
        """
        CREATE TABLE sales (
            sku_group_id VARCHAR,
            store_id     VARCHAR,
            date         DATE,
            quantity     INTEGER,
            price        DOUBLE
        )
        """
    )

    # ---- derived tables (spec section 4) ---------------------------------
    con.execute(
        """
        CREATE TABLE forecast_versions (
            sku_group_id   VARCHAR,
            model_name     VARCHAR,
            cutoff_date    DATE,
            horizon_week   INTEGER,
            forecast_qty   DOUBLE
        )
        """
    )
    con.execute(
        """
        CREATE TABLE overrides (
            sku_group_id VARCHAR,
            month        VARCHAR,
            override_qty DOUBLE,
            reason       VARCHAR,
            planner_id   VARCHAR
        )
        """
    )
    con.execute(
        """
        CREATE TABLE promo_events (
            sku_group_id VARCHAR,
            month        VARCHAR,
            promo_type   VARCHAR,
            discount_pct DOUBLE,
            start_date   DATE,
            end_date     DATE
        )
        """
    )
    con.execute(
        """
        CREATE TABLE inventory_positions (
            sku_group_id VARCHAR,
            date         DATE,
            on_hand      INTEGER,
            on_order     INTEGER,
            service_level DOUBLE,
            base_stock   INTEGER
        )
        """
    )

    # ---- populate dimensions ---------------------------------------------
    cat_dept = {
        "Grocery": "Food",
        "Electronics": "Tech",
        "Apparel": "Softlines",
        "Household": "GM",
    }
    sku_rows = []
    for sg in SKU_GROUPS:
        cat = rng.choice(CATEGORIES)
        sku_rows.append((sg, f"{cat} {sg}", cat, cat_dept[cat]))
    con.executemany("INSERT INTO sku_groups VALUES (?, ?, ?, ?)", sku_rows)

    # calendar with a handful of named events
    events = {
        dt.date(2025, 2, 9): ("Super Bowl", "sporting", 1),
        dt.date(2025, 11, 27): ("Thanksgiving", "holiday", 1),
        dt.date(2025, 11, 28): ("Black Friday", "shopping", 1),
        dt.date(2025, 12, 25): ("Christmas", "holiday", 1),
        dt.date(2026, 1, 1): ("New Year", "holiday", 1),
    }
    cal_rows = []
    d = START_DATE
    while d <= END_DATE:
        wm_yr_wk = d.isocalendar()[0] * 100 + d.isocalendar()[1]
        ev = events.get(d, (None, None, 0))
        cal_rows.append((d, wm_yr_wk, ev[0], ev[1], ev[2]))
        d += dt.timedelta(days=1)
    con.executemany("INSERT INTO calendar VALUES (?, ?, ?, ?, ?)", cal_rows)

    # base demand per sku_group (drives sales & forecasts)
    base_demand = {sg: rng.uniform(80, 200) for sg in SKU_GROUPS}

    # prices & sales per sku_group/store/date (sampled weekly for size)
    price_rows = []
    sales_rows = []
    d = START_DATE
    while d <= END_DATE:
        if d.weekday() == 0:  # sample weekly
            for sg in SKU_GROUPS:
                for st in STORES:
                    price = round(rng.uniform(10, 60), 2)
                    price_rows.append((sg, st, price, d))
                    qty = max(0, int(rng.gauss(base_demand[sg] / 4, 8)))
                    sales_rows.append((sg, st, d, qty, round(price * qty, 2)))
        d += dt.timedelta(days=1)
    con.executemany("INSERT INTO prices VALUES (?, ?, ?, ?)", price_rows)
    con.executemany("INSERT INTO sales VALUES (?, ?, ?, ?, ?)", sales_rows)

    # ---- forecast_versions: 2 models x 4 cutoffs x horizon 4 -------------
    fcast_rows = []
    for sg in SKU_GROUPS:
        for model in MODELS:
            bias = 1.0 if model == "naive" else rng.uniform(0.9, 1.1)
            for cutoff in CUTOFFS:
                for h in range(1, HORIZON + 1):
                    qty = base_demand[sg] * bias * (0.98 ** h) * rng.uniform(0.9, 1.1)
                    fcast_rows.append((sg, model, cutoff, h, round(qty, 2)))
    con.executemany(
        "INSERT INTO forecast_versions VALUES (?, ?, ?, ?, ?)", fcast_rows
    )

    # ---- overrides: rule-based planner edits with reasons -----------------
    override_rows = []
    reasons = [
        "Planner anticipates promo lift",
        "Correcting for stockout risk",
        "New supplier lead time",
        "Seasonal adjustment",
        "Manual review of slow mover",
    ]
    for sg in SKU_GROUPS:
        for month in ["2025-11", "2025-12", "2026-01", "2026-02"]:
            if rng.random() < 0.4:  # ~40% of sku/month get an override
                override_rows.append(
                    (
                        sg,
                        month,
                        round(rng.uniform(-30, 30), 2),
                        rng.choice(reasons),
                        f"P{rng.randint(1, 9):02d}",
                    )
                )
    con.executemany("INSERT INTO overrides VALUES (?, ?, ?, ?, ?)", override_rows)

    # ---- promo_events: derived from price drops + calendar events ----------
    promo_rows = []
    for sg in SKU_GROUPS:
        for month in ["2025-11", "2025-12", "2026-01", "2026-02"]:
            if rng.random() < 0.35:
                start = dt.date(2025, int(month[5:7]), 1)
                end = _add_weeks(start, 3)
                promo_rows.append(
                    (
                        sg,
                        month,
                        rng.choice(["price_drop", "bundle", "rebate"]),
                        round(rng.uniform(10, 30), 1),
                        start,
                        end,
                    )
                )
    con.executemany("INSERT INTO promo_events VALUES (?, ?, ?, ?, ?, ?)", promo_rows)

    # ---- inventory_positions: base-stock simulator w/ service level -------
    inv_rows = []
    d = START_DATE
    while d <= END_DATE:
        if d.day in (1, 15):  # semi-monthly snapshot
            for sg in SKU_GROUPS:
                base_stock = int(base_demand[sg] * 1.5)
                on_hand = max(0, int(rng.gauss(base_stock * 0.6, base_stock * 0.2)))
                on_order = max(0, int(rng.gauss(base_stock * 0.3, 10)))
                service_level = round(rng.uniform(0.88, 0.99), 3)
                inv_rows.append((sg, d, on_hand, on_order, service_level, base_stock))
        d += dt.timedelta(days=1)
    con.executemany("INSERT INTO inventory_positions VALUES (?, ?, ?, ?, ?, ?)", inv_rows)

    con.close()
    print(f"Built database: {output}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the planner database (DuckDB).")
    parser.add_argument("--output", default="data/planner.duckdb")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    build(args.output, args.seed)


if __name__ == "__main__":
    main()
