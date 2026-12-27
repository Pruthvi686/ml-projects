"""Synthetic order database used as the source system."""
import sqlite3

import numpy as np
import pandas as pd


def rows(ids, version, rng, days):
    n = len(ids)
    return pd.DataFrame({
        "order_id": ids,
        "customer_id": np.where(rng.random(n) < 0.002, np.nan, rng.integers(1, 20000, n)),
        "amount": np.where(rng.random(n) < 0.002, -1, rng.gamma(2, 40, n).round(2)),
        "status": rng.choice(["placed", "shipped", "returned"], n, p=[0.3, 0.6, 0.1]),
        "order_date": days,
        "updated_at": version,
    })


def create(path, n=500_000, n_days=90, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2026-01-01", periods=n_days).strftime("%Y-%m-%d").to_numpy()
    df = rows(np.arange(n), 1, rng, dates[np.arange(n) * n_days // n])
    with sqlite3.connect(path) as db:
        df.to_sql("orders", db, index=False)
        db.execute("CREATE UNIQUE INDEX pk ON orders(order_id)")
        db.execute("CREATE INDEX changed ON orders(updated_at)")


def add_day(path, version, n_new=5000, n_changed=500, seed=1):
    """One new day of orders, plus status changes to orders from the last week."""
    rng = np.random.default_rng(seed + version)
    with sqlite3.connect(path) as db:
        top, last = db.execute("SELECT MAX(order_id), MAX(order_date) FROM orders").fetchone()
        day = (pd.Timestamp(last) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        week_ago = (pd.Timestamp(last) - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
        recent = [r[0] for r in db.execute("SELECT order_id FROM orders WHERE order_date > ?", (week_ago,))]
        changed = rng.choice(recent, n_changed, replace=False)
        db.executemany("UPDATE orders SET status='returned', updated_at=? WHERE order_id=?", [(version, int(i)) for i in changed])
        rows(np.arange(top + 1, top + 1 + n_new), version, rng, day).to_sql("orders", db, index=False, if_exists="append")
