"""Incremental ETL: read only changed rows, validate them, and upsert into daily partitions."""
import json
import shutil
import sqlite3
from pathlib import Path

import pandas as pd

COLUMNS = ["order_id", "customer_id", "amount", "status", "order_date", "updated_at"]
STATUSES = {"placed", "shipped", "returned"}


def validate(df):
    """Split a batch into good rows and quarantined rows with a reason."""
    reason = pd.Series("", index=df.index)
    reason[df.customer_id.isna()] += "missing customer; "
    reason[~(df.amount > 0)] += "amount not positive; "
    reason[~df.status.isin(STATUSES)] += "unknown status; "
    bad = reason != ""
    return df[~bad], df[bad].assign(reason=reason[bad])


class Pipeline:
    def __init__(self, source, target):
        self.source, self.target = Path(source), Path(target)
        self.state = self.target / "state.json"

    def watermark(self):
        return json.loads(self.state.read_text())["watermark"] if self.state.exists() else 0

    def extract(self, since):
        with sqlite3.connect(self.source) as db:
            return pd.read_sql("SELECT * FROM orders WHERE updated_at > ?", db, params=(since,))

    def upsert(self, day, rows):
        """Merge rows into one partition. Safe to repeat: the newest version of each order wins."""
        path = self.target / "orders" / f"order_date={day}" / "data.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            rows = pd.concat([pd.read_parquet(path), rows])
        rows = rows.sort_values("updated_at").drop_duplicates("order_id", keep="last")
        tmp = path.with_suffix(".tmp")
        rows.sort_values("order_id").to_parquet(tmp, index=False)
        tmp.replace(path)

    def run(self, full=False):
        if full and self.target.exists():
            shutil.rmtree(self.target)
        self.target.mkdir(parents=True, exist_ok=True)
        since = self.watermark()
        batch = self.extract(since)
        good, bad = validate(batch)
        days = 0
        for day, rows in good.groupby("order_date"):
            self.upsert(day, rows[COLUMNS])
            days += 1
        if len(bad):
            folder = self.target / "quarantine"
            folder.mkdir(exist_ok=True)
            bad.to_parquet(folder / f"after_{since}.parquet", index=False)
        # The watermark moves last, so a crash means the batch is read again, never skipped.
        if len(batch):
            tmp = self.state.with_suffix(".tmp")
            tmp.write_text(json.dumps({"watermark": int(batch.updated_at.max())}))
            tmp.replace(self.state)
        return {"read": len(batch), "loaded": len(good), "quarantined": len(bad), "partitions": days}

    def read(self):
        files = sorted((self.target / "orders").glob("*/data.parquet"))
        return pd.concat([pd.read_parquet(f) for f in files]).sort_values("order_id").reset_index(drop=True)
