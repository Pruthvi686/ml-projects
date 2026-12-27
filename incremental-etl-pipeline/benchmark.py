"""Compare a full reload with an incremental run, and prove both give the same table."""
import tempfile
import time
from pathlib import Path

import pandas as pd

import source
from etl import Pipeline


def timed(fn):
    start = time.perf_counter()
    result = fn()
    return time.perf_counter() - start, result


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        db = folder / "source.db"
        source.create(db)
        incremental, full = Pipeline(db, folder / "incremental"), Pipeline(db, folder / "full")
        print("first load ", incremental.run())
        source.add_day(db, version=2)
        t_inc, stats = timed(incremental.run)
        print(f"incremental {t_inc:.2f}s", stats)
        t_full, stats = timed(lambda: full.run(full=True))
        print(f"full reload {t_full:.2f}s", stats)
        pd.testing.assert_frame_equal(incremental.read(), full.read())
        print(f"tables match; incremental was {t_full / t_inc:.1f}x faster")
