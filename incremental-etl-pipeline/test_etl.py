import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import source  # noqa: E402
from etl import Pipeline  # noqa: E402


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "source.db"
    source.create(path, n=5000, n_days=10)
    return path


def test_incremental_equals_full_reload(db, tmp_path):
    inc = Pipeline(db, tmp_path / "inc")
    inc.run()
    source.add_day(db, 2, n_new=300, n_changed=50)
    stats = inc.run()
    assert stats["read"] == 350
    full = Pipeline(db, tmp_path / "full")
    full.run()
    pd.testing.assert_frame_equal(inc.read(), full.read())


def test_nothing_new_reads_nothing(db, tmp_path):
    p = Pipeline(db, tmp_path / "t")
    p.run()
    assert p.run()["read"] == 0


def test_crash_is_retried_without_duplicates(db, tmp_path, monkeypatch):
    p = Pipeline(db, tmp_path / "t")
    real, calls = p.upsert, []

    def flaky(day, rows):
        calls.append(day)
        if len(calls) == 4:
            raise OSError("disk full")
        real(day, rows)

    monkeypatch.setattr(p, "upsert", flaky)
    with pytest.raises(OSError):
        p.run()
    assert p.watermark() == 0
    p.run()
    assert p.read().order_id.is_unique


def test_bad_rows_are_quarantined(db, tmp_path):
    p = Pipeline(db, tmp_path / "t")
    stats = p.run()
    assert stats["quarantined"] > 0
    assert stats["loaded"] + stats["quarantined"] == stats["read"]
    assert (p.read().amount > 0).all()
