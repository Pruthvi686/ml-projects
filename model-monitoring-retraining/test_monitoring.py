import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from monitor import psi  # noqa: E402
from pipeline import Registry, run  # noqa: E402


def test_psi_separates_same_from_shifted():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=5000)
    assert psi(ref, rng.normal(size=5000)) < 0.02
    assert psi(ref, rng.normal(1, 1, 5000)) > 0.2


def test_quiet_before_drift_then_recovers(tmp_path):
    h = run(tmp_path).set_index("week")
    assert (h.loc[1:4, "action"] == "ok").all()
    assert h.loc[5, "action"].startswith("promoted")
    assert h.loc[6, "auc"] > h.loc[5, "auc"] + 0.1
    assert Registry(tmp_path).live()["version"] >= 2
