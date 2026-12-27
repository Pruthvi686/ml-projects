import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from segment import cluster, make_transactions, rfm  # noqa: E402


def test_rfm_by_hand():
    t = pd.DataFrame({"customer_id": [1, 1, 2], "days_ago": [5, 40, 9], "amount": [10.0, 20.0, 7.0]})
    out = rfm(t)
    assert out.loc[1].tolist() == [5, 2, 30]
    assert out.loc[2].tolist() == [9, 1, 7]


def test_every_customer_gets_a_segment():
    t, _ = make_transactions(600)
    table = rfm(t)
    labels, scores = cluster(table)
    assert len(labels) == 600 and labels.notna().all()
    assert labels.nunique() == max(scores, key=scores.get)
