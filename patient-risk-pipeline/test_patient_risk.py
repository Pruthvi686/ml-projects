import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from features import LABS, build_features, clean, make_data  # noqa: E402


def test_clean_removes_duplicates_and_bad_labs():
    _, events = make_data(300)
    cleaned = clean(events)
    assert not cleaned.duplicated().any()
    assert (cleaned[cleaned.kind.isin(LABS)].value > 0).all()


def test_one_row_per_patient_and_no_label_leak():
    patients, events = make_data(300)
    X = build_features(patients, events)
    assert len(X) == 300
    assert "readmitted" not in X.columns


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    subprocess.run([sys.executable, "train.py"], cwd=HERE, check=True)
    from api import app
    with TestClient(app) as c:
        yield c


def test_api(client):
    assert client.get("/health").json()["status"] == "ok"
    low = client.post("/predict", json={"age": 30, "emergency_365d": 0, "creatinine_mean_365d": 0.8}).json()["risk"]
    high = client.post("/predict", json={"age": 85, "emergency_365d": 6, "creatinine_mean_365d": 1.9}).json()["risk"]
    assert 0 <= low < high <= 1
    assert client.post("/predict", json={"age": 50, "typo": 1}).status_code == 422
