"""Simulate weekly batches, detect problems, retrain, and promote only a better model."""
import json
import os
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from monitor import check

FEATURES = ["amount", "tenure", "usage", "tickets"]


def make_batch(n, rng, week=0, drift_from=5):
    """From week `drift_from` on, inputs shift and the input-outcome relationship changes."""
    drifted = week >= drift_from
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=FEATURES)
    if drifted:
        X["usage"] += 1.2
    weights = [0.9, -0.8, -1.3, 1.0] if drifted else [0.9, -0.8, 1.3, 1.0]
    logits = X.to_numpy() @ weights - 0.5
    return X, (rng.random(n) < 1 / (1 + np.exp(-logits))).astype(int)


class Registry:
    """Small file-based model registry: numbered versions plus a pointer to the live one."""

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def register(self, model, reference, auc):
        version = len(list(self.root.glob("v*.joblib"))) + 1
        joblib.dump({"model": model, "reference": reference, "auc": auc, "version": version}, self.root / f"v{version}.joblib")
        return version

    def promote(self, version):
        tmp = self.root / "live.tmp"
        tmp.write_text(str(version))
        tmp.replace(self.root / "live")  # Atomic, so readers never see a half-written pointer.

    def live(self):
        return joblib.load(self.root / f"v{(self.root / 'live').read_text()}.joblib")


def fit(X, y):
    X_tr, X_ho, y_tr, y_ho = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    model = HistGradientBoostingClassifier(max_iter=80, learning_rate=0.08, max_depth=3, random_state=0).fit(X_tr, y_tr)
    return model, X_tr, X_ho, y_ho, float(roc_auc_score(y_ho, model.predict_proba(X_ho)[:, 1]))


def notify(text):
    """Print, and also post to Slack when SLACK_WEBHOOK_URL is set."""
    print(text)
    url = os.getenv("SLACK_WEBHOOK_URL")
    if url:
        req = urllib.request.Request(url, json.dumps({"text": text}).encode(), {"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=10)


def run(registry_dir="registry", weeks=10, batch_size=3000, seed=1):
    rng = np.random.default_rng(seed)
    registry = Registry(registry_dir)
    X, y = make_batch(8000, rng)
    model, reference, *_, auc = fit(X, y)
    registry.promote(registry.register(model, reference, auc))
    history = []
    for week in range(1, weeks + 1):
        live = registry.live()
        X, y = make_batch(batch_size, rng, week)
        report = check(live["reference"], X, y, live["model"].predict_proba(X)[:, 1], live["auc"])
        row = {"week": week, "version": live["version"], "auc": round(report.auc, 3), "action": "ok"}
        if not report.healthy:
            notify(f"week {week}: " + "; ".join(report.alerts))
            challenger, reference, X_ho, y_ho, new_auc = fit(X, y)
            # Both models are judged on rows the challenger never trained on.
            live_auc = roc_auc_score(y_ho, live["model"].predict_proba(X_ho)[:, 1])
            version = registry.register(challenger, reference, new_auc)
            if new_auc > live_auc + 0.005:
                registry.promote(version)
                row["action"] = f"promoted v{version}"
            else:
                row["action"] = f"kept v{live['version']}"
        history.append(row)
    return pd.DataFrame(history)


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        print(run(folder).to_string(index=False))
