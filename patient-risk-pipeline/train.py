"""Train an XGBoost + LightGBM ensemble and report held-out results."""
import json
from pathlib import Path

import joblib
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from features import build_features, make_data

ARTIFACTS = Path(__file__).parent / "artifacts"


def predict(models, X):
    """Ensemble score: the plain average of both models' probabilities."""
    return sum(m.predict_proba(X)[:, 1] for m in models) / len(models)


def train(n_patients=6000, seed=7):
    patients, events = make_data(n_patients, seed)
    X = build_features(patients, events)
    y = patients.set_index("patient_id").readmitted.astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)

    shared = dict(n_estimators=250, learning_rate=0.03, subsample=0.8, colsample_bytree=0.6, random_state=seed, n_jobs=2)
    models = [
        XGBClassifier(max_depth=3, min_child_weight=5, **shared),
        LGBMClassifier(num_leaves=8, min_child_samples=30, subsample_freq=1, verbose=-1, **shared),
    ]
    for m in models:
        m.fit(X_tr, y_tr)
    baseline = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=2000)).fit(X_tr, y_tr)

    scores = {
        "logistic_baseline": baseline.predict_proba(X_te)[:, 1],
        "xgboost": models[0].predict_proba(X_te)[:, 1],
        "lightgbm": models[1].predict_proba(X_te)[:, 1],
        "ensemble": predict(models, X_te),
    }
    metrics = {
        name: {
            "auc": round(float(roc_auc_score(y_te, p)), 3),
            "average_precision": round(float(average_precision_score(y_te, p)), 3),
            "brier": round(float(brier_score_loss(y_te, p)), 3),
        }
        for name, p in scores.items()
    }
    return models, list(X.columns), metrics


if __name__ == "__main__":
    models, columns, metrics = train()
    ARTIFACTS.mkdir(exist_ok=True)
    joblib.dump({"models": models, "columns": columns}, ARTIFACTS / "model.joblib")
    (ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"{len(columns)} features")
    print(json.dumps(metrics, indent=2))
