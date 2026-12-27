"""Synthetic clinical events and the patient-level features built from them."""
import numpy as np
import pandas as pd

LABS = {"creatinine": (1.0, 0.3), "glucose": (105, 25), "hemoglobin": (13.5, 1.5), "sodium": (139, 3)}
WINDOWS = (30, 90, 365)


def make_data(n_patients=6000, seed=7):
    """Return (patients, events). Everything is randomly generated; no real patients."""
    rng = np.random.default_rng(seed)
    severity = rng.gamma(2.0, 0.5, n_patients)
    age = rng.integers(18, 92, n_patients)
    risk = -4.2 + 1.3 * severity + 0.025 * (age - 50) + 0.6 * (severity > 1.5) * (age > 65)
    patients = pd.DataFrame({
        "patient_id": np.arange(n_patients),
        "age": age,
        "readmitted": rng.random(n_patients) < 1 / (1 + np.exp(-risk)),
    })
    frames = []
    visits = rng.poisson(2 + 3 * severity)
    ids = np.repeat(patients.patient_id.to_numpy(), visits)
    frames.append(pd.DataFrame({
        "patient_id": ids,
        "kind": rng.choice(["outpatient", "emergency", "inpatient"], len(ids), p=[0.7, 0.2, 0.1]),
        "value": np.nan,
        "days_ago": rng.integers(0, 365, len(ids)),
    }))
    for lab, (mean, sd) in LABS.items():
        ids = np.repeat(patients.patient_id.to_numpy(), rng.poisson(3, n_patients))
        shift = (severity[ids] - 1) * sd * (-0.8 if lab in ("hemoglobin", "sodium") else 0.8)
        frames.append(pd.DataFrame({
            "patient_id": ids,
            "kind": lab,
            "value": rng.normal(mean + shift, sd),
            "days_ago": rng.integers(0, 365, len(ids)),
        }))
    events = pd.concat(frames, ignore_index=True)
    # Imitate messy source systems: duplicate rows and impossible lab values.
    events = pd.concat([events, events.sample(frac=0.02, random_state=seed)], ignore_index=True)
    bad = events.kind.isin(LABS) & (rng.random(len(events)) < 0.005)
    events.loc[bad, "value"] = -999
    return patients, events


def clean(events):
    events = events.drop_duplicates()
    return events[~(events.kind.isin(LABS) & (events.value <= 0))]


def build_features(patients, events):
    """One row per patient: visit counts and lab statistics over several time windows."""
    out = patients.set_index("patient_id")[["age"]].astype(float)
    events = clean(events)
    for days in WINDOWS:
        recent = events[events.days_ago < days]
        visits = recent[~recent.kind.isin(LABS)]
        counts = visits.groupby(["patient_id", "kind"]).size().unstack(fill_value=0)
        counts = counts.reindex(index=out.index, columns=["outpatient", "emergency", "inpatient"], fill_value=0)
        out = out.join(counts.add_suffix(f"_{days}d"))
        labs = recent[recent.kind.isin(LABS)]
        stats = labs.pivot_table(index="patient_id", columns="kind", values="value", aggfunc=["mean", "max", "min", "std"])
        stats.columns = [f"{lab}_{stat}_{days}d" for stat, lab in stats.columns]
        out = out.join(stats)
    return out  # Missing labs stay NaN; both boosters handle them natively.
