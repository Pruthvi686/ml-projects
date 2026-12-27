"""Data drift and performance checks for a deployed model."""
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score


def psi(reference, current, bins=10):
    """Population stability index using reference deciles. Above 0.2 usually means real drift."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))[1:-1]
    size = len(edges) + 1
    ref = np.bincount(np.searchsorted(edges, reference), minlength=size) / len(reference)
    cur = np.bincount(np.searchsorted(edges, current), minlength=size) / len(current)
    ref, cur = np.clip(ref, 1e-4, None), np.clip(cur, 1e-4, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


@dataclass
class Report:
    auc: float
    drifted: dict = field(default_factory=dict)
    alerts: list = field(default_factory=list)

    @property
    def healthy(self):
        return not self.alerts


def check(reference, batch, y, scores, baseline_auc, psi_limit=0.2, auc_drop=0.03):
    """Compare a scored, labelled batch with the training data."""
    report = Report(auc=float(roc_auc_score(y, scores)))
    for col in reference.columns:
        value = psi(reference[col].to_numpy(), batch[col].to_numpy())
        # PSI measures the size of the shift; KS guards against noise in small batches.
        if value > psi_limit and ks_2samp(reference[col], batch[col]).pvalue < 0.01:
            report.drifted[col] = round(value, 3)
    if report.drifted:
        report.alerts.append(f"data drift: {report.drifted}")
    if report.auc < baseline_auc - auc_drop:
        report.alerts.append(f"AUC fell from {baseline_auc:.3f} to {report.auc:.3f}")
    return report
