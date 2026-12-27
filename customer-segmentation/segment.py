"""RFM features and K-means customer segments on synthetic transactions."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

# Hidden customer types used to generate the data: share, orders per year, average order, typical recency.
TYPES = {"loyal": (0.25, 22, 85, 12), "occasional": (0.45, 6, 45, 60), "lapsed": (0.30, 3, 40, 230)}


def make_transactions(n_customers=4000, seed=3):
    rng = np.random.default_rng(seed)
    kinds = rng.choice(list(TYPES), n_customers, p=[t[0] for t in TYPES.values()])
    frames = []
    for i, kind in enumerate(kinds):
        _, freq, spend, recency = TYPES[kind]
        n = 1 + rng.poisson(freq)
        last = min(rng.gamma(4, recency / 4), 364)
        days = last + rng.random(n) * (365 - last)
        days[0] = last
        frames.append(pd.DataFrame({"customer_id": i, "days_ago": days, "amount": rng.gamma(4, spend / 4, n)}))
    return pd.concat(frames, ignore_index=True), pd.Series(kinds, name="true_type")


def rfm(transactions):
    return transactions.groupby("customer_id").agg(
        recency=("days_ago", "min"), frequency=("amount", "size"), monetary=("amount", "sum"))


def cluster(table, k_range=range(2, 8), seed=0):
    """Pick the number of clusters by silhouette score, then fit."""
    X = StandardScaler().fit_transform(np.log1p(table))  # Log because all three columns are right-skewed.
    fits = {k: KMeans(k, n_init=10, random_state=seed).fit(X) for k in k_range}
    scores = {k: float(silhouette_score(X, m.labels_)) for k, m in fits.items()}
    best = max(scores, key=scores.get)
    return pd.Series(fits[best].labels_, index=table.index, name="segment"), scores


def plot(table, labels, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for (seg, rows), color in zip(table.groupby(labels), ["#1f4e8c", "#d9822b", "#3a8f6b", "#8a4f9e", "#b03a48", "#666666", "#c9a227"]):
        ax.scatter(rows.recency, rows.monetary, s=7, alpha=0.5, color=color, label=f"Segment {seg} ({len(rows):,})")
    ax.set(xlabel="Days since last order", ylabel="Spend in the last year ($, log scale)", yscale="log", title="Customer segments (synthetic data)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(markerscale=2.5, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=140)


if __name__ == "__main__":
    transactions, truth = make_transactions()
    table = rfm(transactions)
    labels, scores = cluster(table)
    print("silhouette by k:", {k: round(s, 3) for k, s in scores.items()})
    print("agreement with the hidden types (adjusted Rand):", round(adjusted_rand_score(truth, labels), 3))
    summary = table.groupby(labels).mean().round(1)
    print(summary.assign(customers=labels.value_counts()).to_string())
    plot(table, labels, Path(__file__).parent / "segments.png")
