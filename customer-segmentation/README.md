# Customer segmentation

Groups customers by how recently, how often and how much they buy (RFM), using K-means.

```bash
pip install -r requirements.txt
python segment.py
```

![Customer segments](segments.png)

| Segment | Customers | Days since last order | Orders per year | Yearly spend |
|---|---|---|---|---|
| 0: infrequent | 2,924 | 128 | 5.7 | $247 |
| 1: loyal | 1,076 | 12 | 22.5 | $1,892 |

The number of clusters is chosen by silhouette score: 0.626 for two, 0.514 for three.

**What this shows:** the data was generated from three customer types, but the score prefers two, because "occasional" and "lapsed" customers overlap. Agreement with the hidden types is only 0.485 (adjusted Rand index). A team that wants a separate win-back campaign for lapsed customers might still choose three. The score is a guide, not the decision.
