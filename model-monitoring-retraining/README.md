# Model monitoring and retraining

Watches a live model, detects when its data or accuracy changes, retrains it, and promotes the new version only if it is better.

```bash
pip install -r requirements.txt
python pipeline.py
```

- **Drift:** population stability index per feature, confirmed with a Kolmogorov-Smirnov test to avoid false alarms.
- **Performance:** alert when AUC drops more than 0.03 below the training baseline.
- **Promotion:** the old and new models are scored on the same rows, which the new model has not seen.
- **Registry:** numbered versions with an atomic pointer to the live one, so rolling back means changing one number.
- **Alerts:** printed, and sent to Slack if `SLACK_WEBHOOK_URL` is set.

## Result

The simulation changes the data in week 5.

| Week | Live version | AUC | Action |
|---|---|---|---|
| 4 | 1 | 0.869 | none |
| 5 | 1 | 0.560 | alert, retrain, promote v2 |
| 6 | 2 | 0.859 | none |

**Limitation:** the performance check assumes true outcomes arrive with each weekly batch. In practice they often arrive later, and the drift check is the earlier signal.
