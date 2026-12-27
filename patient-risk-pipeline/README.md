# Patient risk pipeline

Predicts hospital readmission from raw clinical events, then serves the model through an API.

```bash
pip install -r requirements.txt
python train.py
uvicorn api:app
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{"age": 72, "emergency_365d": 3}'
```

1. `features.py` generates events for 6,000 synthetic patients, removes duplicates and impossible lab values, and builds 58 features over 30, 90 and 365 days.
2. `train.py` trains XGBoost and LightGBM, averages them, and compares them with logistic regression.
3. `api.py` serves predictions and rejects unknown feature names.

## Results on 1,500 held-out patients

| Model | AUC | Average precision |
|---|---|---|
| Logistic regression | **0.815** | **0.376** |
| XGBoost | 0.798 | 0.339 |
| LightGBM | 0.787 | 0.339 |
| Ensemble | 0.795 | 0.343 |

The simple baseline wins here. The synthetic risk formula is close to linear, so boosted trees have little extra structure to find. That is why the baseline is part of the training script: without it, the ensemble's score would look fine on its own.

`Dockerfile` and `k8s.yaml` package the API with health checks and resource limits. They are starting points and have not been deployed. This is a demo, not a medical tool.
