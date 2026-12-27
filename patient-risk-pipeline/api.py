"""Prediction API. Run train.py first, then: uvicorn api:app"""
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from train import predict

state = {}


@asynccontextmanager
async def lifespan(app):
    state.update(joblib.load(Path(__file__).parent / "artifacts" / "model.joblib"))
    yield


app = FastAPI(title="Patient risk demo", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "features": len(state["columns"])}


@app.post("/predict")
def score(features: dict[str, float]):
    unknown = sorted(set(features) - set(state["columns"]))
    if unknown:
        raise HTTPException(422, f"Unknown features: {unknown}")
    if "age" not in features:
        raise HTTPException(422, "age is required")
    row = pd.DataFrame([features]).reindex(columns=state["columns"]).astype(float)
    return {"risk": round(float(predict(state["models"], row)[0]), 4)}
