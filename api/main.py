import json
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Nifty Volatility API")

model = joblib.load("models/model.joblib")
with open("models/metadata.json") as f:
    meta = json.load(f)


EXAMPLE = {name: 0.0 for name in meta["features"]}


class PredictRequest(BaseModel):
    features: dict[str, float]

    model_config = {"json_schema_extra": {"examples": [{"features": EXAMPLE}]}}


@app.get("/")
def root():
    return {"message": "Nifty Volatility API. See /docs"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": meta.get("model"),
        "model_roc_auc": meta["roc_auc"],
        "n_features": len(meta["features"]),
    }


@app.get("/features")
def features():
    return {"features": meta["features"]}


@app.post("/predict")
def predict(req: PredictRequest):
    missing = [name for name in meta["features"] if name not in req.features]
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing features: {missing}")

    row = [[req.features[name] for name in meta["features"]]]
    p = float(model.predict_proba(row)[0][1])
    return {
        "high_vol_probability": round(p, 4),
        "regime": "HIGH" if p > 0.5 else "LOW",
    }