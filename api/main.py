from fastapi.responses import FileResponse
import json
import joblib
import time
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from features import TICKERS, download, build_features


# --------------------------------------------------
# 1. INITIALIZE FASTAPI
# --------------------------------------------------

app = FastAPI(title="Nifty Volatility API")
@app.get("/dashboard", include_in_schema=False)
def dashboard():
    return FileResponse("static/dashboard.html")


# --------------------------------------------------
# 2. LOAD MODEL AND METADATA
# --------------------------------------------------

model = joblib.load("models/model.joblib")

with open("models/metadata.json") as f:
    meta = json.load(f)


# --------------------------------------------------
# 3. REQUEST EXAMPLE
# --------------------------------------------------

EXAMPLE = {
    name: 0.0
    for name in meta["features"]
}


class PredictRequest(BaseModel):
    features: dict[str, float]

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "features": EXAMPLE
                }
            ]
        }
    }


# --------------------------------------------------
# 4. ROOT ENDPOINT
# --------------------------------------------------

@app.get("/")
def root():
    return {
        "message": "Nifty Volatility API. See /docs"
    }


# --------------------------------------------------
# 5. HEALTH CHECK ENDPOINT
# --------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": meta.get("model"),
        "model_roc_auc": meta["roc_auc"],
        "n_features": len(meta["features"]),
        "trained_at": meta.get("trained_at"),
        "data_end": meta.get("data_end"),
    }


# --------------------------------------------------
# 6. FEATURES ENDPOINT
# --------------------------------------------------

@app.get("/features")
def features():
    return {
        "features": meta["features"]
    }


# --------------------------------------------------
# 7. MANUAL PREDICTION ENDPOINT
# --------------------------------------------------

@app.post("/predict")
def predict(req: PredictRequest):

    missing = [
        name
        for name in meta["features"]
        if name not in req.features
    ]

    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"Missing features: {missing}"
        )

    row = pd.DataFrame(
        [[req.features[name] for name in meta["features"]]],
        columns=meta["features"],
    )

    p = float(model.predict_proba(row)[0][1])

    return {
        "high_vol_probability": round(p, 4),
        "regime": "HIGH" if p > 0.5 else "LOW",
    }


# --------------------------------------------------
# 8. AUTOMATIC FEATURE FETCHING CACHE
# --------------------------------------------------

_cache = {
    "time": 0.0,
    "result": None
}

CACHE_SECONDS = 3600


# --------------------------------------------------
# 9. FETCH LATEST MARKET FEATURES
# --------------------------------------------------

def fetch_latest_features():

    nifty, vix, us, usvix = (
        download(t, period="1y")
        for t in TICKERS
    )

    X = build_features(
        nifty,
        vix,
        us,
        usvix
    )

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    if X.empty:
        raise ValueError(
            "no complete feature row available"
        )

    return X.iloc[-1], X.index[-1]


# --------------------------------------------------
# 10. AUTOMATIC LATEST PREDICTION ENDPOINT
# --------------------------------------------------

@app.get("/predict/latest")
def predict_latest():

    now = time.time()

    # Check whether cached prediction is available
    if (
        _cache["result"] is not None
        and now - _cache["time"] < CACHE_SECONDS
    ):
        return _cache["result"]

    # Fetch latest market data and build features
    try:
        row, as_of = fetch_latest_features()

    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=f"Could not fetch market data: {e}"
        )

    # Prepare features in the exact training order
    values = pd.DataFrame(
        [[float(row[name]) for name in meta["features"]]],
        columns=meta["features"],
    )

    # Generate prediction
    p = float(
        model.predict_proba(values)[0][1]
    )

    # Prepare API response
    result = {
        "as_of": str(as_of.date()),

        "high_vol_probability": round(p, 4),

        "regime": "HIGH" if p > 0.5 else "LOW",

        "features": {
            name: round(float(row[name]), 6)
            for name in meta["features"]
        }
    }

    # Save prediction in cache
    _cache["time"] = now
    _cache["result"] = result

    return result
