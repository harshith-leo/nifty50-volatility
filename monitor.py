import json
import os

import joblib
import numpy as np
import pandas as pd

from features import TICKERS, download, build_features

LOG_PATH = "data/predictions.csv"
COLS = ["date", "prob", "regime", "realized", "correct"]


def main():
    model = joblib.load("models/model.joblib")
    with open("models/metadata.json") as f:
        meta = json.load(f)

    nifty, vix, us, usvix = (download(t, period="2y") for t in TICKERS)
    X = build_features(nifty, vix, us, usvix).replace([np.inf, -np.inf], np.nan)

    # what actually happened (NaN while the next 5 days are still unknown)
    r = np.log(nifty["Close"]).diff()
    future_vol = r.rolling(5).std().shift(-5)
    known = future_vol.notna() & X["vol_20d"].notna()
    outcome = (future_vol > X["vol_20d"]).astype(float).where(known)
    outcome.index = outcome.index.strftime("%Y-%m-%d")

    os.makedirs("data", exist_ok=True)
    if os.path.exists(LOG_PATH):
        log = pd.read_csv(LOG_PATH, dtype={"date": str})
    else:
        log = pd.DataFrame(columns=COLS)

    # 1) log today's prediction (once per trading day)
    complete = X.dropna()
    if complete.empty:
        raise SystemExit("No complete feature row available")
    day = str(complete.index[-1].date())
    if day not in set(log["date"]):
        row = complete.iloc[-1]
        p = float(model.predict_proba([[float(row[n]) for n in meta["features"]]])[0][1])
        new = pd.DataFrame([{
            "date": day, "prob": round(p, 4),
            "regime": "HIGH" if p > 0.5 else "LOW",
            "realized": np.nan, "correct": np.nan,
        }])
        log = new if log.empty else pd.concat([log, new], ignore_index=True)
        print(f"Logged {day}: {p:.3f}")
    else:
        print(f"{day} already logged")

    # 2) fill in outcomes for predictions that are now 5+ trading days old
    for i, row in log.iterrows():
        if pd.isna(row["realized"]) and row["date"] in outcome.index:
            val = outcome.loc[row["date"]]
            if pd.notna(val):
                log.at[i, "realized"] = int(val)
                log.at[i, "correct"] = int((float(row["prob"]) > 0.5) == bool(val))

    log["realized"] = log["realized"].astype("Int64")
    log["correct"] = log["correct"].astype("Int64")
    log.to_csv(LOG_PATH, index=False)

    resolved = log["correct"].dropna()
    if len(resolved):
        print(f"Live accuracy: {resolved.mean():.3f} over {len(resolved)} resolved predictions")


if __name__ == "__main__":
    main()