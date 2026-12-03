import json, joblib, mlflow, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, cross_val_score
from sklearn.metrics import roc_auc_score, accuracy_score
from features import TICKERS, download, build_features
import os
from datetime import datetime, timezone

def make_dataset():
    nifty, vix, us, usvix = (download(t, start="2012-01-01") for t in TICKERS)
    X = build_features(nifty, vix, us, usvix)
    r = np.log(nifty["Close"]).diff()
    future_vol = r.rolling(5).std().shift(-5)
    y = (future_vol > X["vol_20d"]).astype(int)
    return X.assign(target=y).replace([np.inf, -np.inf], np.nan).dropna()

if __name__ == "__main__":
    data = make_dataset()
    FEATURES = [c for c in data.columns if c != "target"]
    split = int(len(data) * 0.8)
    train, test = data.iloc[:split - 5], data.iloc[split:]
    Xtr, ytr, Xte, yte = train[FEATURES], train["target"], test[FEATURES], test["target"]
    print(f"Features: {len(FEATURES)} | train {len(train)}, test {len(test)} | "
          f"majority-class accuracy: {max(yte.mean(), 1 - yte.mean()):.3f}")

    tscv = TimeSeriesSplit(n_splits=5)

    lr_search = GridSearchCV(
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        {"logisticregression__C": [0.01, 0.03, 0.1, 0.3, 1, 10]},
        cv=tscv, scoring="roc_auc").fit(Xtr, ytr)

    gb_search = GridSearchCV(
        HistGradientBoostingClassifier(random_state=42),
        {"max_depth": [2, 3], "learning_rate": [0.03, 0.05],
         "max_iter": [100, 200, 300], "min_samples_leaf": [20, 50],
         "l2_regularization": [0.0, 1.0]},
        cv=tscv, scoring="roc_auc", n_jobs=-1).fit(Xtr, ytr)

    ensemble = VotingClassifier(
        [("lr", lr_search.best_estimator_), ("gb", gb_search.best_estimator_)],
        voting="soft")
    ens_cv = cross_val_score(ensemble, Xtr, ytr, cv=tscv, scoring="roc_auc").mean()

    candidates = {
        "logreg": (lr_search.best_estimator_, lr_search.best_score_, lr_search.best_params_),
        "hist_gb": (gb_search.best_estimator_, gb_search.best_score_, gb_search.best_params_),
        "ensemble": (ensemble, ens_cv, {}),
    }

    mlflow.set_experiment("nifty-volatility")
    best = None
    for name, (model, cv_auc, params) in candidates.items():
        with mlflow.start_run(run_name=name):
            model.fit(Xtr, ytr)
            proba = model.predict_proba(Xte)[:, 1]
            auc = roc_auc_score(yte, proba)
            acc = accuracy_score(yte, proba > 0.5)
            mlflow.log_param("model", name)
            mlflow.log_params({k: str(v) for k, v in params.items()})
            mlflow.log_metrics({"cv_roc_auc": cv_auc, "test_roc_auc": auc, "test_accuracy": acc})
            print(f"{name:9s} CV AUC {cv_auc:.3f} | test AUC {auc:.3f} | test acc {acc:.3f}")
            if best is None or cv_auc > best[1]:      # choose by CV, never by test
                best = (name, cv_auc, auc, model)

        name, cv_auc, auc, model = best
    print(f"Selected: {name} (CV {cv_auc:.3f}, test {auc:.3f})")

    MIN_TEST_AUC = 0.65   # sanity floor
    MAX_CV_DROP = 0.02    # tolerance versus the current model

    old_cv = None
    if os.path.exists("models/metadata.json"):
        with open("models/metadata.json") as f:
            old_cv = json.load(f).get("cv_roc_auc")

    promote = auc >= MIN_TEST_AUC and (old_cv is None or cv_auc >= old_cv - MAX_CV_DROP)
    if promote:
        joblib.dump(model, "models/model.joblib")
        with open("models/metadata.json", "w") as f:
            json.dump({
                "features": FEATURES,
                "roc_auc": auc,
                "cv_roc_auc": cv_auc,
                "model": name,
                "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "data_end": str(data.index[-1].date()),
                "n_rows": len(data),
            }, f)
        print("PROMOTED: new model saved")
    else:
        print(f"NOT promoted (test AUC {auc:.3f}, new CV {cv_auc:.3f}, old CV {old_cv}). "
              "Keeping the existing model.")