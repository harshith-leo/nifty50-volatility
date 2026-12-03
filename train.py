import json, joblib, mlflow, numpy as np, pandas as pd, yfinance as yf
from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, cross_val_score
from sklearn.metrics import roc_auc_score, accuracy_score


def download(ticker):
    d = yf.download(ticker, start="2012-01-01", auto_adjust=True, progress=False)
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    return d


def make_dataset():
    nifty, vix, us, usvix = (download(t) for t in ["^NSEI", "^INDIAVIX", "^GSPC", "^VIX"])
    r = np.log(nifty["Close"]).diff()
    X = pd.DataFrame(index=nifty.index)

    # returns and realised volatility
    X["ret_1d"] = r
    X["ret_5d"] = r.rolling(5).sum()
    X["abs_ret_1d"] = r.abs()
    X["neg_days_10"] = (r < 0).rolling(10).sum()
    for w in (5, 10, 20, 60):
        X[f"vol_{w}d"] = r.rolling(w).std()
    X["vol_ratio"] = X["vol_5d"] / X["vol_20d"]
    X["vol_of_vol"] = X["vol_5d"].rolling(20).std()

    # range-based volatility
    hl = np.log(nifty["High"] / nifty["Low"])
    X["range_1d"] = (nifty["High"] - nifty["Low"]) / nifty["Close"]
    X["range_5d"] = X["range_1d"].rolling(5).mean()
    X["parkinson_10d"] = np.sqrt((hl ** 2).rolling(10).mean() / (4 * np.log(2)))
    X["drawdown_60d"] = nifty["Close"] / nifty["Close"].rolling(60).max() - 1

    # implied volatility (India VIX)
    X["vix"] = vix["Close"].reindex(X.index).ffill()
    X["vix_chg_5d"] = X["vix"].pct_change(5)
    X["vix_z20"] = (X["vix"] - X["vix"].rolling(20).mean()) / X["vix"].rolling(20).std()
    X["vix_vs_rv"] = (X["vix"] / 100 / np.sqrt(252)) / X["vol_20d"]

    # global cues (US close is known before the next Indian open)
    us_close = us["Close"].reindex(X.index).ffill()
    X["us_ret_1d"] = np.log(us_close).diff()
    X["us_ret_5d"] = np.log(us_close).diff(5)
    X["us_vix"] = usvix["Close"].reindex(X.index).ffill()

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
    joblib.dump(model, "models/model.joblib")
    json.dump({"features": FEATURES, "roc_auc": auc, "cv_roc_auc": cv_auc, "model": name},
              open("models/metadata.json", "w"))