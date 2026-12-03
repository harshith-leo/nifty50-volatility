import numpy as np
import pandas as pd
import yfinance as yf
from pathlib import Path


# Keep yfinance's SQLite cache inside the project, where the API process has
# write access.  The default Windows user-cache location can be unavailable in
# containers, services, and reloader subprocesses.
_YFINANCE_CACHE = Path(__file__).resolve().parent / ".cache" / "yfinance"
_YFINANCE_CACHE.mkdir(parents=True, exist_ok=True)
yf.set_tz_cache_location(str(_YFINANCE_CACHE))

TICKERS = ["^NSEI", "^INDIAVIX", "^GSPC", "^VIX"]


def download(ticker, start=None, period=None):
    kwargs = {"auto_adjust": True, "progress": False}
    if period:
        kwargs["period"] = period
    else:
        kwargs["start"] = start
    d = yf.download(ticker, **kwargs)
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    return d


def build_features(nifty, vix, us, usvix):
    r = np.log(nifty["Close"]).diff()
    X = pd.DataFrame(index=nifty.index)

    X["ret_1d"] = r
    X["ret_5d"] = r.rolling(5).sum()
    X["abs_ret_1d"] = r.abs()
    X["neg_days_10"] = (r < 0).rolling(10).sum()
    for w in (5, 10, 20, 60):
        X[f"vol_{w}d"] = r.rolling(w).std()
    X["vol_ratio"] = X["vol_5d"] / X["vol_20d"]
    X["vol_of_vol"] = X["vol_5d"].rolling(20).std()

    hl = np.log(nifty["High"] / nifty["Low"])
    X["range_1d"] = (nifty["High"] - nifty["Low"]) / nifty["Close"]
    X["range_5d"] = X["range_1d"].rolling(5).mean()
    X["parkinson_10d"] = np.sqrt((hl ** 2).rolling(10).mean() / (4 * np.log(2)))
    X["drawdown_60d"] = nifty["Close"] / nifty["Close"].rolling(60).max() - 1

    X["vix"] = vix["Close"].reindex(X.index).ffill()
    X["vix_chg_5d"] = X["vix"].pct_change(5)
    X["vix_z20"] = (X["vix"] - X["vix"].rolling(20).mean()) / X["vix"].rolling(20).std()
    X["vix_vs_rv"] = (X["vix"] / 100 / np.sqrt(252)) / X["vol_20d"]

    us_close = us["Close"].reindex(X.index).ffill()
    X["us_ret_1d"] = np.log(us_close).diff()
    X["us_ret_5d"] = np.log(us_close).diff(5)
    X["us_vix"] = usvix["Close"].reindex(X.index).ffill()
    return X
