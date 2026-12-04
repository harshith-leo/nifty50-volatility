# Nifty 50 Volatility Regime API

![tests](https://github.com/harshith-leo/nifty50-volatility/actions/workflows/tests.yml/badge.svg)

**Live dashboard:** [nifty50-volatility.onrender.com/dashboard](https://nifty50-volatility.onrender.com/dashboard)
**API docs:** [nifty50-volatility.onrender.com/docs](https://nifty50-volatility.onrender.com/docs)

*The free instance sleeps when idle, so the first request can take up to a minute.*

Predicts whether the next 5 trading days will be more volatile than the last 20,
using Nifty 50, India VIX, S&P 500 and US VIX data. The service retrains itself weekly,
logs its own predictions daily, and measures its live accuracy on the dashboard.

## Results (time-based hold-out)

| Metric | Value |
|---|---|
| CV ROC-AUC (TimeSeriesSplit) | 0.718 |
| Test ROC-AUC | 0.720 |
| Test accuracy | 0.658 |
| Majority-class baseline accuracy | 0.574 |

Figures are from the original training run. `/health` shows the current model's metrics and training date.

## How it works

```
Yahoo Finance --> features.py --> train.py (sklearn + MLflow) --> models/
                       |                                            |
                       +--------------> FastAPI <-------------------+
                                    /predict  /predict/latest  /dashboard
GitHub Actions: tests on push | weekly retrain + promotion gate | daily prediction log
Docker --> Render (auto-redeploy)
```

- **Model:** soft-voting ensemble of tuned logistic regression and gradient boosting, 21 features
  (realised volatility, range-based volatility, India VIX, global cues).
- **Validation:** time-ordered split with a gap, TimeSeriesSplit cross-validation, model chosen on CV
  score and never on the test set, compared against a majority-class baseline.
- **No training/serving skew:** `features.py` is shared by training, the API and the monitor.

## MLOps

- **CI:** pytest on every push (GitHub Actions). Data fetches are mocked, so tests run offline.
- **Weekly retraining** with a promotion gate: the new model replaces the live one only if
  test AUC >= 0.65 and CV AUC is within 0.02 of the current model. Promoted models are committed
  and Render redeploys automatically.
- **Live monitoring:** every weekday the service logs its prediction to `data/predictions.csv`.
  Once 5 trading days have passed, the outcome is filled in and the dashboard shows live accuracy.
- **Observability:** `/health` reports `trained_at` and `data_end`.
- **Experiment tracking:** MLflow runs for every candidate model.

## API

| Endpoint | Description |
|---|---|
| `GET /predict/latest` | Fetches current market data, builds the features, returns the regime and probability (cached for 1 hour) |
| `POST /predict` | Predict from your own `{"features": {...}}` (names from `GET /features`) |
| `GET /health` | Status, model metrics, training date, data date |
| `GET /dashboard` | Live dashboard |

## Run locally

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python train.py
python -m uvicorn api.main:app --port 8000
python -m pytest -v
```

Docker: `docker build -t nifty-vol .` then `docker run -p 8000:8000 nifty-vol`.

## Limitations

- Predicts the volatility regime, not price direction.
- Relies on unofficial Yahoo Finance data, which can rate-limit or block cloud servers;
  `/predict/latest` then returns a clear 503.
- Live accuracy is only meaningful after a few dozen resolved predictions, and consecutive
  predictions cover overlapping 5-day windows, so they are not independent samples.
- Free-tier hosting sleeps when idle.
- Educational project, not trading advice.