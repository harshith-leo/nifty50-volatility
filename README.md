# Nifty 50 Volatility Regime API

![tests](https://github.com/harshith-leo/nifty50-volatility/actions/workflows/tests.yml/badge.svg)

**Live demo:** [nifty50-volatility.onrender.com/docs](https://nifty50-volatility.onrender.com/docs)
Predicts whether the next 5 trading days will be more volatile than the last 20,
using Nifty 50, India VIX and S&P 500 data from Yahoo Finance.

## Results
- CV ROC-AUC: 0.718, test ROC-AUC: 0.720
- Test accuracy: 0.658 (majority-class baseline: 0.574)

## Stack
Python, scikit-learn, MLflow, FastAPI, pytest, Docker

## Run
    pip install -r requirements.txt
    python train.py
    uvicorn api.main:app --reload

Open http://127.0.0.1:8000/docs

## Disclaimer
Educational project, not trading advice.