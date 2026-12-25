# 🛡️ IEEE-CIS Fraud Detection System

Real-time e-commerce transaction fraud scoring microservice built on the
[IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection)
dataset. Ships a **Platt-calibrated XGBoost** classifier behind a vectorized
**FastAPI** REST API with native **TreeSHAP** explainability, a **Streamlit**
single/batch control panel, and **Docker Compose** deployment.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│  Streamlit Dashboard (:8501)                                    │
│  • Single Tx Simulator (nullable fields + custom email domains) │
│  • Synchronized Risk Gauge        • TreeSHAP Log-Odds Chart     │
│  • Batch CSV Upload & Export      • Session History Table       │
└───────────────┬─────────────────────────────────────────────────┘
                │ HTTP (JSON)
┌───────────────▼─────────────────────────────────────────────────┐
│  FastAPI API (:8000)                                            │
│  GET  /health              — readiness (503 if model unloaded)  │
│  POST /predict             — single transaction scoring         │
│  POST /predict/batch       — vectorized batch (up to 1,000)     │
│  • Native C++ TreeSHAP (pred_contribs=True, zero pickle risk)   │
│  • Constant-time API-key auth (FRAUD_API_KEY)                   │
└───────────────┬─────────────────────────────────────────────────┘
                │
┌───────────────▼─────────────────────────────────────────────────┐
│  ML Pipeline                                                    │
│  src/features/build_features.py   — 12 raw → 33 model features │
│  src/models/train.py              — 70/15/15 split + Platt cal. │
│  models/xgb_fraud.json            — trained XGBoost booster     │
│  models/metadata.json             — mappings, stats, cal., AUC  │
└─────────────────────────────────────────────────────────────────┘
```


> The trained model and `metadata.json` are not included because they are derived
> from Kaggle competition data. The metrics below come from the real model.

---

## Quick Start

### Prerequisites

- Python 3.12+
- IEEE-CIS dataset files in `data/` (download from
  [Kaggle](https://www.kaggle.com/c/ieee-fraud-detection/data)):
  - `train_transaction.csv`
  - `train_identity.csv`

### Local Setup

```bash
# 1. Install dependencies (or editable package)
pip install -r requirements.txt
pip install -e .

# 2. Train & calibrate the model
python -m src.models.train

# No Kaggle data? Create a demo model from random data instead of step 2
# (enough to run the tests, API, and Docker; its predictions are meaningless)
python -m src.models.make_demo_model

# 3. (Optional) Train with Optuna PR-AUC hyper-parameter tuning (requires optuna)
python -m src.models.train --tune

# 4. (Optional) Run rolling temporal backtests
python -m src.models.train --backtest

# 4. Start the API
uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload

# 5. Start the dashboard (separate terminal)
streamlit run app/dashboard.py
```

### Docker

```bash
# Build and start both services
docker compose up --build -d

# API:       http://localhost:8000
# Dashboard: http://localhost:8501
# Docs:      http://localhost:8000/docs
```

---

## Configuration

All settings are controlled via **environment variables** (see
[`.env.example`](.env.example)):

| Variable | Default | Description |
|----------|---------|-------------|
| `FRAUD_API_KEY` | *(empty — auth disabled)* | API key for `/predict` endpoints (`X-API-Key` header) |
| `RISK_HIGH_THRESHOLD` | `0.60` | Minimum probability cutoff for `HIGH` risk (`max(RISK_HIGH_THRESHOLD, decision_threshold)`) |
| `EARLY_STOPPING_ROUNDS` | `50` | XGBoost early-stopping patience (`aucpr`) |
| `TRAIN_SPLIT_RATIO` | `0.70` | Temporal training slice ratio |
| `VAL_SPLIT_RATIO` | `0.15` | Temporal validation slice ratio (early stopping, calibration, threshold) |
| `DATA_DIR` | `./data` | Path to IEEE-CIS CSV files |
| `MODEL_DIR` | `./models` | Path to model artifacts |
| `API_URL` | `http://localhost:8000` | Backend URL (used by dashboard) |
| `CORS_ALLOWED_ORIGINS` | `http://localhost:8501,http://127.0.0.1:8501` | Allowed dashboard origins |
| `RATE_LIMIT_REQUESTS` | `60` | Requests per IP in the rate-limit window |
| `RATE_LIMIT_WINDOW_SECONDS` | `60` | Rate-limit window duration |
| `BOOTSTRAP_SAMPLES` | `200` | Holdout bootstrap resamples for metric confidence intervals |

### Enabling Authentication

Docker Compose requires `FRAUD_API_KEY` in `.env` before startup.

```bash
export FRAUD_API_KEY="my-secret-key-123"

curl -X POST http://localhost:8000/predict \
  -H "X-API-Key: my-secret-key-123" \
  -H "Content-Type: application/json" \
  -d '{"TransactionAmt": 150, "TransactionDT": 86400, "ProductCD": "W", "card1": 13926}'
```

---

## API Reference

### `GET /health`

Returns HTTP `200` with service readiness, validation/holdout metrics, and active thresholds—or HTTP `503` if model artifacts are unavailable.

### `POST /predict`

Score a single transaction. Add `?explain=false` to skip TreeSHAP computation.
`TransactionDT` must be seconds on the IEEE-CIS dataset-relative reference
timeline; it is not a Unix timestamp or a local calendar time. The derived
hour/day features are relative cycles, not actual clock hours or weekdays.
The `has_device_type` model feature indicates only whether `DeviceType` is
known; it does not assert that a full identity record is present.

```json
{
  "TransactionAmt": 499.95,
  "TransactionDT": 442800,
  "ProductCD": "C",
  "card1": 13926,
  "card4": "visa",
  "card6": "credit",
  "addr1": 315.0,
  "P_emaildomain": "anonymous.com",
  "DeviceType": "mobile",
  "C1": 8.0,
  "C13": 24.0,
  "D1": 0.0
}
```

**Response:**

```json
{
  "fraud_probability": 0.1038,
  "decision_threshold": 0.2098,
  "is_flagged": false,
  "risk_level": "LOW",
  "base_value": -3.1746,
  "shap_unit": "log_odds",
  "shap_attributions": { "DeviceType": 0.5878, "C1": 0.5742, "..." : "..." }
}
```

> `base_value + sum(shap_attributions.values())` equals the calibrated log-odds `logit(fraud_probability)`.

### `POST /predict/batch`

Score up to 1,000 transactions in a single vectorized pass (~111 ms for 200 rows with `explain=false`).

```json
{
  "transactions": [ { ... }, { ... } ],
  "explain": false
}
```

---

## Project Structure

```
Fraud-Detection-System/
├── app/
│   ├── __init__.py
│   ├── api.py                  # FastAPI microservice (vectorized + native TreeSHAP)
│   └── dashboard.py            # Streamlit UI (single + batch CSV scoring)
├── src/
│   ├── __init__.py
│   ├── features/
│   │   ├── __init__.py
│   │   └── build_features.py   # 12 raw → 33 features (native categoricals & NaNs)
│   └── models/
│       ├── __init__.py
│       └── train.py            # 70/15/15 split, early stopping, Platt calibration
├── tests/
│   ├── __init__.py
│   ├── conftest.py             # Shared pytest fixtures
│   └── test_ieee_pipeline.py   # 34 unit, training smoke, API, batch, & auth tests
├── models/                     # Trained model artifacts
│   ├── xgb_fraud.json
│   ├── shap_explainer.pkl
│   └── metadata.json
├── data/                       # IEEE-CIS CSVs
├── pyproject.toml
├── docker-compose.yml
├── dockerfile.api
├── dockerfile.dashboard
├── requirements.txt
├── requirements-api.txt
├── requirements-dashboard.txt
├── Makefile
├── .dockerignore
├── .env.example
└── README.md
```

---

## Testing

```bash
python -m pytest tests/ -v --tb=short
```

---

## Model Details (Holdout Test Evaluation)

Evaluated on the completely unseen future 15% temporal holdout (`88,581` transactions; `3.48%` fraud rate):

| Property | Value |
|----------|-------|
| Algorithm | XGBoost (`XGBClassifier`, `enable_categorical=True`) |
| Split Strategy | Temporal 70% Train / 15% Val / 15% Holdout Test |
| Validation ROC-AUC | `0.8933` |
| Holdout Test ROC-AUC | `0.8878` |
| Holdout Test PR-AUC | `0.4699` (baseline `0.0348`) |
| Holdout Test Brier / LogLoss | `0.0236` / `0.0978` (Platt calibrated) |
| Optimal F1 Threshold | `0.2098` (Holdout Precision `0.5379`, Recall `0.4599`, F1 `0.4959`) |
| Holdout Accuracy | `96.745%` (majority-class baseline: `96.52%`) |
| Features | `33` (from `12` raw inputs) |
| Explainability | Native XGBoost C++ TreeSHAP (`pred_contribs=True`, calibrated log-odds) |

### Holdout uncertainty and temporal stability

The final temporal holdout metrics were recomputed from the saved model and
calibrator. Percentile 95% confidence intervals use 1,000 row-bootstrap
resamples; the flagging threshold remains fixed at the validation-selected
`0.209805`.

| Metric | Holdout estimate | 95% bootstrap interval |
|--------|------------------|-----------------------|
| ROC-AUC | `0.8878` | `0.8808–0.8941` |
| PR-AUC | `0.4699` | `0.4502–0.4886` |
| Accuracy | `96.75%` | `96.62–96.87%` |
| Precision | `53.79%` | `52.01–55.62%` |
| Recall | `45.99%` | `44.10–47.70%` |
| F1 | `49.59%` | `47.89–51.14%` |
| Brier score | `0.02365` | `0.02284–0.02451` |

An expanding-window rolling temporal backtest over four additional future
windows produced PR-AUCs of `0.4859`, `0.5736`, `0.5572`, and `0.4873`
(mean `0.5260`). These folds use fresh default XGBoost models and raw
probabilities; they are a stability check, not calibrated final test metrics.
Detailed fold results are saved in
[`models/temporal_backtest.json`](./models/temporal_backtest.json).

---

## License

This project uses the [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection)
dataset provided by Vesta Corporation under Kaggle competition rules.
