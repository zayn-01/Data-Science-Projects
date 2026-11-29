"""
IEEE-CIS Real-Time Fraud Detection Microservice.

FastAPI service backed by a calibrated XGBoost classifier with:

* Single (``POST /predict``) and **vectorized batch** (``POST /predict/batch``)
* Native C++ XGBoost TreeSHAP attributions (``pred_contribs=True``) scaled to
  match Platt-calibrated log-odds — zero pickle deserialization risk
* Consistent decision & risk-level thresholds (``HIGH >= max(RISK_HIGH_THRESHOLD, optimal_threshold)``)
* Constant-time API-key authentication (opt-in via ``FRAUD_API_KEY`` env var)
* Health endpoint returning HTTP 503 when model artifacts are unavailable
"""

import hmac
import json
import logging
import os
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field
from fastapi.middleware.cors import CORSMiddleware

from src.features.build_features import engineer_ieee_features

# ── Logging ──────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ── Configuration ────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.getenv("MODEL_DIR", str(ROOT_DIR / "models")))


def _get_api_key() -> str:
    """Read expected API key dynamically so runtime/test overrides take effect."""
    return os.getenv("FRAUD_API_KEY", "")


def _get_risk_high_threshold(decision_threshold: float) -> float:
    """Ensure HIGH risk cutoff is never below the model's flagging threshold."""
    try:
        configured = float(os.getenv("RISK_HIGH_THRESHOLD", "0.60"))
    except (TypeError, ValueError):
        logger.warning("Invalid RISK_HIGH_THRESHOLD; falling back to 0.60")
        configured = 0.60
    if not np.isfinite(configured) or configured < 0.0 or configured > 1.0:
        logger.warning("Out-of-range RISK_HIGH_THRESHOLD; falling back to 0.60")
        configured = 0.60
    return max(configured, decision_threshold)


# ── API-key authentication ───────────────────────────────────────────
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(
    api_key: Optional[str] = Security(api_key_header),
) -> Optional[str]:
    """Validate ``X-API-Key`` header in constant time when ``FRAUD_API_KEY`` is set."""
    expected_key = _get_api_key()
    if not expected_key:
        return None
    if not api_key:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
    provided_bytes = api_key.encode("utf-8")
    expected_bytes = expected_key.encode("utf-8")
    if not hmac.compare_digest(provided_bytes, expected_bytes):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
    return api_key


# ── Application lifespan (model loading) ─────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load XGBoost model & metadata JSON into ``app.state`` on startup."""
    model_dir = Path(os.getenv("MODEL_DIR", str(MODEL_DIR)))
    app.state.model = None
    app.state.meta = None
    try:
        model = xgb.XGBClassifier()
        model.load_model(str(model_dir / "xgb_fraud.json"))
        with open(model_dir / "metadata.json") as f:
            meta = json.load(f)
        required_meta = (
            "feature_names",
            "category_mappings",
            "optimal_threshold",
            "calibration",
        )
        missing_meta = [key for key in required_meta if key not in meta]
        if missing_meta:
            raise ValueError(
                f"Metadata missing required fields: {', '.join(missing_meta)}"
            )

        app.state.model = model
        app.state.meta = meta
        logger.info("Model artifacts loaded from %s", model_dir)
        logger.info(
            "Metrics — Val ROC-AUC: %s | Test ROC-AUC: %s | Test PR-AUC: %s",
            meta.get("validation_roc_auc"),
            meta.get("test_roc_auc"),
            meta.get("test_pr_auc"),
        )
    except Exception as exc:
        logger.error("Failed to load IEEE-CIS model artifacts from %s: %s", model_dir, exc)
    yield


app = FastAPI(
    title="IEEE-CIS Real-Time Fraud Detection Microservice",
    description=(
        "REST API for IEEE-CIS e-commerce transaction risk scoring "
        "and native TreeSHAP explainability"
    ),
    version="2.2.0",
    lifespan=lifespan,
)

cors_origins = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ALLOWED_ORIGINS",
        "http://localhost:8501,http://127.0.0.1:8501",
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["X-API-Key", "Content-Type"],
)

app.state.request_metrics = {
    "total": 0,
    "status": defaultdict(int),
    "latency_ms_total": 0.0,
}
app.state.rate_buckets = defaultdict(deque)


# ── Request-logging middleware ───────────────────────────────────────
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log HTTP method, path, status code, and latency."""
    start = time.perf_counter()

    if request.url.path not in {"/health", "/metrics"}:
        try:
            rate_limit = max(int(os.getenv("RATE_LIMIT_REQUESTS", "60")), 1)
            rate_window = max(float(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60")), 0.1)
        except (TypeError, ValueError):
            rate_limit, rate_window = 60, 60.0
        client_ip = request.client.host if request.client else "unknown"
        now = time.monotonic()
        bucket = app.state.rate_buckets[client_ip]
        while bucket and now - bucket[0] > rate_window:
            bucket.popleft()
        if len(bucket) >= rate_limit:
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded"},
                headers={"Retry-After": str(int(rate_window))},
            )
        bucket.append(now)

    response = await call_next(request)
    duration_ms = (time.perf_counter() - start) * 1000.0
    metrics = app.state.request_metrics
    metrics["total"] += 1
    metrics["status"][str(response.status_code)] += 1
    metrics["latency_ms_total"] += duration_ms
    logger.info(
        "%s %s -> %d (%.1fms)",
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
    )
    return response


# ── Pydantic schemas ─────────────────────────────────────────────────
class IEEETransactionInput(BaseModel):
    """Single IEEE-CIS transaction payload for fraud scoring."""

    TransactionAmt: float = Field(
        ...,
        ge=0,
        allow_inf_nan=False,
        description="Transaction payment amount in USD",
        json_schema_extra={"examples": [150.00]},
    )
    TransactionDT: int = Field(
        ...,
        ge=0,
        description=(
            "Seconds from the IEEE-CIS dataset reference origin; not a Unix "
            "timestamp or a local calendar time"
        ),
        json_schema_extra={"examples": [86400]},
    )
    ProductCD: str = Field(
        ...,
        min_length=1,
        description="Product code (W, C, R, H, S)",
        json_schema_extra={"examples": ["W"]},
    )
    card1: int = Field(
        ...,
        ge=0,
        description="Payment card identifier 1",
        json_schema_extra={"examples": [13926]},
    )
    card4: Optional[str] = Field(
        None,
        description="Card network (visa, mastercard, discover, american express)",
        json_schema_extra={"examples": ["visa"]},
    )
    card6: Optional[str] = Field(
        None,
        description="Card type (debit, credit, charge card, debit or credit)",
        json_schema_extra={"examples": ["debit"]},
    )
    addr1: Optional[float] = Field(
        None,
        ge=0,
        allow_inf_nan=False,
        description="Billing region / address code",
        json_schema_extra={"examples": [315.0]},
    )
    P_emaildomain: Optional[str] = Field(
        None,
        description="Purchaser email domain",
        json_schema_extra={"examples": ["gmail.com"]},
    )
    DeviceType: Optional[str] = Field(
        None,
        description="Device category (desktop, mobile, or null for unknown)",
        json_schema_extra={"examples": ["desktop"]},
    )
    C1: Optional[float] = Field(
        None,
        ge=0,
        allow_inf_nan=False,
        description="Counting feature C1 (addresses / entities linked to card)",
        json_schema_extra={"examples": [2.0]},
    )
    C13: Optional[float] = Field(
        None,
        ge=0,
        allow_inf_nan=False,
        description="Counting feature C13",
        json_schema_extra={"examples": [3.0]},
    )
    D1: Optional[float] = Field(
        None,
        ge=0,
        allow_inf_nan=False,
        description="Days since previous transaction",
        json_schema_extra={"examples": [14.0]},
    )


class BatchInput(BaseModel):
    """Batch of transactions for vectorized scoring."""

    transactions: list[IEEETransactionInput] = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="List of transactions to score (1..1000)",
    )
    explain: bool = Field(
        False,
        description="Include TreeSHAP attributions for each transaction",
    )


# ── Vectorized scoring & calibration ─────────────────────────────────
def _apply_platt_calibration(
    raw_probs: np.ndarray, meta: dict
) -> tuple[np.ndarray, float, float]:
    """Calibrate raw XGBoost probabilities using Platt parameters from metadata."""
    cal = meta.get("calibration") or {}
    coef = float(cal.get("coef", 1.0))
    intercept = float(cal.get("intercept", 0.0))

    if coef == 1.0 and intercept == 0.0:
        return raw_probs, coef, intercept

    clipped = np.clip(raw_probs, 1e-6, 1.0 - 1e-6)
    logits = np.log(clipped / (1.0 - clipped))
    scaled = np.clip(coef * logits + intercept, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-scaled)), coef, intercept


def _score_dataframe(
    raw_df: pd.DataFrame,
    model: xgb.XGBClassifier,
    meta: dict,
    explain: bool = False,
) -> list[dict]:
    """Vectorized feature engineering, scoring, calibration, and TreeSHAP."""
    features_df, _, _ = engineer_ieee_features(
        raw_df,
        category_mappings=meta["category_mappings"],
        feature_stats=meta.get("feature_stats"),
    )
    feature_names = meta["feature_names"]
    features_df = features_df[feature_names]

    raw_probs = model.predict_proba(features_df)[:, 1]
    probs, platt_coef, platt_intercept = _apply_platt_calibration(raw_probs, meta)

    thresh = float(meta["optimal_threshold"])
    high_thresh = _get_risk_high_threshold(thresh)

    contribs = None
    if explain:
        dmatrix = xgb.DMatrix(features_df, enable_categorical=True)
        contribs = model.get_booster().predict(dmatrix, pred_contribs=True)

    results: list[dict] = []
    for idx, prob_val in enumerate(probs):
        prob = float(prob_val)
        is_flagged = prob >= thresh
        risk_level = (
            "HIGH"
            if prob >= high_thresh
            else ("MEDIUM" if prob >= thresh else "LOW")
        )
        entry: dict = {
            "fraud_probability": round(prob, 4),
            "decision_threshold": round(thresh, 4),
            "is_flagged": is_flagged,
            "risk_level": risk_level,
        }
        if contribs is not None:
            row_shap = contribs[idx, :-1] * platt_coef
            base_val = float(contribs[idx, -1]) * platt_coef + platt_intercept
            raw_attributions = np.asarray(row_shap, dtype=float)
            attributions_rounded = np.round(raw_attributions, 4)
            target_logit = float(np.log(prob_val / (1.0 - prob_val)))
            base_rounded = round(base_val, 4)

            correction_idx = int(np.argmax(np.abs(attributions_rounded)))
            corrected = attributions_rounded.copy()
            corrected[correction_idx] += round(
                target_logit - (base_rounded + float(attributions_rounded.sum())),
                4,
            )
            attributions = {
                feat: round(float(val), 4)
                for feat, val in zip(feature_names, corrected)
            }
            entry["base_value"] = round(base_val, 4)
            entry["shap_unit"] = "log_odds"
            entry["shap_attributions"] = dict(
                sorted(attributions.items(), key=lambda x: abs(x[1]), reverse=True)
            )
        results.append(entry)

    return results


# ── Endpoints ────────────────────────────────────────────────────────
@app.get("/health")
def health_check():
    """Service health and model readiness (returns 503 if artifacts failed to load)."""
    model = getattr(app.state, "model", None)
    meta = getattr(app.state, "meta", None)
    if model is None or meta is None:
        return JSONResponse(
            status_code=503,
            content={"status": "unhealthy", "model_loaded": False},
        )

    thresh = float(meta["optimal_threshold"])
    return {
        "status": "healthy",
        "dataset": meta.get("dataset"),
        "model_version": meta.get("model_version"),
        "model_loaded": True,
        "val_roc_auc": meta.get("validation_roc_auc"),
        "test_roc_auc": meta.get("test_roc_auc"),
        "test_pr_auc": meta.get("test_pr_auc"),
        "decision_threshold": round(thresh, 4),
        "risk_high_threshold": round(_get_risk_high_threshold(thresh), 4),
    }


@app.get("/metrics")
def metrics():
    """Return lightweight in-process request metrics for local monitoring."""
    metrics = app.state.request_metrics
    total = int(metrics["total"])
    return {
        "requests_total": total,
        "requests_by_status": dict(metrics["status"]),
        "average_latency_ms": round(
            float(metrics["latency_ms_total"]) / total if total else 0.0,
            3,
        ),
    }


@app.post("/predict", dependencies=[Depends(verify_api_key)])
def predict(transaction: IEEETransactionInput, explain: bool = True):
    """Score a single transaction for fraud risk."""
    model = getattr(app.state, "model", None)
    meta = getattr(app.state, "meta", None)
    if model is None or meta is None:
        raise HTTPException(status_code=503, detail="Model is not initialized")

    raw_df = pd.DataFrame([transaction.model_dump()])
    return _score_dataframe(raw_df, model, meta, explain=explain)[0]


@app.post("/predict/batch", dependencies=[Depends(verify_api_key)])
def predict_batch(batch: BatchInput):
    """Score a batch of up to 1000 transactions in one vectorized pass."""
    model = getattr(app.state, "model", None)
    meta = getattr(app.state, "meta", None)
    if model is None or meta is None:
        raise HTTPException(status_code=503, detail="Model is not initialized")

    raw_df = pd.DataFrame([tx.model_dump() for tx in batch.transactions])
    results = _score_dataframe(raw_df, model, meta, explain=batch.explain)
    flagged_count = sum(1 for r in results if r["is_flagged"])
    return {
        "total": len(results),
        "flagged": flagged_count,
        "results": results,
    }
