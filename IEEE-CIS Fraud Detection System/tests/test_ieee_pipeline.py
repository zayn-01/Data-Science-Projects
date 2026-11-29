"""
Comprehensive test suite for the IEEE-CIS Fraud Detection System.

Covers:
  - Feature engineering: schema, dtypes, cyclical time, ratios, card stats,
    ProductCD case normalization, native np.nan handling, unseen categories
  - Training pipeline: end-to-end smoke test on synthetic data (3-way split,
    Platt calibration, metadata schema, artifact export)
  - API endpoints: /health (200 & 503), /predict (single, nullable C1/C13,
    SHAP additive log-odds consistency), /predict/batch (vectorized),
    validation errors (422), and API key authentication (401/200)
"""

import json
import asyncio
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.api import IEEETransactionInput, app, lifespan
from app.csv_utils import dataframe_to_records
from src.features.build_features import (
    CATEGORICAL_COLS,
    MODEL_FEATURES,
    NUMERIC_NULLABLE_COLS,
    engineer_ieee_features,
)
from src.models.train import train

# ── Sample payloads ──────────────────────────────────────────────────

SAMPLE_TX_HIGH_RISK = {
    "TransactionAmt": 499.95,
    "TransactionDT": (5 * 86400) + (3 * 3600),  # Relative day cycle 5, hour cycle 3
    "ProductCD": "C",
    "card1": 13926,
    "card4": "visa",
    "card6": "credit",
    "addr1": 315.0,
    "P_emaildomain": "anonymous.com",
    "DeviceType": "mobile",
    "C1": 8.0,
    "C13": 24.0,
    "D1": 0.0,
}

SAMPLE_TX_NOMINAL = {
    "TransactionAmt": 42.00,
    "TransactionDT": (2 * 86400) + (14 * 3600),  # Relative day cycle 2, hour cycle 14
    "ProductCD": "W",
    "card1": 9500,
    "card4": "mastercard",
    "card6": "debit",
    "addr1": 204.0,
    "P_emaildomain": "gmail.com",
    "DeviceType": None,
    "C1": 1.0,
    "C13": 1.0,
    "D1": 45.0,
}


@pytest.fixture()
def trained_artifacts():
    """Category mappings and feature stats from a training-like run."""
    df = pd.DataFrame([SAMPLE_TX_HIGH_RISK, SAMPLE_TX_NOMINAL])
    _, mappings, stats = engineer_ieee_features(df)
    return mappings, stats


# ═════════════════════════════════════════════════════════════════════
# Feature Engineering Tests
# ═════════════════════════════════════════════════════════════════════


class TestFeatureSchema:
    """Output shape, columns, categorical dtypes, and derived non-null checks."""

    def test_columns_match_model_features(self):
        X, _, _ = engineer_ieee_features(
            pd.DataFrame([SAMPLE_TX_HIGH_RISK, SAMPLE_TX_NOMINAL])
        )
        assert list(X.columns) == MODEL_FEATURES

    def test_categorical_columns_have_category_dtype(self):
        X, _, _ = engineer_ieee_features(
            pd.DataFrame([SAMPLE_TX_HIGH_RISK, SAMPLE_TX_NOMINAL])
        )
        for col in CATEGORICAL_COLS:
            assert isinstance(X[col].dtype, pd.CategoricalDtype), f"{col} not category"
            assert X[col].isna().sum() == 0

    def test_derived_features_have_no_nans(self):
        X, _, _ = engineer_ieee_features(
            pd.DataFrame([SAMPLE_TX_HIGH_RISK, SAMPLE_TX_NOMINAL])
        )
        assert X.isna().sum().sum() == 0

    def test_infinite_values_are_sanitized(self):
        tx = dict(SAMPLE_TX_NOMINAL, TransactionAmt=np.inf, TransactionDT=np.inf)
        tx.update(addr1=np.inf, C1=np.inf, C13=np.inf, D1=np.inf)
        X, _, _ = engineer_ieee_features(pd.DataFrame([tx]))
        numeric = X.select_dtypes(include=[np.number])
        assert not np.isinf(numeric.to_numpy()).any()
        assert not pd.isna(X.loc[0, "TransactionAmt"])


class TestTimeFeatures:
    """Dataset-relative hour/day cycles and cyclical sin/cos encoding."""

    def test_hour_and_day(self):
        X, _, _ = engineer_ieee_features(pd.DataFrame([SAMPLE_TX_HIGH_RISK]))
        assert X.loc[0, "relative_hour_cycle"] == 3
        assert X.loc[0, "relative_day_cycle"] == 5

    def test_cyclical_unit_circle(self):
        X, _, _ = engineer_ieee_features(pd.DataFrame([SAMPLE_TX_HIGH_RISK]))
        hour_norm = X.loc[0, "relative_hour_sin"] ** 2 + X.loc[0, "relative_hour_cos"] ** 2
        day_norm = X.loc[0, "relative_day_sin"] ** 2 + X.loc[0, "relative_day_cos"] ** 2
        assert abs(hour_norm - 1.0) < 1e-6
        assert abs(day_norm - 1.0) < 1e-6

    def test_cycles_repeat_at_their_dataset_relative_periods(self):
        tx = SAMPLE_TX_NOMINAL.copy()
        tx["TransactionDT"] = 0
        at_reference, _, _ = engineer_ieee_features(pd.DataFrame([tx]))
        tx["TransactionDT"] = 7 * 86400
        one_week_later, _, _ = engineer_ieee_features(pd.DataFrame([tx]))

        assert one_week_later.loc[0, "relative_day_cycle"] == at_reference.loc[0, "relative_day_cycle"]
        assert one_week_later.loc[0, "relative_hour_cycle"] == at_reference.loc[0, "relative_hour_cycle"]
        assert one_week_later.loc[0, "relative_day_sin"] == pytest.approx(
            at_reference.loc[0, "relative_day_sin"]
        )
        assert one_week_later.loc[0, "relative_day_cos"] == pytest.approx(
            at_reference.loc[0, "relative_day_cos"]
        )


class TestDomainFlagsAndCaseSensitivity:
    """is_high_risk_product and has_device_type are case-insensitive."""

    @pytest.mark.parametrize("product", ["C", "S", "H", "c", "s", "h", " c "])
    def test_high_risk_products_case_insensitive(self, product):
        tx = SAMPLE_TX_NOMINAL.copy()
        tx["ProductCD"] = product
        X, _, _ = engineer_ieee_features(pd.DataFrame([tx]))
        assert X.loc[0, "is_high_risk_product"] == 1

    @pytest.mark.parametrize("product", ["W", "R", "w", "r"])
    def test_low_risk_products(self, product):
        tx = SAMPLE_TX_NOMINAL.copy()
        tx["ProductCD"] = product
        X, _, _ = engineer_ieee_features(pd.DataFrame([tx]))
        assert X.loc[0, "is_high_risk_product"] == 0

    def test_device_type_flag_is_set_with_known_device(self):
        X, _, _ = engineer_ieee_features(pd.DataFrame([SAMPLE_TX_HIGH_RISK]))
        assert X.loc[0, "has_device_type"] == 1

    def test_device_type_flag_is_unset_for_null_or_unknown_device(self):
        for val in (None, "unknown", "UNKNOWN", ""):
            tx = SAMPLE_TX_NOMINAL.copy()
            tx["DeviceType"] = val
            X, _, _ = engineer_ieee_features(pd.DataFrame([tx]))
            assert X.loc[0, "has_device_type"] == 0


class TestNumericMissingnessAndStats:
    """Native np.nan preservation, amount transforms, and group stats."""

    def test_null_numerics_preserve_nan_and_flags(self):
        tx = SAMPLE_TX_NOMINAL.copy()
        tx["addr1"] = None
        tx["D1"] = None
        tx["C13"] = None
        X, _, _ = engineer_ieee_features(pd.DataFrame([tx]))
        assert pd.isna(X.loc[0, "addr1"])
        assert pd.isna(X.loc[0, "D1"])
        assert pd.isna(X.loc[0, "C13"])
        assert X.loc[0, "addr1_missing"] == 1
        assert X.loc[0, "D1_missing"] == 1
        # Engineered frequency & z-score columns remain non-null
        assert not pd.isna(X.loc[0, "card1_freq"])
        assert not pd.isna(X.loc[0, "TransactionAmt_zscore_card1"])

    def test_decimal_and_round_amount_flag(self):
        X, _, _ = engineer_ieee_features(
            pd.DataFrame([SAMPLE_TX_HIGH_RISK, SAMPLE_TX_NOMINAL])
        )
        assert abs(X.loc[0, "TransactionAmt_decimal"] - 0.95) < 0.01
        assert X.loc[0, "is_round_amount"] == 0
        assert X.loc[1, "TransactionAmt_decimal"] == 0.0
        assert X.loc[1, "is_round_amount"] == 1

    def test_unseen_category_and_unseen_card_stats(self, trained_artifacts):
        mappings, stats = trained_artifacts
        tx = SAMPLE_TX_NOMINAL.copy()
        tx["P_emaildomain"] = "unseen-corporate-domain.org"
        tx["card4"] = "diners-club"
        tx["card1"] = 999999
        X, _, _ = engineer_ieee_features(
            pd.DataFrame([tx]), category_mappings=mappings, feature_stats=stats
        )
        assert str(X.loc[0, "P_emaildomain"]) == "unknown"
        assert str(X.loc[0, "card4"]) == "unknown"
        assert X.loc[0, "card1_freq"] == 0.0
        assert not pd.isna(X.loc[0, "TransactionAmt_zscore_card1"])


# ═════════════════════════════════════════════════════════════════════
# Training Pipeline Smoke Test
# ═════════════════════════════════════════════════════════════════════


class TestTrainingPipeline:
    """Synthetic end-to-end train() verification."""

    def test_synthetic_train_produces_calibrated_artifacts(self, tmp_path):
        rng = np.random.default_rng(42)
        n = 120
        tx_df = pd.DataFrame(
            {
                "TransactionID": np.arange(1, n + 1),
                "isFraud": rng.binomial(1, 0.25, size=n),
                "TransactionAmt": rng.uniform(10.0, 600.0, size=n).round(2),
                "TransactionDT": np.arange(86400, 86400 + n * 600, 600),
                "ProductCD": rng.choice(["W", "C", "H", "S", "R"], size=n),
                "card1": rng.integers(1000, 15000, size=n),
                "card4": rng.choice(["visa", "mastercard", None], size=n),
                "card6": rng.choice(["debit", "credit"], size=n),
                "addr1": rng.choice([200.0, 315.0, np.nan], size=n),
                "P_emaildomain": rng.choice(["gmail.com", "yahoo.com", None], size=n),
                "C1": rng.integers(1, 10, size=n).astype(float),
                "C13": rng.integers(1, 20, size=n).astype(float),
                "D1": rng.choice([0.0, 10.0, np.nan], size=n),
            }
        )
        id_df = pd.DataFrame(
            {
                "TransactionID": np.arange(1, n + 1, 2),
                "DeviceType": rng.choice(["desktop", "mobile"], size=n // 2),
            }
        )
        data_dir = tmp_path / "data"
        model_dir = tmp_path / "models"
        data_dir.mkdir()
        tx_df.to_csv(data_dir / "train_transaction.csv", index=False)
        id_df.to_csv(data_dir / "train_identity.csv", index=False)

        meta = train(use_tuning=False, data_dir=data_dir, model_dir=model_dir)
        assert (model_dir / "xgb_fraud.json").exists()
        assert (model_dir / "metadata.json").exists()
        assert meta["calibration"]["method"] == "platt"
        assert meta["train_samples"] + meta["val_samples"] + meta["test_samples"] == n
        assert set(meta["feature_names"]) == set(MODEL_FEATURES)
        assert "test_accuracy" in meta
        assert "bootstrap_95pct" in meta
        assert meta["bootstrap_95pct"]["roc_auc"]["lower"] <= meta[
            "bootstrap_95pct"
        ]["roc_auc"]["upper"]


# ═════════════════════════════════════════════════════════════════════
# API Endpoint Tests
# ═════════════════════════════════════════════════════════════════════


class TestHealthEndpoint:
    """GET /health."""

    def test_returns_200_when_loaded(self, api_client):
        res = api_client.get("/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "healthy"
        assert body["model_loaded"] is True
        assert body["risk_high_threshold"] >= body["decision_threshold"]

    def test_returns_503_when_unloaded(self, api_client):
        saved_model = app.state.model
        try:
            app.state.model = None
            res = api_client.get("/health")
            assert res.status_code == 503
            assert res.json()["model_loaded"] is False
        finally:
            app.state.model = saved_model

    def test_missing_artifacts_do_not_crash_lifespan(self, monkeypatch, tmp_path):
        monkeypatch.setenv("MODEL_DIR", str(tmp_path))
        saved_model = getattr(app.state, "model", None)
        saved_meta = getattr(app.state, "meta", None)

        async def check_lifespan():
            async with lifespan(app):
                assert app.state.model is None
                assert app.state.meta is None

        try:
            asyncio.run(check_lifespan())
        finally:
            app.state.model = saved_model
            app.state.meta = saved_meta

    def test_metrics_endpoint(self, api_client):
        res = api_client.get("/metrics")
        assert res.status_code == 200
        body = res.json()
        assert body["requests_total"] >= 0
        assert "average_latency_ms" in body

    def test_cors_preflight_allows_configured_origin(self, api_client):
        res = api_client.options(
            "/predict",
            headers={
                "Origin": "http://localhost:8501",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert res.status_code == 200
        assert res.headers["access-control-allow-origin"] == "http://localhost:8501"


class TestPredictEndpoint:
    """POST /predict."""

    def test_omitted_optional_fields_stay_missing(self):
        tx = IEEETransactionInput(
            TransactionAmt=20.0,
            TransactionDT=1000,
            ProductCD="W",
            card1=123,
        )

        assert all(
            getattr(tx, field) is None
            for field in (
                "card4",
                "card6",
                "addr1",
                "P_emaildomain",
                "DeviceType",
                "C1",
                "C13",
                "D1",
            )
        )

    def test_valid_returns_consistent_fields(self, api_client):
        res = api_client.post("/predict", json=SAMPLE_TX_HIGH_RISK)
        assert res.status_code == 200
        data = res.json()
        assert 0.0 <= data["fraud_probability"] <= 1.0
        assert isinstance(data["is_flagged"], bool)
        assert data["risk_level"] in {"LOW", "MEDIUM", "HIGH"}
        if data["risk_level"] == "HIGH":
            assert data["is_flagged"] is True

    def test_case_insensitive_product_cd_consistency(self, api_client):
        r_upper = api_client.post("/predict?explain=false", json=SAMPLE_TX_HIGH_RISK).json()
        lower_tx = dict(SAMPLE_TX_HIGH_RISK, ProductCD="c")
        r_lower = api_client.post("/predict?explain=false", json=lower_tx).json()
        assert r_upper["fraud_probability"] == r_lower["fraud_probability"]

    def test_nullable_c1_c13_accepted(self, api_client):
        tx = dict(SAMPLE_TX_NOMINAL, C1=None, C13=None, D1=None, addr1=None)
        res = api_client.post("/predict?explain=false", json=tx)
        assert res.status_code == 200

    def test_shap_present_and_additive_by_default(self, api_client):
        data = api_client.post("/predict", json=SAMPLE_TX_HIGH_RISK).json()
        assert "shap_attributions" in data
        assert "base_value" in data
        assert data["shap_unit"] == "log_odds"
        assert set(data["shap_attributions"].keys()) == set(MODEL_FEATURES)
        # Verify base_value + sum(shap_attributions) matches logit(fraud_probability)
        total_logit = data["base_value"] + sum(data["shap_attributions"].values())
        reconstructed_prob = 1.0 / (1.0 + np.exp(-total_logit))
        assert abs(reconstructed_prob - data["fraud_probability"]) < 0.001

    def test_shap_disabled(self, api_client):
        data = api_client.post("/predict?explain=false", json=SAMPLE_TX_HIGH_RISK).json()
        assert "shap_attributions" not in data

    def test_validation_errors_422(self, api_client):
        for bad in (
            dict(SAMPLE_TX_HIGH_RISK, TransactionAmt=-50.0),
            dict(SAMPLE_TX_HIGH_RISK, card1=-1),
            dict(SAMPLE_TX_HIGH_RISK, addr1=-5.0),
            dict(SAMPLE_TX_HIGH_RISK, ProductCD=""),
            {"TransactionAmt": 10},
        ):
            assert api_client.post("/predict", json=bad).status_code == 422

    def test_determinism(self, api_client):
        r1 = api_client.post("/predict?explain=false", json=SAMPLE_TX_NOMINAL).json()
        r2 = api_client.post("/predict?explain=false", json=SAMPLE_TX_NOMINAL).json()
        assert r1["fraud_probability"] == r2["fraud_probability"]


class TestBatchAndAuth:
    """POST /predict/batch and API-key authentication."""

    def test_batch_csv_nulls_are_json_serializable(self):
        frame = pd.DataFrame(
            {
                "TransactionAmt": [20.0],
                "TransactionDT": [1000],
                "ProductCD": ["W"],
                "card1": [123],
                "addr1": [np.nan],
                "C13": [np.nan],
            }
        )

        records = dataframe_to_records(frame)

        assert records[0]["addr1"] is None
        assert records[0]["C13"] is None
        json.dumps({"transactions": records}, allow_nan=False)

    def test_batch_vectorized_response(self, api_client):
        batch = {
            "transactions": [SAMPLE_TX_HIGH_RISK, SAMPLE_TX_NOMINAL, SAMPLE_TX_HIGH_RISK],
            "explain": True,
        }
        res = api_client.post("/predict/batch", json=batch)
        assert res.status_code == 200
        data = res.json()
        assert data["total"] == 3
        assert len(data["results"]) == 3
        assert data["flagged"] == sum(1 for r in data["results"] if r["is_flagged"])
        assert "shap_attributions" in data["results"][0]

    def test_empty_batch_422(self, api_client):
        assert api_client.post("/predict/batch", json={"transactions": []}).status_code == 422

    def test_api_key_authentication(self, api_client, monkeypatch):
        monkeypatch.setenv("FRAUD_API_KEY", "super-secret-test-key")
        assert api_client.post("/predict", json=SAMPLE_TX_NOMINAL).status_code == 401
        assert (
            api_client.post(
                "/predict",
                json=SAMPLE_TX_NOMINAL,
                headers={"X-API-Key": "wrong-key"},
            ).status_code
            == 401
        )
        ok_res = api_client.post(
            "/predict?explain=false",
            json=SAMPLE_TX_NOMINAL,
            headers={"X-API-Key": "super-secret-test-key"},
        )
        assert ok_res.status_code == 200
        # Health stays accessible without key for container healthchecks
        assert api_client.get("/health").status_code == 200

    def test_unicode_api_key_header_returns_401_not_500(self, api_client, monkeypatch):
        monkeypatch.setenv("FRAUD_API_KEY", "secret")
        res = api_client.post(
            "/predict?explain=false",
            json=SAMPLE_TX_NOMINAL,
            headers={"X-API-Key": b"\xe9"},
        )
        assert res.status_code == 401

    def test_rate_limit_returns_429(self, api_client, monkeypatch):
        monkeypatch.setenv("RATE_LIMIT_REQUESTS", "1")
        monkeypatch.setenv("RATE_LIMIT_WINDOW_SECONDS", "60")
        app.state.rate_buckets.clear()
        first = api_client.post(
            "/predict?explain=false",
            json=SAMPLE_TX_NOMINAL,
        )
        second = api_client.post(
            "/predict?explain=false",
            json=SAMPLE_TX_NOMINAL,
        )
        assert first.status_code == 200
        assert second.status_code == 429
        app.state.rate_buckets.clear()
