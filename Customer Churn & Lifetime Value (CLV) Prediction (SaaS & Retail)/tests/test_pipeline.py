import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api.main as api_module
from api.main import app


class StubPipeline:
    def __init__(self):
        self.fit_calls = 0

    def fit(self, rfm):
        self.fit_calls += 1

    def predict(self, customer, time_horizon_days=90):
        return customer.assign(
            p_churn=0.0,
            p_no_purchase=0.8,
            p_active=1.0,
            days_since_last_purchase=200.0,
            risk_reason="Test prediction",
            predicted_purchases=0.1,
            predicted_clv=10.0
        )


@pytest.fixture
def client(monkeypatch):
    previous_pipeline = getattr(app.state, 'pipeline', None)
    app.state.pipeline = StubPipeline()
    monkeypatch.setattr(
        api_module,
        'load_real_retail_data',
        lambda *_: pytest.fail("Injected pipeline should skip dataset loading")
    )
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.state.pipeline = previous_pipeline


def test_api_rejects_inconsistent_frequency_and_recency(client):
    response = client.post('/predict', json={
        'customer_id': 2,
        'frequency': 1,
        'recency': 0,
        'T': 20,
        'monetary_value': 50
    })

    assert response.status_code == 422


@pytest.mark.parametrize('changes', [
    {'frequency': 50, 'recency': 10},     # more purchase days than days
    {'monetary_value': 0},                # repeat customer without spend
    {'recency': 30},                      # recency beyond T
])
def test_api_rejects_impossible_customers(client, changes):
    valid = {
        'customer_id': 2, 'frequency': 3, 'recency': 15, 'T': 20,
        'monetary_value': 50
    }
    assert client.post('/predict', json=valid).status_code == 200
    assert client.post('/predict', json={**valid, **changes}).status_code == 422


def test_api_returns_window_no_purchase_probability(client):
    response = client.post('/predict', json={
        'customer_id': 2,
        'frequency': 0,
        'recency': 0,
        'T': 200,
        'monetary_value': 0
    })

    assert response.status_code == 200
    result = response.json()
    assert result['no_purchase_probability_90d'] == 0.8
    assert result['predicted_90d_purchases'] == 0.1
    # One purchase gives no evidence about dropout, so these are not reported
    assert result['probability_already_inactive'] is None
    assert result['p_active'] is None
    assert 'churn_probability' not in result


def test_lifespan_fits_and_stores_pipeline_when_not_injected(monkeypatch):
    previous_pipeline = getattr(app.state, 'pipeline', None)
    app.state.pipeline = None
    pipeline = StubPipeline()
    raw_data = object()
    rfm = pd.DataFrame({'frequency': [0], 'recency': [0], 'T': [1]})

    monkeypatch.setattr(api_module, 'load_real_retail_data', lambda *_: raw_data)
    monkeypatch.setattr(
        api_module,
        'transform_to_rfm',
        lambda source: rfm if source is raw_data else pytest.fail("Unexpected data")
    )
    monkeypatch.setattr(api_module, 'RetailCLVPipeline', lambda: pipeline)

    try:
        with TestClient(app):
            assert app.state.pipeline is pipeline
            assert pipeline.fit_calls == 1
    finally:
        app.state.pipeline = previous_pipeline
