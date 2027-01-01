import pandas as pd
import pytest

from src.evaluate import (
    RESULTS_END,
    RESULTS_START,
    top_decile_revenue_share,
    update_readme,
)
from src.models.clv_bgnbd import RetailCLVPipeline
from src.seasonality import estimate_seasonal_factor
from src.segments import assign_segments


@pytest.fixture
def rfm():
    return pd.DataFrame({
        'frequency': [0, 1, 2],
        'recency': [0, 30, 90],
        'T': [100, 100, 91],
        'monetary_value': [0.0, 50.0, 80.0]
    })


@pytest.fixture
def pipeline(rfm):
    model = RetailCLVPipeline(penalizer_coef=0.1)
    with pytest.warns(RuntimeWarning, match='Gamma-Gamma'):
        model.fit(rfm)
    return model


def test_pipeline_can_be_refitted_after_fallback(pipeline, rfm):
    assert pipeline.ggf is None
    with pytest.warns(RuntimeWarning, match='Gamma-Gamma'):
        pipeline.fit(rfm)
    assert pipeline.predict(rfm)['predicted_clv'].gt(0).all()


def test_days_since_last_purchase_excludes_observation_day(pipeline, rfm):
    result = pipeline.predict(rfm)
    # The last customer bought on the observation date itself.
    assert result['days_since_last_purchase'].tolist() == [99, 69, 0]


def test_seasonal_factor_moves_forecasts_consistently(pipeline, rfm):
    normal = pipeline.predict(rfm)
    busy = pipeline.predict(rfm, seasonal_factor=1.5)
    assert (busy['predicted_purchases'] > normal['predicted_purchases']).all()
    assert (busy['predicted_clv'] > normal['predicted_clv']).all()
    assert (busy['p_no_purchase'] < normal['p_no_purchase']).all()
    assert busy['p_active'].equals(normal['p_active'])
    with pytest.raises(ValueError, match='seasonal_factor'):
        pipeline.predict(rfm, seasonal_factor=0)


def test_seasonal_factor_is_neutral_without_a_prior_year():
    ledger = pd.DataFrame({'order_date': pd.to_datetime(['2024-01-01', '2024-06-01'])})
    assert estimate_seasonal_factor(ledger, '2024-06-01') == 1.0


def test_segments_use_past_spend_for_value():
    customers = pd.DataFrame({
        'frequency': [10, 1, 1, 1, 0],
        'monetary_value': [100.0, 5.0, 5.0, 5.0, 0.0],
        'p_no_purchase': [0.9, 0.9, 0.2, 0.2, 0.9],
        'predicted_clv': [1.0, 500.0, 500.0, 500.0, 500.0]
    })
    assert list(assign_segments(customers)) == [
        'vip_high_risk', 'high_risk', 'lower_risk', 'lower_risk', 'high_risk'
    ]


def test_top_decile_revenue_share():
    revenue = [90.0] + [1.0] * 10 + [0.0] * 9
    assert top_decile_revenue_share(revenue, revenue) == pytest.approx(0.91)
    assert top_decile_revenue_share([1, 2], [0, 0]) is None


def test_update_readme_only_replaces_results_block(tmp_path):
    path = tmp_path / 'README.md'
    path.write_text(f"before\n{RESULTS_START}\nold\n{RESULTS_END}\nafter\n")
    update_readme({'windows': [], 'summary': {}}, path)
    text = path.read_text(encoding='utf-8')
    assert text.startswith('before\n') and text.endswith('\nafter\n')
    assert 'old' not in text and 'ROC-AUC' in text


def test_clv_is_discounted_purchases_times_value(pipeline, rfm):
    def value(result):
        return result['predicted_purchases'] * result['expected_order_value']

    plain = pipeline.predict(rfm, 90, discount_rate=0)
    assert plain['predicted_clv'].tolist() == pytest.approx(value(plain).tolist())
    month = pipeline.predict(rfm, 30, discount_rate=0.05)
    assert month['predicted_clv'].tolist() == pytest.approx(
        (value(month) / 1.05).tolist()
    )
