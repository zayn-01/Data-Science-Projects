import pandas as pd
import pytest

from src.evaluate import (
    discounted_revenue_by_customer,
    evaluate_rolling_holdouts,
    split_temporal_holdout,
)
from src.models.clv_bgnbd import RetailCLVPipeline
from src.data_pipeline import aggregate_daily_orders


def test_fit_rejects_invalid_rfm():
    rfm = pd.DataFrame({
        'frequency': [1],
        'recency': [20],
        'T': [10],
        'monetary_value': [100.0]
    })
    with pytest.raises(ValueError, match='recency cannot exceed T'):
        RetailCLVPipeline().fit(rfm)


def test_one_time_buyers_receive_model_forecasts():
    rfm = pd.DataFrame({
        'frequency': [0, 1, 2],
        'recency': [0, 30, 90],
        'T': [100, 100, 100],
        'monetary_value': [0.0, 50.0, 80.0]
    })
    pipeline = RetailCLVPipeline(penalizer_coef=0.1)
    with pytest.warns(RuntimeWarning, match='Gamma-Gamma'):
        pipeline.fit(rfm)
    result = pipeline.predict(rfm)

    one_time = result.iloc[0]
    assert one_time['predicted_purchases'] > 0
    assert one_time['predicted_clv'] > 0
    assert 0 < one_time['p_no_purchase'] < 1
    assert one_time['p_no_purchase'] >= one_time['p_churn']


def test_predictions_reject_non_month_aligned_clv_horizon():
    rfm = pd.DataFrame({
        'frequency': [0, 1, 2],
        'recency': [0, 30, 90],
        'T': [100, 100, 100],
        'monetary_value': [0.0, 50.0, 80.0]
    })
    pipeline = RetailCLVPipeline(penalizer_coef=0.1)
    with pytest.warns(RuntimeWarning, match='Gamma-Gamma'):
        pipeline.fit(rfm)

    with pytest.raises(ValueError, match='multiple of 30'):
        pipeline.predict(rfm, time_horizon_days=45)


def test_discounted_holdout_revenue_uses_monthly_clv_periods():
    orders = pd.DataFrame({
        'customer_id': [1, 1, 1],
        'order_date': pd.to_datetime([
            '2024-01-02', '2024-02-01', '2024-03-02'
        ]),
        'order_value': [100.0, 100.0, 100.0]
    })

    actual = discounted_revenue_by_customer(
        orders,
        observation_date=pd.Timestamp('2024-01-01'),
        horizon_days=90,
        discount_rate=0.01
    )

    assert actual.loc[1] == pytest.approx(
        100 / 1.01 + 100 / (1.01 ** 2) + 100 / (1.01 ** 3)
    )


def test_discounted_revenue_requires_supported_horizon():
    with pytest.raises(ValueError, match='multiple of 30'):
        discounted_revenue_by_customer(
            pd.DataFrame(columns=['customer_id', 'order_date', 'order_value']),
            observation_date=pd.Timestamp('2024-01-01'),
            horizon_days=45
        )


def test_temporal_holdout_keeps_calendar_days_and_counts_daily_occasions():
    orders = pd.DataFrame({
        'customer_id': [1, 1, 1, 1],
        'order_date': pd.to_datetime([
            '2024-01-02 00:01',
            '2024-01-02 23:59',
            '2024-01-03 08:00',
            '2024-04-01 20:00'
        ]),
        'order_value': [10.0, 20.0, 30.0, 40.0]
    })

    train, future, observation_date, maximum_date = split_temporal_holdout(
        orders,
        horizon_days=90
    )
    future_daily = aggregate_daily_orders(future)

    assert observation_date == pd.Timestamp('2024-01-02')
    assert maximum_date == pd.Timestamp('2024-04-01')
    assert train['order_date'].dt.normalize().eq(observation_date).all()
    assert future['order_date'].dt.normalize().gt(observation_date).all()
    assert len(future_daily) == 2


def test_temporal_holdout_accepts_explicit_cutoff():
    orders = pd.DataFrame({
        'customer_id': [1, 1, 1],
        'order_date': pd.to_datetime([
            '2024-01-01', '2024-01-02 23:59', '2024-04-01'
        ], format='mixed'),
        'order_value': [10.0, 20.0, 30.0]
    })

    train, future, observation_date, future_end_date = split_temporal_holdout(
        orders,
        horizon_days=90,
        observation_date='2024-01-02 08:00'
    )

    assert observation_date == pd.Timestamp('2024-01-02')
    assert future_end_date == pd.Timestamp('2024-04-01')
    assert len(train) == 2
    assert len(future) == 1


def test_rolling_holdouts_summarize_metrics_and_reject_duplicate_dates(monkeypatch):
    orders = pd.DataFrame({
        'order_date': pd.to_datetime(['2024-06-30'])
    })
    monkeypatch.setattr(
        'src.evaluate.load_real_retail_data',
        lambda dataset_path: orders
    )

    def fake_evaluate_orders(
        orders,
        horizon_days,
        discount_rate,
        observation_date
    ):
        first_window = observation_date.month == 1
        return {
            'observation_date': str(observation_date.date()),
            'future_end_date': str(
                (observation_date + pd.Timedelta(days=horizon_days)).date()
            ),
            'horizon_days': horizon_days,
            'train_customers': 10,
            'actual_no_purchase_rate': 0.2 if first_window else 0.6,
            'mean_predicted_no_purchase_prob': 0.3 if first_window else 0.5,
            'purchase_mae': 1.0 if first_window else 3.0,
            'purchase_rmse': 2.0 if first_window else 4.0,
            '90d_discounted_revenue_mae_gbp': 100.0 if first_window else 300.0,
            'no_purchase_90d_roc_auc': 0.7 if first_window else 0.9,
            'no_purchase_90d_brier': 0.3 if first_window else 0.1
        }

    monkeypatch.setattr('src.evaluate._evaluate_orders', fake_evaluate_orders)
    result = evaluate_rolling_holdouts(
        observation_dates=['2024-01-01', '2024-04-01']
    )

    assert result['window_count'] == 2
    assert result['summary']['purchase_mae'] == {
        'mean': 2.0,
        'min': 1.0,
        'max': 3.0
    }
    assert result['summary']['no_purchase_90d_brier'] == {
        'mean': 0.2,
        'min': 0.1,
        'max': 0.3
    }

    with pytest.raises(ValueError, match='observation_dates must be unique'):
        evaluate_rolling_holdouts(
            observation_dates=['2024-01-01', '2024-01-01 12:00']
        )
