import json

import numpy as np
import pandas as pd
from sklearn.metrics import (
    brier_score_loss,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)

from src.data_pipeline import (
    aggregate_daily_orders,
    load_real_retail_data,
    transform_to_rfm,
)
from src.models.clv_bgnbd import RetailCLVPipeline


def split_temporal_holdout(orders, horizon_days=90, observation_date=None):
    """Split whole calendar days into training and a fixed-length holdout."""
    if horizon_days <= 0 or horizon_days % 30 != 0:
        raise ValueError("horizon_days must be a positive multiple of 30")
    if orders.empty or 'order_date' not in orders.columns:
        raise ValueError("orders must contain at least one order_date")

    order_days = pd.to_datetime(orders['order_date'], errors='coerce').dt.normalize()
    if order_days.isna().any():
        raise ValueError("orders contain invalid order_date values")

    maximum_date = order_days.max()
    if observation_date is None:
        observation_date = maximum_date - pd.Timedelta(days=horizon_days)
    else:
        observation_date = pd.to_datetime(observation_date, errors='coerce')
        if pd.isna(observation_date):
            raise ValueError("observation_date is not valid")
    observation_date = observation_date.normalize()
    future_end_date = observation_date + pd.Timedelta(days=horizon_days)
    if future_end_date > maximum_date:
        raise ValueError("holdout period extends beyond available transaction data")

    train_orders = orders.loc[order_days <= observation_date].copy()
    future_orders = orders.loc[
        (order_days > observation_date) & (order_days <= future_end_date)
    ].copy()
    if train_orders.empty:
        raise ValueError("No transactions occur on or before observation_date")
    if future_orders.empty:
        raise ValueError("No transactions occur during the holdout period")
    return train_orders, future_orders, observation_date, future_end_date


def discounted_revenue_by_customer(
    orders,
    observation_date,
    horizon_days=90,
    discount_rate=0.01
):
    """Discount realized revenue in monthly periods to match the CLV output."""
    if horizon_days <= 0 or horizon_days % 30 != 0:
        raise ValueError("horizon_days must be a positive multiple of 30")
    if not 0 <= discount_rate < 1:
        raise ValueError("discount_rate must be between 0 and 1")

    periods = horizon_days // 30
    observation_date = pd.to_datetime(observation_date)
    discounted = aggregate_daily_orders(orders)
    days_after_observation = (
        discounted['order_date'] - observation_date.normalize()
    ).dt.days
    if (days_after_observation <= 0).any():
        raise ValueError("discounted revenue orders must occur after observation_date")
    month_index = (((days_after_observation - 1) // 30) + 1).clip(
        lower=1,
        upper=periods
    )
    discounted['discounted_revenue'] = discounted['order_value'] / (
        (1 + discount_rate) ** month_index
    )
    return discounted.groupby('customer_id')['discounted_revenue'].sum()


def _evaluate_orders(
    orders,
    horizon_days=90,
    discount_rate=0.01,
    observation_date=None
):
    if horizon_days <= 0 or horizon_days % 30 != 0:
        raise ValueError("horizon_days must be a positive multiple of 30")
    if not 0 <= discount_rate < 1:
        raise ValueError("discount_rate must be between 0 and 1")

    train_orders, future_orders, observation_date, maximum_date = (
        split_temporal_holdout(orders, horizon_days, observation_date)
    )

    rfm = transform_to_rfm(train_orders, observation_date=observation_date)
    predictions = RetailCLVPipeline(penalizer_coef=0.01)
    predictions.fit(rfm)
    scored = predictions.predict(
        rfm,
        time_horizon_days=horizon_days,
        discount_rate=discount_rate
    )

    future_daily = aggregate_daily_orders(future_orders)
    future = future_daily.groupby('customer_id').agg(
        actual_purchases=('order_value', 'count'),
        actual_future_revenue=('order_value', 'sum')
    )
    future['actual_discounted_revenue'] = discounted_revenue_by_customer(
        future_daily,
        observation_date,
        horizon_days=horizon_days,
        discount_rate=discount_rate
    )
    scored = scored.merge(future, left_on='customer_id', right_index=True, how='left')
    scored['actual_purchases'] = scored['actual_purchases'].fillna(0)
    scored['actual_future_revenue'] = scored['actual_future_revenue'].fillna(0)
    scored['actual_discounted_revenue'] = (
        scored['actual_discounted_revenue'].fillna(0)
    )
    scored['actual_no_purchase'] = scored['actual_purchases'].eq(0).astype(int)

    mae = mean_absolute_error(scored['actual_purchases'], scored['predicted_purchases'])
    rmse = mean_squared_error(scored['actual_purchases'], scored['predicted_purchases']) ** 0.5
    discounted_revenue_mae = mean_absolute_error(
        scored['actual_discounted_revenue'],
        scored['predicted_clv']
    )

    window_metrics = {}
    if scored['actual_no_purchase'].nunique() == 2:
        window_metrics['no_purchase_90d_roc_auc'] = float(
            roc_auc_score(scored['actual_no_purchase'], scored['p_no_purchase'])
        )
        window_metrics['no_purchase_90d_brier'] = float(
            brier_score_loss(
                scored['actual_no_purchase'],
                scored['p_no_purchase']
            )
        )
    else:
        window_metrics['no_purchase_90d_roc_auc'] = None
        window_metrics['no_purchase_90d_brier'] = None

    return {
        'observation_date': str(observation_date.date()),
        'future_end_date': str(maximum_date.date()),
        'horizon_days': horizon_days,
        'train_customers': int(len(rfm)),
        'actual_no_purchase_rate': float(scored['actual_no_purchase'].mean()),
        'mean_predicted_no_purchase_prob': float(scored['p_no_purchase'].mean()),
        'purchase_mae': float(mae),
        'purchase_rmse': float(rmse),
        '90d_discounted_revenue_mae_gbp': float(discounted_revenue_mae),
        **window_metrics
    }


def evaluate_temporal_holdout(
    dataset_path="online_retail_II.csv",
    horizon_days=90,
    discount_rate=0.01,
    observation_date=None
):
    """Evaluate one fixed 90-day temporal holdout."""
    orders = load_real_retail_data(dataset_path)
    return _evaluate_orders(
        orders,
        horizon_days=horizon_days,
        discount_rate=discount_rate,
        observation_date=observation_date
    )


def evaluate_rolling_holdouts(
    dataset_path="online_retail_II.csv",
    horizon_days=90,
    discount_rate=0.01,
    observation_dates=None,
    window_count=3
):
    """Evaluate consecutive holdout windows and summarize their metrics."""
    if horizon_days <= 0 or horizon_days % 30 != 0:
        raise ValueError("horizon_days must be a positive multiple of 30")
    if not 0 <= discount_rate < 1:
        raise ValueError("discount_rate must be between 0 and 1")
    if observation_dates is None and window_count <= 0:
        raise ValueError("window_count must be positive")

    orders = load_real_retail_data(dataset_path)
    if observation_dates is None:
        maximum_date = pd.to_datetime(orders['order_date']).dt.normalize().max()
        observation_dates = [
            maximum_date - pd.Timedelta(days=horizon_days * offset)
            for offset in range(window_count, 0, -1)
        ]
    else:
        observation_dates = [
            pd.to_datetime(value, errors='coerce')
            for value in observation_dates
        ]
        if not observation_dates or any(pd.isna(value) for value in observation_dates):
            raise ValueError("observation_dates must contain valid dates")
        observation_dates = [value.normalize() for value in observation_dates]
        if len(set(observation_dates)) != len(observation_dates):
            raise ValueError("observation_dates must be unique")

    windows = [
        _evaluate_orders(
            orders,
            horizon_days=horizon_days,
            discount_rate=discount_rate,
            observation_date=cutoff
        )
        for cutoff in observation_dates
    ]
    metric_names = (
        'actual_no_purchase_rate',
        'mean_predicted_no_purchase_prob',
        'purchase_mae',
        'purchase_rmse',
        '90d_discounted_revenue_mae_gbp',
        'no_purchase_90d_roc_auc',
        'no_purchase_90d_brier'
    )
    summary = {}
    for metric in metric_names:
        values = [window[metric] for window in windows if window[metric] is not None]
        summary[metric] = {
            'mean': float(np.mean(values)) if values else None,
            'min': float(np.min(values)) if values else None,
            'max': float(np.max(values)) if values else None
        }

    return {
        'horizon_days': horizon_days,
        'window_count': len(windows),
        'windows': windows,
        'summary': summary
    }


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate retail CLV holdouts")
    parser.add_argument(
        '--rolling',
        action='store_true',
        help='Evaluate three consecutive temporal holdout windows'
    )
    args = parser.parse_args()
    result = (
        evaluate_rolling_holdouts()
        if args.rolling
        else evaluate_temporal_holdout()
    )
    print(json.dumps(result, indent=2))
