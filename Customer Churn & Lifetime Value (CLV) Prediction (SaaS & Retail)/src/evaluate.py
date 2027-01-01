import json
from pathlib import Path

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
    build_orders,
    load_order_ledger,
    transform_to_rfm,
)
from src.models.clv_bgnbd import RetailCLVPipeline
from src.seasonality import estimate_seasonal_factor


def top_decile_revenue_share(score, revenue):
    """Share of revenue that comes from the 10% of customers with top scores."""
    score, revenue = np.asarray(score, float), np.asarray(revenue, float)
    if revenue.sum() <= 0:
        return None
    count = max(1, len(score) // 10)
    top = np.argsort(-score, kind='stable')[:count]
    return float(revenue[top].sum() / revenue.sum())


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

    # Training may only use cancellations already made by the observation date.
    # The holdout is the realized outcome, so it is net of all cancellations.
    seasonal_factor = estimate_seasonal_factor(
        orders, observation_date, horizon_days
    )
    train_orders = build_orders(train_orders, as_of=observation_date)
    future_orders = build_orders(future_orders)

    rfm = transform_to_rfm(train_orders, observation_date=observation_date)
    predictions = RetailCLVPipeline(penalizer_coef=0.01)
    predictions.fit(rfm)
    scored = predictions.predict(
        rfm,
        time_horizon_days=horizon_days,
        discount_rate=discount_rate
    )

    seasonal = predictions.predict(
        rfm,
        time_horizon_days=horizon_days,
        discount_rate=discount_rate,
        seasonal_factor=seasonal_factor
    ).set_index('customer_id')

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

    # Simple baselines and the optional seasonal variant, on the same customers
    actual = scored['actual_purchases']
    seasonal = seasonal.loc[scored['customer_id']]
    window_metrics = {
        'baseline_zero_purchase_mae': float(actual.mean()),
        'forecast_to_actual_purchases': float(
            scored['predicted_purchases'].sum() / actual.sum()
        ),
        'seasonal_factor': seasonal_factor,
        'seasonal_forecast_to_actual_purchases': float(
            seasonal['predicted_purchases'].sum() / actual.sum()
        ),
        'seasonal_purchase_mae': float(
            mean_absolute_error(actual, seasonal['predicted_purchases'])
        ),
        'top_decile_revenue_share_model': top_decile_revenue_share(
            scored['predicted_clv'], scored['actual_future_revenue']
        ),
        'top_decile_revenue_share_past_spend': top_decile_revenue_share(
            scored['frequency'] * scored['monetary_value'],
            scored['actual_future_revenue']
        ),
        'top_decile_revenue_share_best_possible': top_decile_revenue_share(
            scored['actual_future_revenue'], scored['actual_future_revenue']
        )
    }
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
        window_metrics['baseline_recency_roc_auc'] = float(
            roc_auc_score(
                scored['actual_no_purchase'],
                scored['days_since_last_purchase']
            )
        )
        window_metrics['seasonal_no_purchase_brier'] = float(
            brier_score_loss(
                scored['actual_no_purchase'],
                seasonal['p_no_purchase']
            )
        )
    else:
        window_metrics['baseline_recency_roc_auc'] = None
        window_metrics['seasonal_no_purchase_brier'] = None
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
    orders = load_order_ledger(dataset_path)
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

    orders = load_order_ledger(dataset_path)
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
        'no_purchase_90d_brier',
        'baseline_recency_roc_auc',
        'baseline_zero_purchase_mae',
        'forecast_to_actual_purchases',
        'seasonal_forecast_to_actual_purchases',
        'seasonal_purchase_mae',
        'seasonal_no_purchase_brier',
        'top_decile_revenue_share_model',
        'top_decile_revenue_share_past_spend',
        'top_decile_revenue_share_best_possible'
    )
    summary = {}
    for metric in metric_names:
        values = [window[metric] for window in windows
                  if window.get(metric) is not None]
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


RESULTS_START = '<!-- results:start -->'
RESULTS_END = '<!-- results:end -->'


def results_markdown(result):
    """Render rolling results as the tables used in the README."""
    def number(digits):
        return lambda value: f"{value:.{digits}f}"

    def percent(value):
        return f"{value:.1%}"

    def pounds(value):
        return f"£{value:,.2f}"

    def table(columns, show_mean=True):
        lines = [
            '| Observation date | ' + ' | '.join(c[0] for c in columns) + ' |',
            '|---|' + '---:|' * len(columns)
        ]
        rows = [(w['observation_date'], w) for w in result['windows']]
        if show_mean:
            rows.append(('**Mean**', {
                key: values['mean'] for key, values in result['summary'].items()
            }))
        for label, row in rows:
            cells = [
                'n/a' if row.get(key) is None else show(row[key])
                for _, key, show in columns
            ]
            lines.append(f"| {label} | " + ' | '.join(cells) + ' |')
        return '\n'.join(lines)

    accuracy = table([
        ('Actual no-purchase', 'actual_no_purchase_rate', percent),
        ('Mean predicted', 'mean_predicted_no_purchase_prob', percent),
        ('ROC-AUC', 'no_purchase_90d_roc_auc', number(3)),
        ('ROC-AUC, recency only', 'baseline_recency_roc_auc', number(3)),
        ('Brier', 'no_purchase_90d_brier', number(3)),
        ('Purchase MAE', 'purchase_mae', number(2)),
        ('MAE, always predict 0', 'baseline_zero_purchase_mae', number(2)),
        ('Discounted revenue MAE', '90d_discounted_revenue_mae_gbp', pounds)
    ])
    business = table([
        ('Top 10% by model', 'top_decile_revenue_share_model', percent),
        ('Top 10% by past repeat spend',
         'top_decile_revenue_share_past_spend', percent),
        ('Best possible', 'top_decile_revenue_share_best_possible', percent)
    ])
    seasonal = table([
        ('Forecast / actual', 'forecast_to_actual_purchases', number(2)),
        ('Seasonal forecast / actual',
         'seasonal_forecast_to_actual_purchases', number(2)),
        ('Brier', 'no_purchase_90d_brier', number(3)),
        ('Seasonal Brier', 'seasonal_no_purchase_brier', number(3)),
        ('Purchase MAE', 'purchase_mae', number(2)),
        ('Seasonal purchase MAE', 'seasonal_purchase_mae', number(2))
    ], show_mean=False)  # Averaging over- and under-forecasts hides both
    return (
        f"**Accuracy against simple baselines**\n\n{accuracy}\n\n"
        f"**Share of the next 90 days' revenue from the selected 10% of "
        f"customers**\n\n{business}\n\n"
        f"**Optional seasonal correction**\n\n{seasonal}"
    )


def update_readme(result, path='README.md', note=''):
    """Replace the results block in the README with freshly computed tables."""
    path = Path(path)
    text = path.read_text(encoding='utf-8')
    if RESULTS_START not in text or RESULTS_END not in text:
        raise ValueError(f"{path} has no results block to update")
    before, rest = text.split(RESULTS_START, 1)
    _, after = rest.split(RESULTS_END, 1)
    block = f"{note}\n\n" if note else ''
    path.write_text(
        f"{before}{RESULTS_START}\n{block}{results_markdown(result)}\n"
        f"{RESULTS_END}{after}",
        encoding='utf-8'
    )


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate retail CLV holdouts")
    parser.add_argument(
        '--rolling',
        action='store_true',
        help='Evaluate three consecutive temporal holdout windows'
    )
    parser.add_argument(
        '--update-readme',
        action='store_true',
        help='Run the rolling evaluation and write its tables to README.md'
    )
    args = parser.parse_args()
    result = (
        evaluate_rolling_holdouts()
        if args.rolling or args.update_readme
        else evaluate_temporal_holdout()
    )
    if args.update_readme:
        update_readme(result)
    print(json.dumps(result, indent=2))
