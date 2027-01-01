"""Gradient-boosting challenger to BG/NBD, compared on the same holdouts.

Training rows are snapshots: customers as they looked on earlier dates, labeled
with what they did in the following window. Every label window ends on or before
the test observation date, so nothing from the test period reaches training.
Settings are fixed in advance and are not tuned on the test windows.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.metrics import brier_score_loss, mean_absolute_error, roc_auc_score

from src.data_pipeline import (
    aggregate_daily_orders,
    build_orders,
    load_order_ledger,
    transform_to_rfm,
)
from src.evaluate import discounted_revenue_by_customer, top_decile_revenue_share
from src.models.clv_bgnbd import RetailCLVPipeline

MODEL_SETTINGS = dict(
    learning_rate=0.05, max_iter=200, max_leaf_nodes=15,
    min_samples_leaf=50, l2_regularization=1.0, random_state=42
)
BGNBD_FEATURES = ['p_active', 'p_no_purchase', 'predicted_purchases', 'predicted_clv']
RECENT_DAYS = (30, 90, 180, 365)


def build_features(ledger, as_of, horizon_days=90):
    """Describe each customer using only information known on `as_of`."""
    as_of = pd.to_datetime(as_of).normalize()
    tomorrow = as_of + pd.Timedelta(days=1)
    known = ledger[(ledger['order_date'] < tomorrow) & (ledger['known_date'] < tomorrow)]
    orders = build_orders(known, as_of=as_of)
    rfm = transform_to_rfm(orders, observation_date=as_of).set_index('customer_id')
    daily = aggregate_daily_orders(orders)
    daily['age'] = (as_of - daily['order_date']).dt.days

    features = rfm.copy()
    features['days_since_last'] = features['T'] - features['recency'] - 1
    features['average_gap'] = (
        features['recency'] / features['frequency'].replace(0, np.nan)
    )
    features['gap_ratio'] = features['days_since_last'] / features['average_gap']
    gaps = daily.groupby('customer_id')['order_date'].diff().dt.days
    features['gap_std'] = gaps.groupby(daily['customer_id']).std()

    values = daily.groupby('customer_id')['order_value']
    features['total_spend'] = values.sum()
    features['last_order_value'] = values.last()
    for days in RECENT_DAYS:
        recent = daily[daily['age'] < days].groupby('customer_id')['order_value']
        features[f'purchases_{days}d'] = recent.size()
        features[f'spend_{days}d'] = recent.sum()

    # The upcoming calendar window, one year earlier (missing without history)
    last_year = daily['age'].between(365 - horizon_days, 364)
    features['same_window_last_year'] = daily[last_year].groupby('customer_id').size()

    sales = known[known['quantity'] > 0]
    features['distinct_products'] = sales.groupby('customer_id')['stock_code'].nunique()
    features['lines_per_order'] = (
        sales.groupby('customer_id').size()
        / sales.groupby('customer_id')['Invoice'].nunique()
    )
    cancelled = -known[known['quantity'] < 0].groupby('customer_id')['order_value'].sum()
    features['cancelled_share'] = (
        cancelled.reindex(features.index).fillna(0)
        / sales.groupby('customer_id')['order_value'].sum()
    )

    counts = [c for c in features if c.startswith(('purchases_', 'spend_'))]
    features[counts + ['same_window_last_year']] = (
        features[counts + ['same_window_last_year']].fillna(0)
    )
    if (as_of - ledger['order_date'].min()).days < 365:
        features['same_window_last_year'] = np.nan
    middle = as_of + pd.Timedelta(days=horizon_days / 2)
    angle = 2 * np.pi * middle.day_of_year / 365.25
    features['season_sin'], features['season_cos'] = np.sin(angle), np.cos(angle)
    return features.astype(float)


def build_labels(ledger, as_of, customer_ids, horizon_days=90, known_by=None):
    """Purchases and discounted revenue in the window after `as_of`."""
    as_of = pd.to_datetime(as_of).normalize()
    start = as_of + pd.Timedelta(days=1)
    end = start + pd.Timedelta(days=horizon_days)
    if known_by is not None and end > pd.to_datetime(known_by).normalize() + pd.Timedelta(days=1):
        raise ValueError("label window extends beyond known_by")
    window = ledger[(ledger['order_date'] >= start) & (ledger['order_date'] < end)]
    daily = aggregate_daily_orders(build_orders(window, as_of=known_by))
    labels = pd.DataFrame(index=customer_ids)
    labels['purchases'] = daily.groupby('customer_id').size()
    labels['revenue'] = discounted_revenue_by_customer(daily, as_of, horizon_days)
    return labels.fillna(0)


def snapshot_dates(ledger, observation_date, horizon_days=90, step_days=30, minimum_history_days=90):
    """Earlier dates whose full label window is known at `observation_date`."""
    first = ledger['order_date'].min().normalize() + pd.Timedelta(days=minimum_history_days)
    dates = []
    current = pd.to_datetime(observation_date).normalize() - pd.Timedelta(days=horizon_days)
    while current >= first:
        dates.append(current)
        current -= pd.Timedelta(days=step_days)
    if not dates:
        raise ValueError("Not enough history to build a training snapshot")
    return dates


class _FeatureStore:
    """Caches snapshot features, including BG/NBD outputs fitted on that date."""
    def __init__(self, ledger, horizon_days):
        self.ledger, self.horizon_days, self.cache = ledger, horizon_days, {}

    def get(self, date):
        if date not in self.cache:
            features = build_features(self.ledger, date, self.horizon_days)
            rfm = features[['frequency', 'recency', 'T', 'monetary_value']].reset_index()
            pipeline = RetailCLVPipeline()
            pipeline.fit(rfm)
            scored = pipeline.predict(rfm, self.horizon_days).set_index('customer_id')
            self.cache[date] = (features, scored[BGNBD_FEATURES])
        return self.cache[date]


def _fit_predict(train_x, train_y, test_x):
    classifier = HistGradientBoostingClassifier(**MODEL_SETTINGS)
    classifier.fit(train_x, train_y['purchases'].eq(0).astype(int))
    result = {'p_no_purchase': classifier.predict_proba(test_x)[:, 1]}
    for target in ('purchases', 'revenue'):
        model = HistGradientBoostingRegressor(loss='poisson', **MODEL_SETTINGS)
        model.fit(train_x, train_y[target])
        result[target] = model.predict(test_x)
    return pd.DataFrame(result, index=test_x.index)


def _metrics(actual, predicted):
    no_purchase = actual['purchases'].eq(0).astype(int)
    return {
        'roc_auc': float(roc_auc_score(no_purchase, predicted['p_no_purchase'])),
        'brier': float(brier_score_loss(no_purchase, predicted['p_no_purchase'])),
        'purchase_mae': float(mean_absolute_error(actual['purchases'], predicted['purchases'])),
        'forecast_to_actual_purchases': float(predicted['purchases'].sum() / actual['purchases'].sum()),
        'revenue_mae': float(mean_absolute_error(actual['revenue'], predicted['revenue'])),
        'top_decile_revenue_share': top_decile_revenue_share(predicted['revenue'], actual['revenue'])
    }


def _auc_difference_interval(actual, challenger, baseline, draws=1000, seed=42):
    """95% bootstrap interval over customers for challenger minus baseline."""
    rng = np.random.default_rng(seed)
    y = actual['purchases'].eq(0).to_numpy().astype(int)
    a, b = challenger.to_numpy(), baseline.to_numpy()
    differences = []
    for _ in range(draws):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            differences.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    return [float(v) for v in np.percentile(differences, [2.5, 97.5])]


def compare_models(ledger, observation_dates, horizon_days=90):
    """Evaluate BG/NBD, boosting, and a hybrid on each holdout window."""
    store = _FeatureStore(ledger, horizon_days)
    windows = []
    for date in pd.to_datetime(list(observation_dates)).normalize():
        features, bgnbd = store.get(date)
        actual = build_labels(ledger, date, features.index, horizon_days)
        train_x, train_b, train_y = [], [], []
        dates = snapshot_dates(ledger, date, horizon_days)
        for snapshot in dates:
            x, b = store.get(snapshot)
            train_x.append(x)
            train_b.append(b)
            train_y.append(build_labels(ledger, snapshot, x.index, horizon_days, known_by=date))
        x = pd.concat(train_x, ignore_index=True)
        b = pd.concat(train_b, ignore_index=True)
        y = pd.concat(train_y, ignore_index=True)

        predicted = {
            'bgnbd': bgnbd.rename(columns={
                'predicted_purchases': 'purchases', 'predicted_clv': 'revenue'
            }),
            'boosting': _fit_predict(x, y, features),
            'hybrid': _fit_predict(x.join(b), y, features.join(bgnbd))
        }
        windows.append({
            'observation_date': str(date.date()),
            'snapshots': len(dates),
            'training_rows': len(x),
            'models': {name: _metrics(actual, p) for name, p in predicted.items()},
            'auc_gain_over_bgnbd_95ci': {
                name: _auc_difference_interval(
                    actual, predicted[name]['p_no_purchase'], bgnbd['p_no_purchase']
                ) for name in ('boosting', 'hybrid')
            }
        })
    return windows


def comparison_markdown(windows):
    names = {'bgnbd': 'BG/NBD', 'boosting': 'Boosting', 'hybrid': 'Hybrid'}
    lines = [
        '| Observation date | Model | ROC-AUC | AUC gain (95% interval) | Brier | '
        'Purchase MAE | Forecast / actual | Revenue MAE | Top 10% revenue share |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|'
    ]
    for window in windows:
        for key, name in names.items():
            m = window['models'][key]
            interval = window['auc_gain_over_bgnbd_95ci'].get(key)
            gain = '—' if interval is None else f"{interval[0]:+.3f} to {interval[1]:+.3f}"
            lines.append(
                f"| {window['observation_date']} | {name} | {m['roc_auc']:.3f} | {gain} | "
                f"{m['brier']:.3f} | {m['purchase_mae']:.2f} | "
                f"{m['forecast_to_actual_purchases']:.2f} | £{m['revenue_mae']:,.2f} | "
                f"{m['top_decile_revenue_share']:.1%} |"
            )
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description="Compare BG/NBD with gradient boosting")
    parser.add_argument('--update-readme', action='store_true')
    args = parser.parse_args()
    ledger = load_order_ledger()
    last = ledger['order_date'].max().normalize()
    windows = compare_models(
        ledger, [last - pd.Timedelta(days=90 * k) for k in (3, 2, 1)]
    )
    if args.update_readme:
        path = Path('README.md')
        start, end = '<!-- comparison:start -->', '<!-- comparison:end -->'
        before, rest = path.read_text(encoding='utf-8').split(start, 1)
        _, after = rest.split(end, 1)
        path.write_text(
            f"{before}{start}\n{comparison_markdown(windows)}\n{end}{after}",
            encoding='utf-8'
        )
    print(json.dumps(windows, indent=2))


if __name__ == '__main__':
    main()
