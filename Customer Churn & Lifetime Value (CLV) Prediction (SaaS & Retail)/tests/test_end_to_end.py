"""Runs the whole project on a small synthetic shop: CSV in, results out."""
import numpy as np
import pandas as pd
import pytest

from src.challenger import compare_models, comparison_markdown
from src.data_pipeline import load_order_ledger
from src.evaluate import evaluate_rolling_holdouts, results_markdown
from src.predictions import build_predictions
from src.seasonality import estimate_seasonal_factor


@pytest.fixture(scope='module')
def dataset(tmp_path_factory):
    rng = np.random.default_rng(7)
    start, rows, invoice = pd.Timestamp('2010-01-01'), [], 0
    for customer in range(1, 401):
        gap = rng.gamma(2, 30) + 5
        price = round(20 / rng.gamma(4), 2) + 0.5
        day = rng.integers(0, 300)
        while day < 600:
            invoice += 1
            date = start + pd.Timedelta(days=int(day), hours=10)
            line = [str(10000 + rng.integers(50)), int(rng.integers(1, 20)), price]
            rows.append([str(invoice), line[0], line[1], date, line[2], customer])
            if rng.random() < 0.05:
                rows.append([
                    f'C{invoice}', line[0], -line[1],
                    date + pd.Timedelta(days=2), line[2], customer
                ])
            if rng.random() < 0.1:
                break
            day += rng.exponential(gap) + 1
    path = tmp_path_factory.mktemp('data') / 'shop.csv'
    pd.DataFrame(rows, columns=[
        'Invoice', 'StockCode', 'Quantity', 'InvoiceDate', 'Price', 'Customer ID'
    ]).to_csv(path, index=False)
    return str(path)


def test_rolling_evaluation(dataset):
    result = evaluate_rolling_holdouts(dataset, window_count=2)
    assert result['window_count'] == 2
    for window in result['windows']:
        assert window['no_purchase_90d_roc_auc'] > 0.6
        assert 0.5 < window['forecast_to_actual_purchases'] < 2
    assert result['windows'][1]['observation_date'] in results_markdown(result)


def test_saved_predictions(dataset):
    scored = build_predictions(dataset)
    assert scored.groupby('seasonally_adjusted').size().nunique() == 1
    probabilities = scored[['p_active', 'p_churn', 'p_no_purchase']]
    assert probabilities.stack().between(0, 1).all()
    assert (scored['p_no_purchase'] >= scored['p_churn'] - 1e-9).all()
    assert scored['predicted_clv'].ge(0).all()


def test_model_comparison(dataset):
    ledger = load_order_ledger(dataset)
    date = ledger['order_date'].max().normalize() - pd.Timedelta(days=90)
    windows = compare_models(ledger, [date])
    assert set(windows[0]['models']) == {'bgnbd', 'boosting', 'hybrid'}
    for metrics in windows[0]['models'].values():
        assert 0.5 < metrics['roc_auc'] <= 1
    assert 'Hybrid' in comparison_markdown(windows)


def test_results_do_not_change_when_the_future_is_removed(dataset, tmp_path):
    raw = pd.read_csv(dataset)
    dates = pd.to_datetime(raw['InvoiceDate'])
    cutoff = dates.max().normalize() - pd.Timedelta(days=90)
    cut = tmp_path / 'cut.csv'
    raw[dates < cutoff + pd.Timedelta(days=1)].to_csv(cut, index=False)
    full = estimate_seasonal_factor(load_order_ledger(dataset), cutoff)
    past = estimate_seasonal_factor(load_order_ledger(str(cut)), cutoff)
    assert full == pytest.approx(past)
    assert full != 1.0


def test_seasonal_factor_ignores_cancellations_made_later(dataset):
    ledger = load_order_ledger(dataset)
    cutoff = ledger['order_date'].max().normalize() - pd.Timedelta(days=90)
    start = cutoff - pd.Timedelta(days=365)
    days = ledger['order_date'].dt.normalize()
    in_window = (days > start) & (days <= start + pd.Timedelta(days=90))
    sales = ledger[in_window & (ledger['quantity'] > 0)].iloc[:60]
    reversed_sales = sales.assign(
        quantity=-sales['quantity'], order_value=-sales['order_value']
    )

    def factor(known_date):
        extra = reversed_sales.assign(known_date=known_date)
        return estimate_seasonal_factor(pd.concat([ledger, extra]), cutoff)

    original = estimate_seasonal_factor(ledger, cutoff)
    assert factor(cutoff + pd.Timedelta(days=1)) == pytest.approx(original)
    assert factor(cutoff - pd.Timedelta(days=1)) < original
