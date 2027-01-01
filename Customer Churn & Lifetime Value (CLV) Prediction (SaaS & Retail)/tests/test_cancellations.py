import pandas as pd
import pytest

from src.data_pipeline import (
    build_orders,
    load_order_ledger,
    load_real_retail_data,
)

COLUMNS = ['Invoice', 'StockCode', 'Quantity', 'InvoiceDate', 'Price', 'Customer ID']


@pytest.fixture
def write_csv(tmp_path):
    def _write(rows):
        path = tmp_path / 'retail.csv'
        pd.DataFrame(rows, columns=COLUMNS).to_csv(path, index=False)
        return str(path)
    return _write


def values(orders):
    return orders.set_index('Invoice')['order_value'].to_dict()


def test_fully_cancelled_order_disappears(write_csv):
    path = write_csv([
        ['1', '22980', 1, '2011-05-18 09:52', 1.65, 7],
        ['2', '23843', 80995, '2011-12-09 09:15', 2.08, 7],
        ['C3', '23843', -80995, '2011-12-09 09:27', 2.08, 7],
    ])
    assert values(load_real_retail_data(path)) == pytest.approx({'1': 1.65})


def test_partial_cancellation_reduces_order_value(write_csv):
    path = write_csv([
        ['1', '10001', 50, '2011-01-01', 2.0, 7],
        ['C2', '10001', -10, '2011-01-05', 2.0, 7],
    ])
    assert values(load_real_retail_data(path)) == pytest.approx({'1': 80.0})


def test_cancellation_prefers_same_price_then_spills_over(write_csv):
    path = write_csv([
        ['1', '10001', 10, '2011-01-01', 2.0, 7],
        ['2', '10001', 10, '2011-01-02', 3.0, 7],
        ['C3', '10001', -15, '2011-01-03', 2.0, 7],
    ])
    assert values(load_real_retail_data(path)) == pytest.approx({'2': 15.0})


def test_unrelated_cancellations_are_ignored(write_csv):
    path = write_csv([
        ['C1', '10001', -5, '2011-01-01', 2.0, 7],   # before the sale
        ['2', '10001', 5, '2011-01-02', 2.0, 7],
        ['C3', '10001', -5, '2011-01-03', 2.0, 8],   # another customer
        ['C4', '10002', -5, '2011-01-03', 2.0, 7],   # another product
    ])
    assert values(load_real_retail_data(path)) == pytest.approx({'2': 10.0})


def test_manual_credit_needs_same_day_and_exact_value(write_csv):
    path = write_csv([
        ['1', '22502', 60, '2011-06-10 15:28', 649.5, 7],
        ['C2', 'M', -1, '2011-06-10 15:31', 38970.0, 7],
        ['3', '22502', 2, '2011-06-11 10:00', 5.0, 7],
        ['C4', 'M', -1, '2011-06-12 10:00', 10.0, 7],
    ])
    assert values(load_real_retail_data(path)) == pytest.approx({'3': 10.0})


def test_as_of_hides_later_cancellations(write_csv):
    ledger = load_order_ledger(write_csv([
        ['1', '10001', 10, '2011-01-01 09:00', 2.0, 7],
        ['C2', '10001', -10, '2011-02-01 12:00', 2.0, 7],
    ]))
    assert values(build_orders(ledger, as_of='2011-01-31')) == {'1': 20.0}
    assert build_orders(ledger, as_of='2011-02-01').empty
