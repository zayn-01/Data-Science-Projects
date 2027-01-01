import numpy as np
import pandas as pd
import pytest

from src.challenger import build_features, build_labels, snapshot_dates


@pytest.fixture
def ledger():
    rows = [
        # customer, invoice, product, order_date, known_date, quantity, value
        (1, 'a', 'P1', '2010-01-01', '2010-01-01', 1, 10.0),
        (1, 'b', 'P2', '2010-03-01', '2010-03-01', 2, 20.0),
        (1, 'c', 'P3', '2010-07-01', '2010-07-01', 1, 99.0),
        (2, 'd', 'P1', '2010-02-01', '2010-02-01', 4, 40.0),
        (2, 'd', 'P1', '2010-02-01', '2010-05-20', -4, -40.0),
    ]
    frame = pd.DataFrame(rows, columns=[
        'customer_id', 'Invoice', 'stock_code', 'order_date', 'known_date',
        'quantity', 'order_value'
    ])
    return frame.assign(
        order_date=pd.to_datetime(frame['order_date']),
        known_date=pd.to_datetime(frame['known_date'])
    )


def test_features_ignore_everything_after_the_snapshot(ledger):
    as_of = pd.Timestamp('2010-04-01')
    past_only = ledger[(ledger.order_date <= as_of) & (ledger.known_date <= as_of)]
    pd.testing.assert_frame_equal(
        build_features(ledger, as_of), build_features(past_only, as_of)
    )
    features = build_features(ledger, as_of)
    assert features.loc[1, 'total_spend'] == 30.0
    assert features.loc[1, 'distinct_products'] == 2
    assert features.loc[2, 'cancelled_share'] == 0   # cancelled later


def test_labels_cannot_reach_past_the_known_date(ledger):
    labels = build_labels(ledger, '2010-04-15', [1, 2], known_by='2010-07-14')
    assert labels['purchases'].tolist() == [1, 0]
    with pytest.raises(ValueError, match='known_by'):
        build_labels(ledger, '2010-04-15', [1, 2], known_by='2010-07-13')


def test_snapshot_label_windows_end_by_the_observation_date(ledger):
    dates = snapshot_dates(ledger, '2010-10-01')
    assert max(dates) + pd.Timedelta(days=90) == pd.Timestamp('2010-10-01')
    assert min(dates) >= pd.Timestamp('2010-04-01')
    assert np.all(np.diff(dates) < pd.Timedelta(0))
    with pytest.raises(ValueError, match='history'):
        snapshot_dates(ledger, '2010-04-01')
