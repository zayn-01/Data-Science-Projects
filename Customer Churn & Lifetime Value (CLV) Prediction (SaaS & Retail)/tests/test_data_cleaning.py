import pandas as pd

from src.data_pipeline import transform_to_rfm


def test_transform_to_rfm_handles_missing_and_nonnegative_inputs():
    transactions = pd.DataFrame({
        'customer_id': [1, 1, 2, 3],
        'order_date': [
            pd.Timestamp('2024-01-01'),
            pd.Timestamp('2024-02-01'),
            pd.Timestamp('2024-01-10'),
            pd.NaT
        ],
        'order_value': [100.0, 200.0, 50.0, 999.0]
    })

    rfm = transform_to_rfm(
        transactions,
        observation_date=pd.Timestamp('2024-03-01')
    )

    assert rfm.isna().sum().sum() == 0
    assert set(rfm['customer_id']) == {1, 2}
    assert rfm.loc[rfm['customer_id'] == 1, 'frequency'].iloc[0] == 1
    assert rfm.loc[rfm['customer_id'] == 2, 'frequency'].iloc[0] == 0


def test_transform_to_rfm_collapses_same_day_invoices():
    orders = pd.DataFrame({
        'customer_id': [1, 1, 1, 2, 2],
        'order_date': pd.to_datetime([
            '2024-01-01 09:00', '2024-01-01 15:00', '2024-01-02 10:00',
            '2024-01-02 08:00', '2024-01-02 18:00'
        ]),
        'order_value': [20.0, 30.0, 50.0, 10.0, 15.0]
    })

    rfm = transform_to_rfm(
        orders,
        observation_date=pd.Timestamp('2024-01-03 14:00')
    ).set_index('customer_id')

    assert rfm.loc[1, 'frequency'] == 1
    assert rfm.loc[1, 'recency'] == 1
    assert rfm.loc[1, 'monetary_value'] == 50.0
    assert rfm.loc[2, 'frequency'] == 0
    assert rfm.loc[2, 'recency'] == 0


def test_transform_to_rfm_excludes_orders_after_normalized_cutoff():
    orders = pd.DataFrame({
        'customer_id': [1, 1, 1],
        'order_date': pd.to_datetime([
            '2024-01-01 12:00', '2024-01-10 23:00', '2024-01-11 00:01'
        ]),
        'order_value': [10.0, 20.0, 1000.0]
    })

    rfm = transform_to_rfm(
        orders,
        observation_date=pd.Timestamp('2024-01-10 08:00')
    )

    assert rfm.loc[0, 'frequency'] == 1
    assert rfm.loc[0, 'monetary_value'] == 20.0
    assert rfm.loc[0, 'T'] == 10
