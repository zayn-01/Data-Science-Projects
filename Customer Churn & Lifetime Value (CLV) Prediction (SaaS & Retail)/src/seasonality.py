"""Optional seasonal correction based on the same window one year earlier."""
import pandas as pd

from src.data_pipeline import aggregate_daily_orders, build_orders, transform_to_rfm
from src.models.clv_bgnbd import RetailCLVPipeline


def estimate_seasonal_factor(
    ledger,
    observation_date,
    horizon_days=90,
    minimum_history_days=90,
    bounds=(0.5, 2.0)
):
    """Return actual / predicted purchases for the same window last year.

    The model is refitted as if it were one year before observation_date, then
    its forecast is compared with what those customers really did. Only data
    known by observation_date is used. Returns 1.0 (no adjustment) when there
    is not enough history. One prior year is a noisy basis, so it is bounded.
    """
    if not 0 < horizon_days <= 365:
        raise ValueError("horizon_days must be between 1 and 365")
    observation_date = pd.to_datetime(observation_date).normalize()
    prior_date = observation_date - pd.Timedelta(days=365)
    order_days = ledger['order_date'].dt.normalize()
    if (prior_date - order_days.min()).days < minimum_history_days:
        return 1.0

    prior_orders = build_orders(ledger[order_days <= prior_date], as_of=prior_date)
    window_end = prior_date + pd.Timedelta(days=horizon_days)
    actual_orders = build_orders(
        ledger[(order_days > prior_date) & (order_days <= window_end)],
        as_of=observation_date
    )
    rfm = transform_to_rfm(prior_orders, observation_date=prior_date)
    pipeline = RetailCLVPipeline()
    pipeline.fit(rfm)
    predicted = pipeline.predict(rfm, time_horizon_days=horizon_days)[
        'predicted_purchases'
    ].sum()
    daily = aggregate_daily_orders(actual_orders)
    actual = daily['customer_id'].isin(rfm['customer_id']).sum()
    if predicted <= 0 or actual == 0:
        return 1.0
    return float(min(max(actual / predicted, bounds[0]), bounds[1]))
