"""Build or load the customer predictions shown in the dashboard.

Run `python -m src.predictions` to save them to artifacts/predictions.csv. The
dashboard then starts quickly and does not need the raw dataset.
"""
from pathlib import Path

import pandas as pd

ARTIFACT_PATH = Path(__file__).resolve().parents[1] / 'artifacts' / 'predictions.csv'


def build_predictions(dataset_path="online_retail_II.csv", horizon_days=90):
    """Score every customer with and without the seasonal correction."""
    from src.data_pipeline import build_orders, load_order_ledger, transform_to_rfm
    from src.models.clv_bgnbd import RetailCLVPipeline
    from src.seasonality import estimate_seasonal_factor

    ledger = load_order_ledger(dataset_path)
    orders = build_orders(ledger)
    observation_date = orders['order_date'].max().normalize()
    rfm = transform_to_rfm(orders, observation_date=observation_date)
    pipeline = RetailCLVPipeline()
    pipeline.fit(rfm)

    factor = estimate_seasonal_factor(ledger, observation_date, horizon_days)
    frames = []
    for adjusted, value in ((False, 1.0), (True, factor)):
        scored = pipeline.predict(
            rfm, time_horizon_days=horizon_days, seasonal_factor=value
        )
        scored['seasonally_adjusted'] = adjusted
        scored['seasonal_factor'] = value
        scored['observation_date'] = str(observation_date.date())
        frames.append(scored)
    return pd.concat(frames, ignore_index=True)


def load_predictions():
    """Use the saved predictions when present, otherwise build them."""
    if ARTIFACT_PATH.exists():
        return pd.read_csv(ARTIFACT_PATH)
    return build_predictions()


if __name__ == '__main__':
    ARTIFACT_PATH.parent.mkdir(exist_ok=True)
    result = build_predictions()
    result.to_csv(ARTIFACT_PATH, index=False)
    print(f"Saved {len(result):,} rows to {ARTIFACT_PATH}")
