"""Customer segments used by the dashboard's recommended actions."""
import numpy as np


def assign_segments(predictions, risk_threshold=0.6, value_quantile=0.8):
    """Label customers by next-window risk and *past* repeat spend.

    Past spend is used for value because predicted CLV falls as no-purchase
    risk rises, so "high predicted CLV and high risk" rarely describes a
    valuable customer who is slipping away.
    """
    repeat_spend = predictions['frequency'] * predictions['monetary_value']
    high_value = (repeat_spend > 0) & (
        repeat_spend >= repeat_spend.quantile(value_quantile)
    )
    high_risk = predictions['p_no_purchase'] > risk_threshold
    return np.select(
        [high_risk & high_value, high_risk],
        ['vip_high_risk', 'high_risk'],
        default='lower_risk'
    )
