"""Plan a retention campaign from customer predictions.

The dataset contains no campaigns, so `success_rate` is an ASSUMPTION, not
something the model learned. Use an A/B test to measure it.
"""
import math

import numpy as np
from scipy.stats import norm


def score_campaign(predictions, contact_cost, offer_value, margin, success_rate):
    """Expected cost and incremental profit of contacting each customer once.

    success_rate is the assumed share of customers who are still active but
    would not have bought in the window, and who buy because of the campaign.
    Customers estimated to have already left are assumed not to respond. The
    offer is also paid to customers who would have bought anyway.
    """
    if contact_cost <= 0 or offer_value < 0:
        raise ValueError("contact_cost must be positive and offer_value non-negative")
    if not 0 < margin <= 1 or not 0 <= success_rate <= 1:
        raise ValueError("margin and success_rate must be between 0 and 1")

    scored = predictions.copy()
    scored['persuadable'] = (scored['p_no_purchase'] - scored['p_churn']).clip(lower=0)
    scored['extra_orders'] = success_rate * scored['persuadable']
    buys_anyway = 1 - scored['p_no_purchase']
    scored['expected_cost'] = contact_cost + offer_value * (
        buys_anyway + scored['extra_orders']
    )
    scored['expected_profit'] = (
        scored['extra_orders'] * margin * scored['expected_order_value']
        - scored['expected_cost']
    )
    return scored


def plan_campaign(
    predictions, budget, contact_cost=1.0, offer_value=5.0, margin=0.30,
    success_rate=0.05, include_one_time_buyers=False
):
    """Choose profitable customers within budget; return (targets, summary)."""
    if budget <= 0:
        raise ValueError("budget must be positive")
    # BG/NBD treats every one-time buyer as active, however long ago they
    # bought, which would overstate how many can be persuaded.
    eligible = predictions if include_one_time_buyers else predictions[
        predictions['frequency'] > 0
    ]
    scored = score_campaign(eligible, contact_cost, offer_value, margin, success_rate)
    profitable = scored[scored['expected_profit'] > 0].copy()
    profitable['return_on_cost'] = (
        profitable['expected_profit'] / profitable['expected_cost']
    )
    profitable = profitable.sort_values('return_on_cost', ascending=False)
    targets = profitable[profitable['expected_cost'].cumsum() <= budget]

    # Success rate at which this exact group would make zero profit
    gain_per_success = (
        targets['persuadable'] * (margin * targets['expected_order_value'] - offer_value)
    ).sum()
    fixed_cost = (contact_cost + offer_value * (1 - targets['p_no_purchase'])).sum()
    summary = {
        'customers': int(len(targets)),
        'expected_cost': float(targets['expected_cost'].sum()),
        'expected_extra_orders': float(targets['extra_orders'].sum()),
        'expected_profit': float(targets['expected_profit'].sum()),
        'profit_if_contacting_everyone': float(scored['expected_profit'].sum()),
        'break_even_success_rate': (
            float(fixed_cost / gain_per_success) if gain_per_success > 0 else None
        ),
        'test_customers_per_group': None
    }
    if len(targets) and success_rate > 0:
        baseline = float((1 - targets['p_no_purchase']).mean())
        summary['test_customers_per_group'] = sample_size_per_group(
            baseline, baseline + float(targets['extra_orders'].mean())
        )
    return targets, summary


def sample_size_per_group(baseline_rate, treated_rate, alpha=0.05, power=0.80):
    """Customers per group for a two-sided test of two purchase rates."""
    if not (0 < baseline_rate < 1 and 0 < treated_rate < 1):
        raise ValueError("rates must be between 0 and 1")
    if np.isclose(baseline_rate, treated_rate):
        raise ValueError("rates must differ")
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    variance = baseline_rate * (1 - baseline_rate) + treated_rate * (1 - treated_rate)
    return math.ceil(z ** 2 * variance / (treated_rate - baseline_rate) ** 2)
