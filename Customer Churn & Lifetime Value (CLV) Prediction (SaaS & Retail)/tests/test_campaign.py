import pandas as pd
import pytest

from src.campaign import plan_campaign, sample_size_per_group, score_campaign


@pytest.fixture
def customers():
    return pd.DataFrame({
        'customer_id': [1, 2, 3, 4],
        'frequency': [5, 5, 5, 0],
        # active but quiet / already gone / buys anyway / one-time buyer
        'p_churn': [0.1, 0.9, 0.0, 0.0],
        'p_no_purchase': [0.6, 0.9, 0.0, 0.9],
        'expected_order_value': [400.0] * 4
    })


def test_expected_profit_formula(customers):
    row = score_campaign(customers, 1, 5, 0.5, 0.1).iloc[0]
    # 0.1 * (0.6 - 0.1) = 0.05 extra orders; offer also paid to 40% buying anyway
    assert row['extra_orders'] == pytest.approx(0.05)
    assert row['expected_cost'] == pytest.approx(1 + 5 * 0.45)
    assert row['expected_profit'] == pytest.approx(0.05 * 200 - 3.25)


def test_plan_targets_only_persuadable_customers(customers):
    targets, summary = plan_campaign(customers, 100, 1, 5, 0.5, 0.1)
    assert targets['customer_id'].tolist() == [1]
    assert summary['expected_profit'] > summary['profit_if_contacting_everyone']
    with_one_time, _ = plan_campaign(
        customers, 100, 1, 5, 0.5, 0.1, include_one_time_buyers=True
    )
    assert set(with_one_time['customer_id']) == {1, 4}


def test_break_even_rate_gives_zero_profit(customers):
    targets, summary = plan_campaign(customers, 100, 1, 5, 0.5, 0.1)
    rate = summary['break_even_success_rate']
    profit = score_campaign(targets, 1, 5, 0.5, rate)['expected_profit'].sum()
    assert profit == pytest.approx(0, abs=1e-9)


def test_budget_is_respected_and_empty_plans_are_safe(customers):
    many = pd.concat([customers.iloc[[0]]] * 10, ignore_index=True)
    targets, summary = plan_campaign(many, 10, 1, 5, 0.5, 0.1)
    assert len(targets) == 3 and summary['expected_cost'] <= 10
    empty, summary = plan_campaign(customers, 100, 1, 5, 0.5, 0.0)
    assert empty.empty and summary['break_even_success_rate'] is None


def test_sample_size_matches_standard_example():
    # Textbook check: 10% vs 12% at 5% significance and 80% power
    assert sample_size_per_group(0.10, 0.12) == pytest.approx(3839, abs=3)
