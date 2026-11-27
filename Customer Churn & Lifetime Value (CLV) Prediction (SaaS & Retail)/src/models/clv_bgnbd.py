import warnings

import numpy as np
import pandas as pd
from lifetimes import BetaGeoFitter, GammaGammaFitter
from lifetimes.utils import ConvergenceError
from scipy.stats import nbinom


def _expected_purchases_for_one_time_buyers(time_horizon_days, customer_age, params):
    """Compute BG/NBD repeat purchases for x=0 without unstable 2F1 evaluation."""
    r = float(params['r'])
    alpha = float(params['alpha'])
    a = float(params['a'])
    b = float(params['b'])
    customer_age = np.asarray(customer_age, dtype=float)

    if time_horizon_days <= 0 or np.any(customer_age <= 0):
        raise ValueError("time horizon and customer ages must be positive")
    if not all(np.isfinite(value) and value > 0 for value in (r, alpha, a, b)):
        raise ValueError("BG/NBD parameters must be finite and positive")

    rate_probability = (alpha + customer_age) / (
        alpha + customer_age + time_horizon_days
    )
    expected_purchases = np.zeros_like(customer_age)
    survival_after_previous_purchases = np.ones_like(customer_age)

    for purchase_number in range(1, 10001):
        poisson_tail = nbinom.sf(purchase_number - 1, r, rate_probability)
        contribution = survival_after_previous_purchases * poisson_tail
        expected_purchases += contribution
        if np.all(contribution < 1e-12):
            return expected_purchases
        survival_after_previous_purchases *= (
            (b + purchase_number - 1)
            / (a + b + purchase_number - 1)
        )

    raise RuntimeError("BG/NBD one-time-buyer forecast did not converge")

class RetailCLVPipeline:
    def __init__(self, penalizer_coef=0.01):
        self.bgf = BetaGeoFitter(penalizer_coef=penalizer_coef)
        self.ggf = GammaGammaFitter(penalizer_coef=0)
        self.population_monetary_value = None
        self.monetary_model_status = None
        
    def fit(self, rfm_df):
        """Fits BG/NBD and Gamma-Gamma models on RFM summary data."""
        required = {'frequency', 'recency', 'T', 'monetary_value'}
        missing = required.difference(rfm_df.columns)
        if missing:
            raise ValueError(f"RFM data is missing columns: {sorted(missing)}")
        if (rfm_df['frequency'] < 0).any():
            raise ValueError("frequency cannot be negative")
        if (rfm_df['recency'] < 0).any():
            raise ValueError("recency cannot be negative")
        if (rfm_df['T'] < 0).any():
            raise ValueError("T cannot be negative")
        if (rfm_df['recency'] > rfm_df['T']).any():
            raise ValueError("recency cannot exceed T")
        if ((rfm_df['frequency'] == 0) != (rfm_df['recency'] == 0)).any():
            raise ValueError("frequency must be zero if and only if recency is zero")

        # Fit BG/NBD for transaction frequency prediction
        self.bgf.fit(rfm_df['frequency'], rfm_df['recency'], rfm_df['T'])
        
        # Fit Gamma-Gamma for average monetary value (only repeat buyers)
        repeat_customers = rfm_df[
            (rfm_df['frequency'] > 0)
            & (rfm_df['monetary_value'] > 0)
        ]
        if len(repeat_customers) >= 2:
            self.population_monetary_value = float(
                repeat_customers['monetary_value'].mean()
            )
            try:
                self.ggf.fit(
                    repeat_customers['frequency'],
                    repeat_customers['monetary_value']
                )
            except ConvergenceError:
                self.ggf = None
                self.monetary_model_status = 'empirical_repeat_buyer_mean'
                warnings.warn(
                    "Gamma-Gamma did not converge; CLV uses the empirical "
                    "repeat-customer mean order value.",
                    RuntimeWarning,
                    stacklevel=2
                )
            else:
                q = float(self.ggf.params_['q'])
                if not np.isfinite(q) or q <= 1:
                    self.ggf = None
                    self.monetary_model_status = 'empirical_repeat_buyer_mean'
                    warnings.warn(
                        "Gamma-Gamma estimated q <= 1, so its population mean "
                        "is not finite; CLV uses the empirical repeat-customer "
                        "mean order value.",
                        RuntimeWarning,
                        stacklevel=2
                    )
                else:
                    self.monetary_model_status = 'gamma_gamma'
        else:
            raise ValueError("At least two repeat customers with positive monetary value are required")
        
    def predict(self, rfm_df, time_horizon_days=90, discount_rate=0.01):
        """Predicts expected purchases, survival prob, and CLV over horizon."""
        if time_horizon_days <= 0 or time_horizon_days % 30 != 0:
            raise ValueError("time_horizon_days must be a positive multiple of 30")
        if not 0 <= discount_rate < 1:
            raise ValueError("discount_rate must be between 0 and 1")

        df_pred = rfm_df.copy()
        numeric_columns = ['frequency', 'recency', 'T', 'monetary_value']
        if any(column not in df_pred.columns for column in numeric_columns):
            raise ValueError("Prediction data must contain frequency, recency, T, and monetary_value")

        if (df_pred['frequency'] < 0).any():
            raise ValueError("frequency cannot be negative")
        if (df_pred['recency'] < 0).any():
            raise ValueError("recency cannot be negative")
        if (df_pred['T'] <= 0).any():
            raise ValueError("T must be positive")
        if (df_pred['recency'] > df_pred['T']).any():
            raise ValueError("recency cannot exceed T")
        if ((df_pred['frequency'] == 0) != (df_pred['recency'] == 0)).any():
            raise ValueError("frequency must be zero if and only if recency is zero")

        df_pred['days_since_last_purchase'] = (
            df_pred['T'] - df_pred['recency']
        ).clip(lower=0)

        # lifetimes' hypergeometric implementation is unstable for x=0.
        one_time_buyer = df_pred['frequency'].eq(0)
        repeat_mask = ~one_time_buyer
        df_pred['predicted_purchases'] = np.nan
        if repeat_mask.any():
            df_pred.loc[repeat_mask, 'predicted_purchases'] = (
                self.bgf.conditional_expected_number_of_purchases_up_to_time(
                    time_horizon_days,
                    df_pred.loc[repeat_mask, 'frequency'],
                    df_pred.loc[repeat_mask, 'recency'],
                    df_pred.loc[repeat_mask, 'T']
                )
            )
        if one_time_buyer.any():
            df_pred.loc[one_time_buyer, 'predicted_purchases'] = (
                _expected_purchases_for_one_time_buyers(
                    time_horizon_days,
                    df_pred.loc[one_time_buyer, 'T'].to_numpy(),
                    self.bgf.params_
                )
            )
        if not np.isfinite(df_pred['predicted_purchases'].to_numpy()).all():
            raise RuntimeError("BG/NBD produced a non-finite purchase forecast")
        df_pred['predicted_purchases'] = df_pred['predicted_purchases'].clip(lower=0)
        
        # Probability of being active (1 - Churn Probability)
        df_pred['p_active'] = self.bgf.conditional_probability_alive(
            df_pred['frequency'], df_pred['recency'], df_pred['T']
        )
        if not np.isfinite(df_pred['p_active'].to_numpy()).all():
            raise RuntimeError("BG/NBD produced a non-finite active probability")
        df_pred['p_active'] = df_pred['p_active'].clip(lower=0, upper=1)
        df_pred['p_churn'] = (1.0 - df_pred['p_active']).clip(lower=0, upper=1)

        r = float(self.bgf.params_['r'])
        alpha = float(self.bgf.params_['alpha'])
        p_zero_given_alive = np.power(
            (alpha + df_pred['T'])
            / (alpha + df_pred['T'] + time_horizon_days),
            r + df_pred['frequency']
        )
        df_pred['p_no_purchase'] = (
            df_pred['p_churn'] + df_pred['p_active'] * p_zero_given_alive
        ).clip(lower=0, upper=1)
        if not np.isfinite(df_pred['p_no_purchase'].to_numpy()).all():
            raise RuntimeError("BG/NBD produced a non-finite no-purchase probability")
        df_pred['risk_reason'] = df_pred.apply(self._risk_reason, axis=1)

        if self.monetary_model_status == 'gamma_gamma':
            population_monetary_value = float(
                self.ggf.conditional_expected_average_profit(
                    np.array([0]), np.array([0])
                )[0]
            )
        else:
            population_monetary_value = self.population_monetary_value
        if (
            population_monetary_value is None
            or not np.isfinite(population_monetary_value)
            or population_monetary_value <= 0
        ):
            raise RuntimeError("No valid positive population monetary estimate is available")

        df_pred['predicted_clv'] = 0.0
        clv_mask = repeat_mask & df_pred['monetary_value'].gt(0)
        if clv_mask.any() and self.ggf is not None:
            df_pred.loc[clv_mask, 'predicted_clv'] = (
                self.ggf.customer_lifetime_value(
                    self.bgf,
                    df_pred.loc[clv_mask, 'frequency'],
                    df_pred.loc[clv_mask, 'recency'],
                    df_pred.loc[clv_mask, 'T'],
                    df_pred.loc[clv_mask, 'monetary_value'],
                    time=time_horizon_days // 30,
                    discount_rate=discount_rate
                )
            )
        elif clv_mask.any():
            customer_age = df_pred.loc[clv_mask, 'T']
            previous_cumulative_purchases = pd.Series(
                0.0, index=customer_age.index
            )
            fallback_clv = pd.Series(0.0, index=customer_age.index)
            for month in range(1, time_horizon_days // 30 + 1):
                cumulative_purchases = (
                    self.bgf.conditional_expected_number_of_purchases_up_to_time(
                        month * 30,
                        df_pred.loc[clv_mask, 'frequency'],
                        df_pred.loc[clv_mask, 'recency'],
                        customer_age
                    )
                )
                monthly_purchases = (
                    cumulative_purchases - previous_cumulative_purchases
                ).clip(lower=0)
                fallback_clv += (
                    monthly_purchases
                    * df_pred.loc[clv_mask, 'monetary_value']
                    / (1 + discount_rate) ** month
                )
                previous_cumulative_purchases = cumulative_purchases
            df_pred.loc[clv_mask, 'predicted_clv'] = fallback_clv

        if one_time_buyer.any():
            customer_age = df_pred.loc[one_time_buyer, 'T'].to_numpy()
            previous_cumulative_purchases = np.zeros(len(customer_age))
            one_time_clv = np.zeros(len(customer_age))
            for month in range(1, time_horizon_days // 30 + 1):
                cumulative_purchases = _expected_purchases_for_one_time_buyers(
                    month * 30,
                    customer_age,
                    self.bgf.params_
                )
                monthly_purchases = (
                    cumulative_purchases - previous_cumulative_purchases
                ).clip(min=0)
                one_time_clv += (
                    population_monetary_value
                    * monthly_purchases
                    / (1 + discount_rate) ** month
                )
                previous_cumulative_purchases = cumulative_purchases
            df_pred.loc[one_time_buyer, 'predicted_clv'] = one_time_clv

        if not np.isfinite(df_pred['predicted_clv'].to_numpy()).all():
            raise RuntimeError("CLV model produced a non-finite prediction")
        if (df_pred['predicted_clv'] < 0).any():
            raise RuntimeError("CLV model produced a negative prediction")
        
        return df_pred

    @staticmethod
    def _risk_reason(customer):
        """Describe purchase-history signals without claiming a causal churn reason."""
        days_since = customer['days_since_last_purchase']
        frequency = customer['frequency']

        if frequency <= 0:
            return (
                "Only one purchase is observed, so a repeat-purchase cadence "
                f"is not established ({days_since:.0f} days since that order)."
            )

        recency = customer['recency']
        typical_gap = recency / frequency
        if days_since > typical_gap:
            return (
                f"No purchase for {days_since:.0f} days, beyond the customer's "
                f"historical average gap of about {typical_gap:.0f} days."
            )

        return (
            "Time since the last purchase is within the historical average gap; "
            "no unusually long inactivity gap is visible."
        )