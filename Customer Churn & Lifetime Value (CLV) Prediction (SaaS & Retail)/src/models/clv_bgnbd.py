import warnings

import numpy as np
import pandas as pd

from src.models.bgnbd import BGNBDModel, ConvergenceError, GammaGammaModel

class RetailCLVPipeline:
    def __init__(self, penalizer_coef=0.01):
        self.bgf = BGNBDModel(penalizer_coef=penalizer_coef)
        self.ggf = GammaGammaModel()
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

        # Start clean so a previous fallback cannot break or leak into a refit
        self.ggf = GammaGammaModel()
        self.monetary_model_status = None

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
        
    def predict(self, rfm_df, time_horizon_days=90, discount_rate=0.01,
                seasonal_factor=1.0):
        """Predicts expected purchases, survival prob, and CLV over horizon."""
        if time_horizon_days <= 0 or time_horizon_days % 30 != 0:
            raise ValueError("time_horizon_days must be a positive multiple of 30")
        if not 0 <= discount_rate < 1:
            raise ValueError("discount_rate must be between 0 and 1")
        if not np.isfinite(seasonal_factor) or seasonal_factor <= 0:
            raise ValueError("seasonal_factor must be positive")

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

        # T counts the observation day itself, so remove it from the gap.
        df_pred['days_since_last_purchase'] = (
            df_pred['T'] - df_pred['recency'] - 1
        ).clip(lower=0)

        # A seasonal factor stretches or shrinks model time: 1.2 means customers
        # are expected to buy as much in 90 days as they normally do in 108.
        effective_days = time_horizon_days * seasonal_factor
        repeat_mask = df_pred['frequency'].gt(0)
        df_pred['predicted_purchases'] = self._expected_purchases(
            df_pred, effective_days
        )
        if not np.isfinite(df_pred['predicted_purchases'].to_numpy()).all():
            raise RuntimeError("BG/NBD produced a non-finite purchase forecast")
        df_pred['predicted_purchases'] = df_pred['predicted_purchases'].clip(lower=0)
        
        # Probability of being active (1 - Churn Probability)
        df_pred['p_active'] = self.bgf.probability_active(
            df_pred['frequency'], df_pred['recency'], df_pred['T']
        )
        if not np.isfinite(df_pred['p_active'].to_numpy()).all():
            raise RuntimeError("BG/NBD produced a non-finite active probability")
        df_pred['p_active'] = df_pred['p_active'].clip(lower=0, upper=1)
        df_pred['p_churn'] = (1.0 - df_pred['p_active']).clip(lower=0, upper=1)

        df_pred['p_no_purchase'] = self.bgf.probability_no_purchase(
            effective_days, df_pred['frequency'], df_pred['recency'], df_pred['T']
        ).clip(0, 1)
        if not np.isfinite(df_pred['p_no_purchase'].to_numpy()).all():
            raise RuntimeError("BG/NBD produced a non-finite no-purchase probability")
        df_pred['risk_reason'] = df_pred.apply(self._risk_reason, axis=1)

        if self.monetary_model_status == 'gamma_gamma':
            population_monetary_value = float(self.ggf.population_mean())
        else:
            population_monetary_value = self.population_monetary_value
        if (
            population_monetary_value is None
            or not np.isfinite(population_monetary_value)
            or population_monetary_value <= 0
        ):
            raise RuntimeError("No valid positive population monetary estimate is available")

        # Expected value per purchase: population mean for one-time buyers, and
        # the Gamma-Gamma estimate (or observed mean) for repeat buyers.
        expected_value = pd.Series(population_monetary_value, index=df_pred.index)
        observed_value = repeat_mask & df_pred['monetary_value'].gt(0)
        if observed_value.any():
            if self.monetary_model_status == 'gamma_gamma':
                expected_value.loc[observed_value] = (
                    self.ggf.expected_value(
                        df_pred.loc[observed_value, 'frequency'],
                        df_pred.loc[observed_value, 'monetary_value']
                    )
                )
            else:
                expected_value.loc[observed_value] = df_pred.loc[
                    observed_value, 'monetary_value'
                ]
        expected_value.loc[repeat_mask & ~observed_value] = 0.0

        df_pred['expected_order_value'] = expected_value

        # CLV: discount each 30-day period's additional expected purchases.
        clv = pd.Series(0.0, index=df_pred.index)
        previous = pd.Series(0.0, index=df_pred.index)
        for month in range(1, time_horizon_days // 30 + 1):
            cumulative = self._expected_purchases(
                df_pred, month * 30 * seasonal_factor
            )
            clv += (
                (cumulative - previous).clip(lower=0)
                * expected_value
                / (1 + discount_rate) ** month
            )
            previous = cumulative
        df_pred['predicted_clv'] = clv

        if not np.isfinite(df_pred['predicted_clv'].to_numpy()).all():
            raise RuntimeError("CLV model produced a non-finite prediction")
        if (df_pred['predicted_clv'] < 0).any():
            raise RuntimeError("CLV model produced a negative prediction")
        
        return df_pred

    def _expected_purchases(self, rfm_df, days):
        """Expected purchases within `days` for every customer."""
        return pd.Series(
            self.bgf.expected_purchases(
                days, rfm_df['frequency'], rfm_df['recency'], rfm_df['T']
            ),
            index=rfm_df.index
        )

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