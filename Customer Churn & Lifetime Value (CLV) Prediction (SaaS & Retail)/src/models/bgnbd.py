"""BG/NBD and Gamma-Gamma models, implemented from the original papers.

* Fader, Hardie & Lee (2005), "Counting Your Customers" the Easy Way
* Fader & Hardie (2013), The Gamma-Gamma Model of Monetary Value

These replace the `lifetimes` package, which returned NaN forecasts when the
estimated dropout rate was close to zero (typical of short histories). Here the
fit uses several starting points and bounded parameters, and forecasts use a
stable series instead of a hypergeometric function.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, gammaln
from scipy.stats import nbinom


class ConvergenceError(ValueError):
    """Raised when no starting point gives a usable fit."""


def _minimize_from_starts(objective, starts, bounds):
    """Return the best parameters over all starts (optimized on a log scale)."""
    best = None
    for start in starts:
        result = minimize(
            objective, np.log(start), method='L-BFGS-B',
            bounds=np.log(bounds), options={'maxiter': 1000, 'ftol': 1e-12}
        )
        if np.isfinite(result.fun) and (best is None or result.fun < best.fun):
            best = result
    if best is None or not np.isfinite(best.x).all():
        raise ConvergenceError("No starting point produced a finite fit")
    return np.exp(best.x), float(best.fun)


class BGNBDModel:
    """Purchase frequency and dropout. Parameters: r, alpha, a, b."""
    STARTS = ((1, 0.1, 1, 1), (0.5, 0.1, 0.1, 1), (1, 0.2, 0.05, 0.5),
              (0.3, 0.02, 1, 3), (2, 1, 0.01, 0.1))
    BOUNDS = ((1e-4, 1e3),) * 4

    def __init__(self, penalizer_coef=0.0):
        self.penalizer_coef = penalizer_coef
        self.params_ = None
        self.objective_ = None

    @staticmethod
    def log_likelihood(params, frequency, recency, T):
        r, alpha, a, b = params
        x = np.asarray(frequency, dtype=float)
        recency, T = np.asarray(recency, dtype=float), np.asarray(T, dtype=float)
        shared = (
            gammaln(r + x) - gammaln(r) + r * np.log(alpha)
            + gammaln(a + b) + gammaln(b + x) - gammaln(b) - gammaln(a + b + x)
        )
        active = -(r + x) * np.log(alpha + T)
        dropped = (
            np.log(a) - np.log(b + np.maximum(x, 1) - 1)
            - (r + x) * np.log(alpha + recency)
        )
        return shared + np.where(x > 0, np.logaddexp(active, dropped), active)

    def fit(self, frequency, recency, T):
        x = np.asarray(frequency, dtype=float)
        # Rescale time to 0-1 so the penalty does not depend on the time unit
        scale = 1.0 / np.max(T)
        recency = np.asarray(recency, dtype=float) * scale
        T = np.asarray(T, dtype=float) * scale

        def objective(log_params):
            params = np.exp(log_params)
            return (
                -self.log_likelihood(params, x, recency, T).mean()
                + self.penalizer_coef * np.sum(params ** 2)
            )

        params, self.objective_ = _minimize_from_starts(
            objective, self.STARTS, self.BOUNDS
        )
        params[1] /= scale
        self.params_ = pd.Series(params, index=['r', 'alpha', 'a', 'b'])
        return self

    def probability_active(self, frequency, recency, T):
        r, alpha, a, b = self.params_
        x = np.asarray(frequency, dtype=float)
        recency, T = np.asarray(recency, dtype=float), np.asarray(T, dtype=float)
        log_odds_dropped = (
            np.log(a) - np.log(b + np.maximum(x, 1) - 1)
            + (r + x) * np.log((alpha + T) / (alpha + recency))
        )
        return np.where(x > 0, expit(-log_odds_dropped), 1.0)

    def expected_purchases(self, days, frequency, recency, T):
        """Expected purchases in the next `days`.

        For an active customer the k-th future purchase needs at least k
        purchases from the Poisson process and no dropout after the first k-1,
        so the expectation is a sum over k of those two probabilities.
        """
        r, alpha, a, b = self.params_
        x, T = np.asarray(frequency, dtype=float), np.asarray(T, dtype=float)
        success = (alpha + T) / (alpha + T + days)
        total, survival = np.zeros_like(T), np.ones_like(T)
        for k in range(1, 10001):
            term = survival * nbinom.sf(k - 1, r + x, success)
            total += term
            if np.all(term < 1e-10):
                return total * self.probability_active(x, recency, T)
            survival *= (b + x + k - 1) / (a + b + x + k - 1)
        raise RuntimeError("Purchase forecast did not converge")

    def probability_no_purchase(self, days, frequency, recency, T):
        """Already dropped out, or active but quiet for the next `days`."""
        r, alpha, _, _ = self.params_
        x, T = np.asarray(frequency, dtype=float), np.asarray(T, dtype=float)
        active = self.probability_active(x, recency, T)
        quiet = ((alpha + T) / (alpha + T + days)) ** (r + x)
        return 1 - active + active * quiet


class GammaGammaModel:
    """Average purchase value. Parameters: p, q, v."""
    STARTS = ((1, 2, 1), (2, 3, 1), (5, 4, 0.5))
    BOUNDS = ((1e-3, 1e3),) * 3

    def __init__(self):
        self.params_ = None

    def fit(self, frequency, monetary_value):
        x = np.asarray(frequency, dtype=float)
        scale = float(np.mean(monetary_value))
        m = np.asarray(monetary_value, dtype=float) / scale

        def objective(log_params):
            p, q, v = np.exp(log_params)
            return -np.mean(
                gammaln(p * x + q) - gammaln(p * x) - gammaln(q)
                + q * np.log(v) + (p * x - 1) * np.log(m)
                + p * x * np.log(x) - (p * x + q) * np.log(x * m + v)
            )

        params, _ = _minimize_from_starts(objective, self.STARTS, self.BOUNDS)
        lower, upper = np.array(self.BOUNDS).T
        if np.any(params <= lower * 1.01) or np.any(params >= upper * 0.99):
            raise ConvergenceError(
                "Gamma-Gamma parameters ran to their limits: too little data"
            )
        params[2] *= scale
        self.params_ = pd.Series(params, index=['p', 'q', 'v'])
        return self

    def population_mean(self):
        p, q, v = self.params_
        return v * p / (q - 1)

    def expected_value(self, frequency, monetary_value):
        """Customer average pulled toward the population mean."""
        p, q, _ = self.params_
        x = np.asarray(frequency, dtype=float)
        weight = p * x / (p * x + q - 1)
        return (
            (1 - weight) * self.population_mean()
            + weight * np.asarray(monetary_value, dtype=float)
        )
