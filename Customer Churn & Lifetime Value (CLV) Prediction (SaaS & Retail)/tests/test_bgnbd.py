import numpy as np
import pytest
from scipy.special import hyp2f1

from src.models.bgnbd import BGNBDModel, GammaGammaModel


def simulate(params, customers, T, extra_days, seed):
    """Simulate BG/NBD customers; return frequency, recency, future purchases."""
    r, alpha, a, b = params
    rng = np.random.default_rng(seed)
    rates = rng.gamma(r, 1 / alpha, customers)
    dropout = rng.beta(a, b, customers)
    frequency, recency, future = np.zeros((3, customers))
    for i in range(customers):
        time = 0.0
        while True:
            time += rng.exponential(1 / rates[i])
            if time > T + extra_days:
                break
            if time <= T:
                frequency[i] += 1
                recency[i] = time
            else:
                future[i] += 1
            if rng.random() < dropout[i]:
                break
    return frequency, recency, future


@pytest.fixture(scope='module')
def simulated():
    params = (0.8, 50.0, 0.8, 2.5)
    x, recency, future = simulate(params, 20000, 365, 90, seed=1)
    model = BGNBDModel().fit(x, recency, np.full(len(x), 365.0))
    return params, x, recency, future, model


def test_fit_recovers_known_parameters(simulated):
    (r, alpha, a, b), _, _, _, model = simulated
    assert model.params_['r'] == pytest.approx(r, rel=0.1)
    assert model.params_['alpha'] == pytest.approx(alpha, rel=0.1)
    fitted_dropout = model.params_['a'] / (model.params_['a'] + model.params_['b'])
    assert fitted_dropout == pytest.approx(a / (a + b), rel=0.1)


def test_forecasts_match_simulated_future(simulated):
    _, x, recency, future, model = simulated
    T = np.full(len(x), 365.0)
    forecast = model.expected_purchases(90, x, recency, T)
    quiet = model.probability_no_purchase(90, x, recency, T)
    assert forecast.sum() == pytest.approx(future.sum(), rel=0.05)
    assert quiet.mean() == pytest.approx((future == 0).mean(), abs=0.01)
    for group in (x == 0, x == 1, x >= 5):
        assert forecast[group].mean() == pytest.approx(future[group].mean(), rel=0.12)


def test_forecast_matches_published_formula():
    model = BGNBDModel()
    r, alpha, a, b = model.params_ = np.array([0.6, 58.0, 0.05, 0.6])
    x, recency, T = np.array([1., 3., 20.]), np.array([40., 200., 390.]), np.array([90., 300., 400.])
    z = 90 / (alpha + T + 90)
    published = (
        (a + b + x - 1) / (a - 1)
        * (1 - ((alpha + T) / (alpha + T + 90)) ** (r + x)
           * hyp2f1(r + x, b + x, a + b + x - 1, z))
        / (1 + a / (b + x - 1) * ((alpha + T) / (alpha + recency)) ** (r + x))
    )
    assert model.expected_purchases(90, x, recency, T) == pytest.approx(published)


def test_history_without_dropout_still_gives_finite_forecasts():
    # Regression test: near-zero dropout made `lifetimes` return NaN
    rng = np.random.default_rng(0)
    x = rng.poisson(rng.gamma(0.8, 1.0, 500)).astype(float)
    T = np.full(500, 100.0)
    recency = np.where(x > 0, 100.0 * x / (x + 1), 0)
    model = BGNBDModel(penalizer_coef=0.01).fit(x, recency, T)
    assert np.isfinite(model.expected_purchases(90, x, recency, T)).all()
    assert np.isfinite(model.probability_no_purchase(90, x, recency, T)).all()


def test_gamma_gamma_recovers_population_mean():
    rng = np.random.default_rng(2)
    p, q, v = 3.0, 4.0, 300.0
    x = rng.integers(1, 15, 20000)
    scale = rng.gamma(q, 1 / v, len(x))
    average = rng.gamma(p * x, 1 / (scale * x))
    model = GammaGammaModel().fit(x, average)
    assert model.population_mean() == pytest.approx(v * p / (q - 1), rel=0.05)
    # Few purchases: pulled strongly toward the mean. Many: barely.
    few, many = model.expected_value([1, 100], [1000.0, 1000.0])
    assert model.population_mean() < few < many < 1000


def test_gamma_gamma_weighting_by_hand():
    model = GammaGammaModel()
    model.params_ = np.array([2.0, 4.0, 300.0])
    # Population mean 300*2/3 = 200; weight 2*3/(2*3+3) = 2/3
    assert model.expected_value([3], [500.0])[0] == pytest.approx(400.0)


def test_penalty_shrinks_parameters():
    params = (2.0, 50.0, 1.5, 3.0)
    x, recency, _ = simulate(params, 1000, 365, 0, seed=3)
    T = np.full(len(x), 365.0)
    free = BGNBDModel().fit(x, recency, T).params_
    penalized = BGNBDModel(penalizer_coef=0.1).fit(x, recency, T).params_
    assert np.sum(penalized[['r', 'a', 'b']] ** 2) < np.sum(free[['r', 'a', 'b']] ** 2)
